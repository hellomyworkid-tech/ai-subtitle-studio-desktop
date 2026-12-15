"""Apple Silicon (MLX) backend for scripts/transcribe.py.

MlxWhisperModel mirrors the slice of faster_whisper.WhisperModel.transcribe
that transcribe.py relies on: the same arguments, segments exposing
.start/.end/.text/.words/.no_speech_prob, words exposing
.word/.start/.end/.probability, and an info object with
.language/.language_probability/.duration. Downstream (word-timed rebuild,
hallucination filters, sidecar) therefore runs unchanged.

VAD is faster-whisper's own (faster_whisper.vad): silero speech timestamps,
chunk concatenation and the timestamp map back to the original audio. So
"VAD on" behaves exactly like the CPU engine. mlx-whisper itself has no VAD
and hallucinates on music/silence (measured on a Japanese dialogue sample: a repetition
loop plus 23 empty segments in a non-speech stretch).

mlx-whisper decodes greedily (no beam search). Its temperature fallback gets
best_of=5, matching faster-whisper's default.

vad_decode picks how the speech reaches the decoder (CER against the
burned-in Japanese fansub, 3 runs each):
  concat   speech chunks joined into one stream (faster-whisper's way):
           CER 0.254-0.313, ~17 missed lines, one run hallucinated.
  clips    every silero chunk decoded on its own: short noisy chunks fail and
           loop (すいません over and over), CER 0.257-0.273 even with those
           dropped, about twice as slow.
  windows  chunks separated by <= 1 s merged into <= 30 s windows, decoded
           back to back: each window ends at its own speech end and opens
           with the silence before it (clips are contiguous). CER
           0.238-0.248, ~9 missed lines, no failed decode. Shorter
           windows (15 s) cut sentences and tended to loop.
           The gaps are decoded on purpose: mlx-whisper (0.4.3) never seeks
           to a clip's start, so this is what the measurements above ran,
           and cutting the gaps out of the audio was worse (2026-10-14, 3
           runs each: all gaps 0.250 / 12 missed, gaps > 4 s 0.276-0.279 /
           17-19, gaps > 10 s 0.246-0.276 / 13-20, loops in the opening
           minute) though ~10 s faster. The gap audio gives the decoder
           context and catches quiet lines VAD missed (どうぞ, 行くぞ).
           Contiguous clips keep that behaviour if mlx-whisper ever starts
           honouring clip starts.

Whatever the mode, a decode that still loops after the last temperature
(compression ratio > 2.4, Whisper's own fallback criterion) or broke (NaN
log-probability) is dropped instead of reaching the subtitles. Low confidence
alone (log-probability < -1) is kept, as Whisper keeps it: in every recorded
benchmark run each failed decode also had a compression ratio far above 2.4.

Those failures were mostly mlx-whisper's own doing. Its fallback sampling drew
the same noise at every step (use_fresh_sampling_noise), so the fallback
temperatures looped instead of recovering a window; and when they all failed
it kept the temperature-1.0 attempt instead of the best one
(BestAttemptDecode). Selecting the best non-looping hypothesis recovers
speech in noisy windows without changing the greedy path.

A decode the audio has no speech for is dropped too (drop_unheard_decodes).
In windows mode mlx-whisper decodes what is left of a window after its last
word as a decode of its own, and the leading gap of a long window likewise.
That audio is often a fraction of a second of VAD padding or a stretch of
music, and Whisper then writes the closing line it learned from subtitle
files. Whisper's own silence rule cannot catch all such cases: it skips a
decode with no_speech_prob over 0.6 only when the text is also improbable
(avg_logprob < -1), and memorized lines come out confidently. Here the
probability check is replaced by an acoustic one: a decode is dropped when
its no_speech_prob is at least 0.6 AND its text needs more speech than silero
hears in the audio that decode saw (over 15 kana/kanji/hangul per second of
speech, plus 3 for an interjection VAD can miss). In one evaluation 16 of 17 such decodes
dropped; the 17th was a sponsor announcement Whisper did hear (no-speech
0.25) and misread as the same line. No real line was dropped: the 6 real
decodes with no_speech_prob >= 0.6 had their speech (ミキ先生は… 16
characters over 2.1 s). Silero alone would not do: dialogue under music often
scores below its threshold (話だけでも聞いていただけませんか, 16 characters,
0.3 s of speech, no-speech 0.14).

mlx_whisper.transcribe decodes the whole file in one call and only returns at
the end; its sole progress signal is a tqdm bar. report_decode_progress routes
that bar to on_progress so long videos show progress while they decode.
"""

import contextlib
import importlib
import itertools
import re
from types import SimpleNamespace

SAMPLING_RATE = 16000
FALLBACK_BEST_OF = 5
WINDOW_MAX_SECONDS = 30.0
WINDOW_MAX_GAP_SECONDS = 1.0
FAILED_COMPRESSION_RATIO = 2.4
# mlx-whisper's temperature fallback, passed explicitly so BestAttemptDecode
# judges attempts exactly as the fallback loop does.
FALLBACK_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
FALLBACK_LOGPROB_THRESHOLD = -1.0
FALLBACK_NO_SPEECH_THRESHOLD = 0.6
# mlx-whisper's seek unit (10 ms mel frames) and the audio one decode sees.
SEEK_FRAMES_PER_SECOND = 100
DECODE_SECONDS = 30.0
# Whisper's own default no_speech_threshold.
NO_SPEECH_THRESHOLD = 0.6
# Fastest speech, in characters that each take a syllable or more to say;
# Speech in the benchmark peaks at 7.9 per second of audio.
MAX_SPEECH_UNITS_PER_SECOND = 15.0
# An interjection (どうぞ, あれ?) can sit below the VAD threshold.
UNHEARD_SLACK_UNITS = 3
# Kana, kanji and hangul syllables. Latin-script text counts none, so it is
# never judged: the rule was only measured on Japanese.
# Fallback-temperature sampling starts from this seed in every transcription.
SAMPLING_SEED = 0
SPEECH_UNIT_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3]")


def merge_speech_windows(chunks: list[dict], max_seconds: float = WINDOW_MAX_SECONDS, max_gap_seconds: float = WINDOW_MAX_GAP_SECONDS, sampling_rate: int = SAMPLING_RATE) -> list[dict]:
    """Merge silero chunks (sample offsets) separated by short pauses into
    windows of at most max_seconds (one Whisper decoding window each)."""
    windows: list[dict] = []
    for chunk in chunks:
        if windows and (chunk["end"] - windows[-1]["start"]) / sampling_rate <= max_seconds and (chunk["start"] - windows[-1]["end"]) / sampling_rate <= max_gap_seconds:
            windows[-1]["end"] = chunk["end"]
        else:
            windows.append({"start": chunk["start"], "end": chunk["end"]})
    return windows


def fallback_needed(result) -> bool:
    """mlx-whisper's own test for trying the next temperature: the attempt
    loops or is improbable, unless Whisper takes the audio for silence."""
    if result.no_speech_prob > FALLBACK_NO_SPEECH_THRESHOLD:
        return False
    return result.compression_ratio > FAILED_COMPRESSION_RATIO or result.avg_logprob < FALLBACK_LOGPROB_THRESHOLD


class BestAttemptDecode:
    """Wraps the model's decode inside mlx_whisper.transcribe's temperature
    fallback. When every temperature fails, mlx-whisper (like openai-whisper)
    keeps the last attempt, the temperature-1.0 one, usually the worst;
    faster-whisper keeps the one with the highest average log-probability
    among those that did not loop. So does this (a NaN log-probability counts
    as the lowest). The kept attempt carries the
    last temperature, as in faster-whisper, so a failed window is never the
    next one's context."""

    def __init__(self, decode):
        self.decode = decode
        self.attempts = []

    def __call__(self, segment, options):
        import dataclasses
        import math

        result = self.decode(segment, options)
        if options.temperature == FALLBACK_TEMPERATURES[0]:
            self.attempts = []
        self.attempts.append(result)
        if options.temperature != FALLBACK_TEMPERATURES[-1] or not (fallback_needed(result) or math.isnan(result.avg_logprob)):
            return result
        usable = [attempt for attempt in self.attempts if attempt.compression_ratio <= FAILED_COMPRESSION_RATIO and not math.isnan(attempt.avg_logprob)]
        best = max(usable or self.attempts, key=lambda attempt: -math.inf if math.isnan(attempt.avg_logprob) else attempt.avg_logprob)
        return dataclasses.replace(best, temperature=result.temperature)


def is_failed_decode(segment: dict) -> bool:
    """Still looping after the last temperature, or a broken decode."""
    import math

    compression = segment.get("compression_ratio")
    logprob = segment.get("avg_logprob")
    if compression is not None and compression > FAILED_COMPRESSION_RATIO:
        return True
    return logprob is not None and math.isnan(logprob)


def speech_units(text: str) -> int:
    return len(SPEECH_UNIT_RE.findall(str(text or "")))


def heard_speech_seconds(audio, start: float, end: float, threshold: float) -> float:
    """Seconds silero hears as speech in audio[start:end] (its 32 ms frames
    at or over the VAD threshold)."""
    import numpy as np
    from faster_whisper.vad import get_vad_model

    clip = audio[max(0, int(start * SAMPLING_RATE)):max(0, int(end * SAMPLING_RATE))]
    if clip.shape[0] == 0:
        return 0.0
    frame = 512
    clip = np.pad(clip, (0, (-clip.shape[0]) % frame))
    probabilities = np.asarray(get_vad_model()(clip)).reshape(-1)
    return float((probabilities >= threshold).sum()) * frame / SAMPLING_RATE


def drop_unheard_decodes(segments: list[dict], audio, clip_timestamps: list[float], threshold: float, on_dropped=None, speech_fn=heard_speech_seconds) -> list[dict]:
    """Drop the segments of every decode that Whisper's no-speech head says
    holds no speech and whose text needs more speech than silero hears in the
    audio that decode saw (see the module docstring). A decode is the run of
    segments sharing mlx-whisper's seek; it saw up to 30 s from there, never
    past its clip's end."""
    clips = [
        (round(start * SEEK_FRAMES_PER_SECOND), round(end * SEEK_FRAMES_PER_SECOND))
        for start, end in zip(clip_timestamps[::2], clip_timestamps[1::2])
    ]
    kept: list[dict] = []
    for seek, group in itertools.groupby(segments, key=lambda segment: segment.get("seek")):
        group = list(group)
        no_speech_prob = group[0].get("no_speech_prob")
        units = speech_units("".join(str(segment.get("text", "")) for segment in group))
        clip_end = next((end for start, end in clips if seek is not None and start <= seek < end), None)
        if clip_end is None or no_speech_prob is None or not no_speech_prob >= NO_SPEECH_THRESHOLD or units <= UNHEARD_SLACK_UNITS:
            kept.extend(group)
            continue
        start = seek / SEEK_FRAMES_PER_SECOND
        end = min(start + DECODE_SECONDS, clip_end / SEEK_FRAMES_PER_SECOND)
        heard = speech_fn(audio, start, end, threshold)
        if units <= MAX_SPEECH_UNITS_PER_SECOND * heard + UNHEARD_SLACK_UNITS:
            kept.extend(group)
            continue
        if on_dropped:
            for segment in group:
                on_dropped({**segment, "heard_speech_seconds": heard})
    return kept


def sample_with_fresh_noise(logits, temperature):
    import mlx.core as mx

    return mx.random.categorical(logits / temperature)


def use_fresh_sampling_noise(decoding, random) -> None:
    """Make mlx-whisper's fallback temperatures really sample, reproducibly.

    mlx-whisper 0.4.3 samples with an mx.compile'd function that does not
    declare mx.random.state, so its noise is fixed at the first trace: every
    call, at every step and whatever the seed, draws the same values. Each
    step of a fallback decode then favours the same tokens and loops (the sample:
    シシシ…, keyskeys…, ỏỏỏ…, the source of the NaN log-probabilities), so a
    window that failed at temperature 0 was lost whatever the fallback. With
    fresh noise later attempts can recover the window. The seed is reset
    for every transcription, so a video comes out the same every run."""
    decoding.categorical = sample_with_fresh_noise
    random.seed(SAMPLING_SEED)


def read_model_config(model_path: str) -> dict:
    """The model's config.json, from its folder or the Hugging Face cache (a
    repo id is passed when the model was not downloaded into the app);
    empty when it cannot be read."""
    import json
    from pathlib import Path

    config = Path(model_path) / "config.json"
    if not config.is_file():
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(str(model_path), "config.json")
        except Exception:
            cached = None
        config = Path(cached) if isinstance(cached, str) else None
    try:
        return json.loads(config.read_text(encoding="utf-8")) if config else {}
    except Exception:
        return {}


def conditions_on_previous_text(model_path: str) -> bool:
    """Whether each window is decoded with the previous window's text as its
    prompt. large-v3 (128 mel bins, 32 decoder layers) cascades hallucinations
    that way: the sample came out at CER 0.571 with 20 repetition loops, 0.222
    without (large-v2: 0.238). large-v2 and turbo do better with it (0.238 vs
    0.265, 0.253 vs 0.280)."""
    config = read_model_config(model_path)
    return not (config.get("n_mels") == 128 and config.get("n_text_layer") == 32)


class _DecodeProgressBar:
    """Stands in for tqdm.tqdm inside mlx_whisper.transcribe, which updates it
    once per decoded 30 s window; the decoded share goes to the callback."""

    def __init__(self, callback, total=None, **_options):
        self._callback = callback
        self.total = float(total or 0)
        self.n = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def update(self, n=1):
        self.n += n
        if self.total > 0:
            self._callback(min(1.0, self.n / self.total))


@contextlib.contextmanager
def report_decode_progress(module, callback):
    """Swap module's tqdm for _DecodeProgressBar while a decode runs."""
    if callback is None:
        yield
        return
    original = module.tqdm
    module.tqdm = SimpleNamespace(tqdm=lambda *args, **kwargs: _DecodeProgressBar(callback, **kwargs))
    try:
        yield
    finally:
        module.tqdm = original


def restore_speech_timestamps(segments: list[dict], speech_chunks: list[dict], sampling_rate: int = SAMPLING_RATE) -> list[dict]:
    """faster_whisper.transcribe.restore_speech_timestamps for mlx's dict segments.

    Times produced on the VAD-concatenated audio are mapped back to the
    original timeline; a word's start and end resolve to the chunk of its
    midpoint so a word never straddles a removed silence.
    """
    from faster_whisper.vad import SpeechTimestampsMap

    ts_map = SpeechTimestampsMap(speech_chunks, sampling_rate)
    restored = []
    for segment in segments:
        words = segment.get("words") or []
        if words:
            mapped = []
            for word in words:
                chunk_index = ts_map.get_chunk_index((float(word["start"]) + float(word["end"])) / 2)
                mapped.append(
                    {
                        **word,
                        "start": ts_map.get_original_time(float(word["start"]), chunk_index),
                        "end": ts_map.get_original_time(float(word["end"]), chunk_index),
                    }
                )
            restored.append({**segment, "words": mapped, "start": mapped[0]["start"], "end": mapped[-1]["end"]})
        else:
            restored.append(
                {
                    **segment,
                    "start": ts_map.get_original_time(float(segment["start"])),
                    "end": ts_map.get_original_time(float(segment["end"]), is_end=True),
                }
            )
    return restored


def to_faster_whisper_segment(segment: dict) -> SimpleNamespace:
    words = [
        SimpleNamespace(
            word=str(word.get("word", "")),
            start=float(word["start"]),
            end=float(word["end"]),
            probability=word.get("probability"),
        )
        for word in segment.get("words") or []
    ]
    return SimpleNamespace(
        start=float(segment["start"]),
        end=float(segment["end"]),
        text=str(segment.get("text", "")),
        no_speech_prob=segment.get("no_speech_prob"),
        avg_logprob=segment.get("avg_logprob"),
        compression_ratio=segment.get("compression_ratio"),
        words=words or None,
    )


class MlxWhisperModel:
    """faster-whisper-shaped wrapper around mlx_whisper.

    transcribe_fn / detect_fn exist for tests; by default they call
    mlx_whisper.transcribe and the model's own language detector.
    """

    # No language guidance prompt (以下は日本語の映画字幕です…): mlx-whisper keeps
    # an initial prompt in front of every window, and this one primed
    # subtitle-style hallucinations. A test clip with the language set to ja came out
    # as 74 cues, most of them 次回予告 (CER 0.859); without it the output
    # matches auto-detect, which never had the prompt (CER 0.238).
    language_guidance_prompt = False

    def __init__(self, model_path: str, transcribe_fn=None, detect_fn=None, vad_decode: str = "concat", on_failed_decode=None, on_progress=None, on_unheard_decode=None, speech_fn=None):
        self.model_path = str(model_path)
        self._transcribe_fn = transcribe_fn
        self._detect_fn = detect_fn
        # "concat" | "clips" | "windows" (see the module docstring).
        self.vad_decode = vad_decode
        self._on_failed_decode = on_failed_decode
        self._on_unheard_decode = on_unheard_decode
        # Seconds of speech in a span of the audio; silero unless a test swaps it.
        self._speech_fn = speech_fn or heard_speech_seconds
        # Called with the decoded share (0-1) during the decode. Read when the
        # decode starts, so it may be set after transcribe() returns.
        self.on_progress = on_progress
        self.previous_text_conditioning = conditions_on_previous_text(model_path)

    def _mlx_transcribe(self, audio, **options):
        import mlx.core as mx
        import mlx_whisper

        use_fresh_sampling_noise(importlib.import_module("mlx_whisper.decoding"), mx.random)
        # The package attribute mlx_whisper.transcribe is the function; the
        # module of the same name holds the tqdm bar and the model cache that
        # mlx_whisper.transcribe decodes with (fp16, as it is called here).
        transcribe_module = importlib.import_module("mlx_whisper.transcribe")
        model = transcribe_module.ModelHolder.get_model(self.model_path, mx.float16)
        if not isinstance(model.decode, BestAttemptDecode):
            model.decode = BestAttemptDecode(model.decode)
        with report_decode_progress(transcribe_module, self.on_progress):
            return mlx_whisper.transcribe(audio, path_or_hf_repo=self.model_path, verbose=None, **options)

    def _mlx_detect_language(self, audio) -> tuple[str, float]:
        """Whisper's detector on the first 30 s, as mlx_whisper.transcribe does
        internally, but keeping the probability faster-whisper reports."""
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.transcribe import ModelHolder

        model = ModelHolder.get_model(self.model_path, mx.float16)
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        mel_segment = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = model.detect_language(mel_segment)
        language = max(probs, key=probs.get)
        return language, float(probs[language])

    def transcribe(
        self,
        audio,
        language=None,
        vad_filter=False,
        vad_parameters=None,
        beam_size=5,
        condition_on_previous_text=True,
        word_timestamps=False,
        initial_prompt=None,
    ):
        """Same contract as WhisperModel.transcribe: language detection runs
        eagerly, decoding lazily when the returned segments are iterated.
        beam_size is accepted for compatibility; mlx-whisper decodes greedily."""
        import numpy as np
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

        if not isinstance(audio, np.ndarray):
            audio = decode_audio(str(audio), sampling_rate=SAMPLING_RATE)
        duration = audio.shape[0] / SAMPLING_RATE

        speech_chunks = None
        clip_timestamps = None
        speech_audio = audio
        vad_threshold = None
        if vad_filter:
            options = VadOptions(**vad_parameters) if isinstance(vad_parameters, dict) else (vad_parameters or VadOptions())
            vad_threshold = options.threshold
            speech_chunks = get_speech_timestamps(audio, options)
            audio_chunks, _ = collect_chunks(audio, speech_chunks)
            speech_audio = np.concatenate(audio_chunks, axis=0)
            if self.vad_decode == "windows" and speech_chunks:
                # Contiguous: window i runs from window i-1's end to its own end
                # (see the module docstring for why the gaps are decoded).
                ends = [window["end"] / SAMPLING_RATE for window in merge_speech_windows(speech_chunks)]
                starts = [speech_chunks[0]["start"] / SAMPLING_RATE] + ends[:-1]
                clip_timestamps = [bound for start, end in zip(starts, ends) for bound in (start, end)]
            elif self.vad_decode == "clips" and speech_chunks:
                clip_timestamps = [
                    bound
                    for chunk in speech_chunks
                    for bound in (chunk["start"] / SAMPLING_RATE, chunk["end"] / SAMPLING_RATE)
                ]

        language_probability = 1.0
        if language is None and speech_audio.shape[0] > 0:
            language, language_probability = (self._detect_fn or self._mlx_detect_language)(speech_audio)
        info = SimpleNamespace(
            language=language or "",
            language_probability=language_probability if language else 0.0,
            duration=duration,
            duration_after_vad=speech_audio.shape[0] / SAMPLING_RATE,
        )

        def generate_segments():
            if speech_audio.shape[0] == 0:
                return
            options = {
                "language": language,
                "word_timestamps": word_timestamps,
                "condition_on_previous_text": condition_on_previous_text and self.previous_text_conditioning,
                "initial_prompt": initial_prompt,
                "best_of": FALLBACK_BEST_OF,
                "temperature": FALLBACK_TEMPERATURES,
                "compression_ratio_threshold": FAILED_COMPRESSION_RATIO,
                "logprob_threshold": FALLBACK_LOGPROB_THRESHOLD,
                "no_speech_threshold": FALLBACK_NO_SPEECH_THRESHOLD,
            }
            if clip_timestamps:
                # Times come back on the original timeline: nothing to restore.
                result = (self._transcribe_fn or self._mlx_transcribe)(audio, clip_timestamps=clip_timestamps, **options)
                segments = result.get("segments") or []
            else:
                result = (self._transcribe_fn or self._mlx_transcribe)(speech_audio, **options)
                segments = result.get("segments") or []
                if speech_chunks:
                    segments = restore_speech_timestamps(segments, speech_chunks)
            kept = []
            for segment in segments:
                if is_failed_decode(segment):
                    if self._on_failed_decode:
                        self._on_failed_decode(segment)
                    continue
                kept.append(segment)
            if clip_timestamps:
                # The decoder saw the original audio, gaps included: text the
                # audio has no speech for is the decoder's own.
                kept = drop_unheard_decodes(kept, audio, clip_timestamps, vad_threshold, self._on_unheard_decode, self._speech_fn)
            for segment in kept:
                yield to_faster_whisper_segment(segment)

        return generate_segments(), info
