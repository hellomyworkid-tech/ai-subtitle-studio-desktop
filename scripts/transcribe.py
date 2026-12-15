import argparse
import difflib
import json
import os
import re
import atexit
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path


MAX_LATIN_READABLE_UNITS = 42
MAX_COMPACT_READABLE_UNITS = 48
MAX_KOREAN_READABLE_UNITS = 64
MAX_SUBTITLE_DURATION = 5.6
MIN_SUBTITLE_DURATION = 0.9
DECODE_PROGRESS_INTERVAL = 3.0
PROTECTED_COMPACT_BRIDGE_GAP = 2.8
SENTENCE_ENDINGS = ".!?" + "\u3002\uff01\uff1f"
COMPACT_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]")
KOREAN_SCRIPT_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")

STANDALONE_COMPACT_UTTERANCES = {
    "\u306f\u3044",      # はい
    "\u306f\u3044\u306f\u3044",  # はいはい
    "\u3048\u3048",      # ええ
    "\u3046\u3093",      # うん
    "\u3044\u3044\u3048",  # いいえ
    "\u3042\u3042",      # ああ
    "\u3042\u3063",      # あっ
    "\u3048\u3063",      # えっ
    "\u304a\u3046",      # おう
    "\u3078\u3048",      # へえ
    "\u305d\u3046",      # そう
    "\u304a\u3063\u3068",  # おっと
    "\u3059\u307e\u3093",  # すまん
    "\u3054\u3081\u3093",  # ごめん
}

# Built-in compact-script boundary repair must stay domain-neutral. Project or
# film-specific names/terms can still be supplied through ASR_PROTECTED_TERMS_FILE.
BASE_PROTECTED_COMPACT_BOUNDARY_WORDS: tuple[str, ...] = ()


def normalize_protected_term(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "").strip())


def protected_terms_from_entry(entry: object) -> list[str]:
    if entry is None:
        return []
    if isinstance(entry, dict):
        values: list[str] = []
        for key in ("term", "source", "target", "from", "to", "text"):
            values.extend(protected_terms_from_entry(entry.get(key)))
        return values
    text = str(entry).split("#", 1)[0]
    parts = re.split(r"=>|->|=|\t|,|\u3001|\uff0c", text)
    return [part.strip() for part in parts if len(normalize_protected_term(part)) >= 2]


def read_protected_terms_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return []
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
        except Exception:
            return []
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and isinstance(payload.get("terms"), list):
            items = payload["terms"]
        else:
            return []
        terms: list[str] = []
        for item in items:
            terms.extend(protected_terms_from_entry(item))
        return terms
    terms: list[str] = []
    for line in text.splitlines():
        terms.extend(protected_terms_from_entry(line))
    return terms


def load_runtime_protected_compact_terms() -> tuple[str, ...]:
    terms_file = os.environ.get("ASR_PROTECTED_TERMS_FILE", "")
    candidates: list[Path] = []
    if terms_file:
        base = Path(terms_file)
        candidates.extend([base, base.with_suffix(".txt")])
    terms: list[str] = []
    for candidate in candidates:
        terms.extend(read_protected_terms_file(candidate))
    seen: set[str] = set()
    output: list[str] = []
    for term in terms:
        clean = normalize_protected_term(term)
        if len(clean) < 2 or clean in seen:
            continue
        seen.add(clean)
        output.append(term)
    return tuple(output)


PROTECTED_COMPACT_BOUNDARY_WORDS = tuple(dict.fromkeys((*BASE_PROTECTED_COMPACT_BOUNDARY_WORDS, *load_runtime_protected_compact_terms())))


class JsonArgumentParser(argparse.ArgumentParser):
    """Emit usage errors as machine-readable JSON lines (exit code 2)."""

    def error(self, message: str) -> None:
        print(
            json.dumps({"ok": False, "error": f"usage error: {message}"}, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)


def configure_stdout_encoding() -> None:
    """Keep the final JSON line readable on non-UTF-8 Windows consoles."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def find_ffmpeg() -> str | None:
    candidate = os.environ.get("FFMPEG_PATH", "").strip()
    if candidate and Path(candidate).is_file():
        return candidate
    return shutil.which("ffmpeg")


def resolve_auto_device() -> str:
    """Pick cuda only when ctranslate2 actually sees a CUDA device."""
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count() or 0) > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def main() -> int:
    configure_stdout_encoding()
    parser = JsonArgumentParser(description="Transcribe an audio file to SRT.")
    parser.add_argument("--audio", required=True, help="Input WAV/audio file path.")
    parser.add_argument("--out", required=True, help="Output SRT file path.")
    parser.add_argument("--json-out", default=None, help="Optional sidecar JSON path with word-level timing.")
    parser.add_argument("--model", default="small", help="faster-whisper model name or local path.")
    parser.add_argument(
        "--backend",
        choices=["faster-whisper", "mlx"],
        default="faster-whisper",
        help="faster-whisper (CTranslate2, CPU/CUDA) or mlx (Apple Silicon GPU; --model is a local MLX model dir).",
    )
    parser.add_argument(
        "--vad-decode",
        choices=["concat", "clips", "windows"],
        default="concat",
        help="mlx only: VAD speech as one stream (concat), each chunk alone (clips), or chunks merged into <=30 s windows (windows).",
    )
    parser.add_argument(
        "--segmentation",
        choices=["word-timed", "sentence"],
        default="word-timed",
        help="word-timed: rebuilt captions, LLM re-segmentation later; sentence: Whisper segments as sentence-mode cues.",
    )
    parser.add_argument("--language", default=None, help="Optional language code, for example zh or en.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    parser.add_argument("--compute-type", default="auto", help="auto, int8, float16, etc.")
    parser.add_argument("--no-vad-filter", action="store_true", help="Disable faster-whisper VAD filtering.")
    parser.add_argument(
        "--vad-min-silence-duration-ms",
        type=int,
        default=500,
        help="Minimum silence duration used by VAD splitting (300-3000).",
    )
    parser.add_argument("--vad-threshold", type=float, default=0.40, help="Silero VAD speech threshold.")
    parser.add_argument("--vad-method", default="silero_v4", choices=["silero_v4"], help="VAD detector method.")
    parser.add_argument("--no-word-timestamps", action="store_true", help="Disable word-level timestamps.")
    parser.add_argument(
        "--prompt-terms",
        default="",
        help="Space-separated protected/glossary terms folded into initial_prompt to bias decoding.",
    )
    parser.add_argument("--denoise", choices=["off", "mdx-net"], default="off", help="Optional denoise preprocessing.")
    parser.add_argument(
        "--detect-language-only",
        action="store_true",
        help="Detect the spoken language on the first ~60s, print JSON, and exit.",
    )
    args = parser.parse_args()

    if not 300 <= args.vad_min_silence_duration_ms <= 3000:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"--vad-min-silence-duration-ms must be between 300 and 3000 (got {args.vad_min_silence_duration_ms}).",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "faster-whisper is not installed. Run: uv pip install faster-whisper",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 42

    audio_path = Path(args.audio)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recognition_audio_path = audio_path

    if args.denoise == "mdx-net":
        recognition_audio_path = denoise_with_mdx_net(audio_path)

    if args.backend == "mlx":
        try:
            import mlx_whisper  # noqa: F401
            from mlx_whisper_backend import MlxWhisperModel
        except ImportError as exc:
            print(
                json.dumps(
                    {"ok": False, "error": f"mlx-whisper is not available ({exc}). Run: uv pip install mlx-whisper"},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 42
        # MLX runs float16 on the Apple GPU; --device/--compute-type are CTranslate2 settings.
        device = "mlx"
        compute_type = "float16"
    else:
        device = resolve_auto_device() if args.device == "auto" else args.device
        if args.compute_type == "auto":
            compute_type = "int8" if device == "cpu" else "float16"
        else:
            compute_type = args.compute_type

    audio_duration = probe_audio_duration(audio_path)
    report_progress("Preparing ASR", 3, duration=audio_duration, detail=f"device={device}, compute_type={compute_type}")
    report_progress("Loading Whisper model", 8, duration=audio_duration, detail=args.model)
    cuda_fallback_done = False
    while True:
        try:
            if args.backend == "mlx":
                def report_failed_decode(segment):
                    report_warning(
                        "failed-decode-dropped",
                        f"Dropped a failed decode at {float(segment.get('start', 0)):.1f}s "
                        f"(compression {segment.get('compression_ratio')}, logprob {segment.get('avg_logprob')}): "
                        f"{str(segment.get('text', ''))[:40]}",
                    )

                def report_unheard_decode(segment):
                    report_warning(
                        "unheard-decode-dropped",
                        f"Dropped text the audio has no speech for at {float(segment.get('start', 0)):.1f}s "
                        f"(no-speech {segment.get('no_speech_prob')}, {segment.get('heard_speech_seconds', 0):.2f}s of speech): "
                        f"{str(segment.get('text', ''))[:40]}",
                    )

                model = MlxWhisperModel(args.model, vad_decode=args.vad_decode, on_failed_decode=report_failed_decode, on_unheard_decode=report_unheard_decode)
            else:
                model = WhisperModel(args.model, device=device, compute_type=compute_type)
            report_progress("Model loaded", 15, duration=audio_duration)
            if args.detect_language_only:
                report_progress("Detecting language", 30, duration=audio_duration)

                def probe_window(offset_seconds: float):
                    clip = decode_audio_head(recognition_audio_path, seconds=60.0, offset=offset_seconds)
                    if clip is None or len(clip) < 16000:  # under 1 s of audio
                        return None
                    # transcribe() runs language detection eagerly and returns a
                    # lazy generator, so each probe only costs one detection
                    # window of encoding.
                    _, probe_info = model.transcribe(clip, beam_size=1)
                    return {
                        "language": str(getattr(probe_info, "language", "") or ""),
                        "probability": float(getattr(probe_info, "language_probability", 0) or 0),
                        "offset": offset_seconds,
                    }

                candidates = [result for result in [probe_window(0.0)] if result]
                # A head window full of music/silence yields a garbage guess
                # (e.g. en @ 47% on a Japanese video whose dialogue starts
                # later). When the head result is weak, sample two windows
                # deeper into the file and let the best window win.
                head_probability = candidates[0]["probability"] if candidates else 0.0
                if head_probability < 0.75 and (audio_duration or 0) > 180:
                    for ratio in (0.4, 0.7):
                        extra = probe_window(audio_duration * ratio)
                        if extra:
                            candidates.append(extra)
                best = pick_best_language_detection(candidates)
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "detectOnly": True,
                            "language": best["language"] if best else "",
                            "languageProbability": best["probability"] if best else 0.0,
                            "windowsProbed": len(candidates),
                        },
                        ensure_ascii=False,
                    )
                )
                return 0
            raw_segments, info, duration = collect_segments(
                model,
                recognition_audio_path,
                args.language,
                not args.no_vad_filter,
                args.vad_min_silence_duration_ms,
                args.vad_threshold,
                args.vad_method,
                not args.no_word_timestamps,
                audio_duration,
                prompt_terms=args.prompt_terms,
            )
            break
        except RuntimeError as exc:
            if device == "cuda" and not cuda_fallback_done:
                # Explicitly requested CUDA but the runtime failed: retry once
                # on cpu/int8 instead of failing the whole job (exit 46 path).
                cuda_fallback_done = True
                device = "cpu"
                compute_type = "int8"
                report_warning(
                    "cuda-runtime-fallback",
                    f"CUDA execution failed ({exc}); retrying once on cpu/int8.",
                )
                report_progress(
                    "Retrying on CPU after CUDA failure",
                    8,
                    duration=audio_duration,
                    detail="device=cpu, compute_type=int8",
                )
                continue
            message = str(exc)
            if "cublas64_12" in message.lower() or "cudnn" in message.lower():
                message = (
                    "CUDA runtime is incomplete for faster-whisper. "
                    "Install CUDA 12.x runtime libraries such as cublas64_12.dll, or switch ASR device to CPU."
                )
            print(json.dumps({"ok": False, "error": message}, ensure_ascii=False), file=sys.stderr)
            return 46

    last_end = raw_segments[-1]["end"] if raw_segments else 0.0
    # probe_audio_duration only knows WAV; fall back to the decoded duration so
    # the no-VAD safety net (including the VAD zero-output case) also works for
    # compressed formats.
    retry_reference_duration = audio_duration or duration
    if should_retry_without_vad(args.no_vad_filter, retry_reference_duration, raw_segments, last_end):
        retry_language = choose_retry_language(args.language, info, raw_segments)
        retry_offset = get_tail_retry_offset(raw_segments, retry_reference_duration)
        retry_audio_path = recognition_audio_path
        temporary_retry_audio = None
        report_progress(
            "VAD ended early, retrying missing tail without VAD",
            20,
            current=last_end,
            duration=audio_duration,
            segmentCount=len(raw_segments),
            detail=f"locked_language={retry_language or 'auto'}, tail_start={format_time(retry_offset).replace(',', '.')}",
        )
        try:
            if retry_offset > 0.0:
                sliced_audio_path = create_tail_audio(recognition_audio_path, retry_offset)
                if sliced_audio_path != recognition_audio_path:
                    retry_audio_path = sliced_audio_path
                    temporary_retry_audio = sliced_audio_path
                else:
                    # Non-WAV input without ffmpeg: retry the whole file without
                    # VAD and rely on merge-time dedup instead of shifting every
                    # retry segment by the offset (which duplicated the tail).
                    retry_offset = 0.0
            retry_segments, retry_info, retry_duration = collect_segments(
                model,
                retry_audio_path,
                retry_language,
                False,
                args.vad_min_silence_duration_ms,
                args.vad_threshold,
                args.vad_method,
                not args.no_word_timestamps,
                max(0.0, retry_reference_duration - retry_offset),
                time_offset=retry_offset,
                report_duration=retry_reference_duration,
                prompt_terms=args.prompt_terms,
            )
            # The base prompt only: glossary terms are not hallucinations,
            # and a real tail line may be one of them.
            retry_segments, hallucinated_count = filter_hallucinated_tail_segments(
                retry_segments,
                get_initial_prompt(retry_language),
            )
            if hallucinated_count:
                report_warning(
                    "tail-hallucination-filter",
                    f"Dropped {hallucinated_count} hallucinated segment(s) from the no-VAD tail retry "
                    "(prompt echo / repetition loops on non-speech audio).",
                )
            raw_segments = merge_retry_tail_segments(raw_segments, retry_segments, last_end)
            duration = max(duration, retry_duration, retry_reference_duration)
            if not getattr(info, "language", "") and getattr(retry_info, "language", ""):
                info = retry_info
        finally:
            if temporary_retry_audio:
                try:
                    temporary_retry_audio.unlink(missing_ok=True)
                except Exception:
                    pass

    report_progress("Rebuilding subtitle segments", 92, duration=duration, segmentCount=len(raw_segments))
    subtitle_segments = (
        rebuild_sentence_segments_whisper(raw_segments)
        if args.segmentation == "sentence"
        else rebuild_sentence_segments(raw_segments)
    )
    segment_count = len(subtitle_segments)

    if segment_count == 0:
        if out_path.exists():
            out_path.unlink()
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "No valid speech segments were recognized in the extracted audio.",
                    "language": getattr(info, "language", ""),
                    "languageProbability": getattr(info, "language_probability", 0),
                    "duration": duration,
                    "segmentCount": 0,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 43

    rows = []
    for index, segment in enumerate(subtitle_segments, start=1):
        rows.append(str(index))
        rows.append(f"{format_time(segment['start'])} --> {format_time(segment['end'])}")
        rows.append(segment["text"])
        rows.append("")

    out_path.write_text("\n".join(rows), encoding="utf-8")
    json_out_path = Path(args.json_out) if args.json_out else out_path.with_suffix(".segments.json")
    write_transcript_sidecar_json(
        json_out_path,
        raw_segments,
        subtitle_segments,
        info,
        duration,
        {
            "model": args.model,
            "backend": args.backend,
            "vadDecode": args.vad_decode,
            "segmentation": args.segmentation,
            "language": args.language,
            "device": device,
            "computeType": compute_type,
            "vadFilter": not args.no_vad_filter,
            "vadMinSilenceDurationMs": args.vad_min_silence_duration_ms,
            "vadThreshold": args.vad_threshold,
            "vadMethod": args.vad_method,
            "wordTimestamps": not args.no_word_timestamps,
            "denoise": args.denoise,
        },
    )
    report_progress("Recognition complete", 100, duration=duration, segmentCount=segment_count)

    print(
        json.dumps(
            {
                "ok": True,
                "language": getattr(info, "language", ""),
                "languageProbability": getattr(info, "language_probability", 0),
                "duration": duration,
                "rawSegmentCount": len(raw_segments),
                "segmentCount": segment_count,
                "vadFilter": not args.no_vad_filter,
                "vadMinSilenceDurationMs": args.vad_min_silence_duration_ms,
                "vadThreshold": args.vad_threshold,
                "vadMethod": args.vad_method,
                "wordTimestamps": not args.no_word_timestamps,
                "denoise": args.denoise,
                "output": str(out_path),
                "jsonOutput": str(json_out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def write_transcript_sidecar_json(
    json_path: Path,
    raw_segments: list[dict],
    subtitle_segments: list[dict],
    info,
    duration: float,
    config: dict,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    no_speech_spans = collect_no_speech_prob_spans(raw_segments)
    payload = {
        "schema": "ai-subtitle-studio.transcript.v1",
        "language": getattr(info, "language", "") or config.get("language") or "",
        "languageProbability": getattr(info, "language_probability", 0),
        "duration": duration,
        "config": config,
        "words": [
            serialize_sidecar_word(segment)
            for segment in raw_segments
            if normalize_space(segment.get("text", ""))
        ],
        "segments": [
            serialize_sidecar_segment(index, segment, no_speech_spans)
            for index, segment in enumerate(subtitle_segments, start=1)
            if normalize_space(segment.get("text", ""))
        ],
    }
    if config.get("segmentation") == "sentence":
        # Engine-segmented sentences: the server keeps them and runs boundary
        # repair, exactly as for faster-whisper-XXL --sentence (whose sidecar
        # carries no words; FunASR's keeps them, like this one).
        payload["sentenceMode"] = True
        payload["engine"] = f"whisper-{config.get('backend') or 'faster-whisper'}-sentence"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_no_speech_prob_spans(raw_segments: list[dict]) -> list[tuple[float, float, float]]:
    """(start, end, no_speechProb) spans captured from recognizer segments."""
    spans: list[tuple[float, float, float]] = []
    for segment in raw_segments or []:
        probability = segment.get("no_speechProb")
        if probability is None:
            continue
        try:
            spans.append((
                float(segment.get("start", 0.0)),
                float(segment.get("end", 0.0)),
                float(probability),
            ))
        except (TypeError, ValueError):
            continue
    return spans


def sidecar_segment_no_speech_prob(segment: dict, spans: list[tuple[float, float, float]]) -> float | None:
    """Cue-level no_speech_prob: max over recognizer spans overlapping the cue.

    Subtitle cues are rebuilt (split/merged/retimed) after collection, so the
    segment-level value is recovered by time overlap against the raw spans
    instead of being threaded through every repair pass.
    """
    if not spans:
        return None
    try:
        start = float(segment["start"])
        end = float(segment["end"])
    except (KeyError, TypeError, ValueError):
        return None
    values = [probability for span_start, span_end, probability in spans if span_start < end and span_end > start]
    return max(values) if values else None


MUSIC_NOTE_CHARS = "♪♫"


def is_music_caption(text: str, no_speech_prob: float | None) -> bool:
    """Conservative music/song cue marker. Flags only; text is never dropped.

    A cue is music when its text is wrapped in ♪/♫, or when the recognizer
    doubts there is speech at all (no_speech_prob >= 0.6) and the text shows
    lyric features: music notes, a trailing ~, or heavy CJK prolonged-sound
    marks. Missing no_speech_prob simply skips the probability-gated branch.
    """
    clean = normalize_space(text)
    if not clean:
        return False
    if clean[0] in MUSIC_NOTE_CHARS and clean[-1] in MUSIC_NOTE_CHARS:
        return True
    if no_speech_prob is None or no_speech_prob < 0.6:
        return False
    if any(char in clean for char in MUSIC_NOTE_CHARS):
        return True
    if clean.endswith(("~", "〜", "～")):
        return True
    compact = re.sub(r"\s+", "", clean)
    prolonged = compact.count("ー")
    if re.search(r"ー{2,}", compact):
        return True
    return prolonged >= 3 and prolonged / max(1, len(compact)) >= 0.3


def serialize_sidecar_segment(
    index: int,
    segment: dict,
    no_speech_spans: list[tuple[float, float, float]],
) -> dict:
    entry = {
        "id": index,
        "start": round(float(segment["start"]), 3),
        "end": round(float(segment["end"]), 3),
        "sourceText": normalize_space(segment.get("text", "")),
        "wordStart": segment.get("wordStart"),
        "wordEnd": segment.get("wordEnd"),
    }
    no_speech_prob = sidecar_segment_no_speech_prob(segment, no_speech_spans)
    if no_speech_prob is not None:
        entry["no_speechProb"] = round(no_speech_prob, 4)
    if is_music_caption(segment.get("text", ""), no_speech_prob):
        entry["music"] = True
    return entry


def serialize_sidecar_word(segment: dict) -> dict:
    word = {
        "start": round(float(segment["start"]), 3),
        "end": round(float(segment["end"]), 3),
        "text": normalize_space(segment.get("text", "")),
    }
    if segment.get("probability") is not None:
        word["probability"] = round(float(segment["probability"]), 4)
    if segment.get("segmentId") is not None:
        word["segmentId"] = segment.get("segmentId")
    for key in ("segmentStart", "segmentEnd"):
        if segment.get(key) is not None:
            word[key] = round(float(segment[key]), 3)
    return word


def collect_segments(
    model,
    audio_path: Path,
    language: str | None,
    vad_filter: bool,
    vad_silence_ms: int,
    vad_threshold: float,
    vad_method: str,
    word_timestamps: bool,
    audio_duration: float,
    time_offset: float = 0.0,
    report_duration: float | None = None,
    prompt_terms: str = "",
) -> tuple[list[dict], object, float]:
    # The language guidance prompt is for faster-whisper only: the MLX decoder
    # keeps it in front of every window, where it primed subtitle-style
    # hallucinations (see MlxWhisperModel.language_guidance_prompt).
    guidance_language = language if getattr(model, "language_guidance_prompt", True) else None
    initial_prompt = get_initial_prompt(guidance_language, prompt_terms)
    vad_parameters = {
        "min_silence_duration_ms": vad_silence_ms,
        "threshold": vad_threshold,
    }
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=vad_filter,
        vad_parameters=vad_parameters,
        beam_size=5,
        # Conditioning on the previous window lets the decoder reuse dialogue
        # context (e.g. 患っている nearby makes 患っていらっしゃる win over the
        # homophone 忘れて). VideoCaptioner runs with the same default. VAD plus
        # faster-whisper's compression-ratio reset guard against the repetition
        # loops this option used to cause.
        condition_on_previous_text=True,
        word_timestamps=word_timestamps,
        initial_prompt=initial_prompt,
    )

    local_duration = float(getattr(info, "duration", 0) or audio_duration or 0)
    duration = max(local_duration + time_offset, report_duration or 0.0)
    progress_duration = float(report_duration or duration or local_duration or 0)
    report_progress(
        "Starting recognition",
        18,
        current=time_offset,
        duration=progress_duration,
        detail=(
            f"language={getattr(info, 'language', '')}, "
            f"vad={'on' if vad_filter else 'off'}, "
            f"vad_threshold={vad_threshold:.2f}, "
            f"vad_method={vad_method}, "
            f"word_timestamps={'on' if word_timestamps else 'off'}"
        ),
    )
    decode_reports_progress = hasattr(model, "on_progress")
    if decode_reports_progress:
        # The MLX backend decodes everything on the first next() below and the
        # segments then arrive in one burst: report from inside the decode
        # instead of per segment.
        model.on_progress = make_decode_progress_reporter(local_duration, time_offset, progress_duration)
    raw_segments = []
    last_report_at = 0.0
    for segment_index, segment in enumerate(segments):
        text = normalize_space(segment.text)
        if not text:
            continue
        words = collect_word_segments(segment, segment_index)
        if words:
            raw_segments.extend(offset_segments(words, time_offset))
        else:
            fallback_entry = {
                "start": float(segment.start) + time_offset,
                "end": float(segment.end) + time_offset,
                "text": text,
                "segmentId": segment_index,
                "segmentStart": float(segment.start) + time_offset,
                "segmentEnd": float(segment.end) + time_offset,
            }
            no_speech_prob = getattr(segment, "no_speech_prob", None)
            if no_speech_prob is not None:
                fallback_entry["no_speechProb"] = round(float(no_speech_prob), 4)
            raw_segments.append(fallback_entry)
        now = time.monotonic()
        if not decode_reports_progress and now - last_report_at >= 0.8:
            current = float(segment.end) + time_offset
            percent = 18 + min(72, int((current / max(progress_duration, 1.0)) * 72))
            report_progress(
                "Recognizing",
                percent,
                current=current,
                duration=progress_duration,
                segmentCount=len(raw_segments),
                detail=text[:80],
            )
            last_report_at = now
    return raw_segments, info, duration


def make_decode_progress_reporter(local_duration: float, time_offset: float = 0.0, progress_duration: float | None = None, clock=time.monotonic):
    """Turn a decoded share (0-1) into the Recognizing events collect_segments
    emits per segment: the same percent range and timeline (time_offset for
    the tail retry), at most every DECODE_PROGRESS_INTERVAL seconds plus the
    final one."""
    progress_duration = float(progress_duration or local_duration or 0)
    last_report_at = None

    def report(fraction: float) -> None:
        nonlocal last_report_at
        now = clock()
        if fraction < 1.0 and last_report_at is not None and now - last_report_at < DECODE_PROGRESS_INTERVAL:
            return
        last_report_at = now
        current = time_offset + fraction * local_duration
        report_progress(
            "Recognizing",
            18 + min(72, int((current / max(progress_duration, 1.0)) * 72)),
            current=current,
            duration=progress_duration,
            detail="decoding on the Apple GPU (MLX)",
        )

    return report


def offset_segments(segments: list[dict], offset: float) -> list[dict]:
    if not offset:
        return segments
    return [
        {
            **segment,
            "start": float(segment["start"]) + offset,
            "end": float(segment["end"]) + offset,
            "segmentStart": float(segment.get("segmentStart", segment["start"])) + offset,
            "segmentEnd": float(segment.get("segmentEnd", segment["end"])) + offset,
        }
        for segment in segments
    ]


def _get_language_initial_prompt(language: str | None) -> str | None:
    code = normalize_space(language or "").lower()
    if code.startswith("ja"):
        return "\u4ee5\u4e0b\u306f\u65e5\u672c\u8a9e\u306e\u6620\u753b\u5b57\u5e55\u3067\u3059\u3002\u81ea\u7136\u306a\u53e5\u8aad\u70b9\uff08\u3002\u3001\uff01\uff1f\uff09\u3092\u88dc\u3044\u3001\u6587\u306e\u9014\u4e2d\u3067\u4e0d\u81ea\u7136\u306b\u5207\u3089\u306a\u3044\u3067\u304f\u3060\u3055\u3044\u3002"
    if code.startswith("ko"):
        return "\ub2e4\uc74c\uc740 \ud55c\uad6d\uc5b4 \uc790\ub9c9\uc785\ub2c8\ub2e4. \uc790\uc5f0\uc2a4\ub7ec\uc6b4 \ubb38\uc7a5 \ubd80\ud638\uc640 \ub744\uc5b4\uc4f0\uae30\ub97c \uc720\uc9c0\ud558\uace0 \ubb38\uc7a5 \uc911\uac04\uc744 \ubd80\uc790\uc5f0\uc2a4\ub7fd\uac8c \ub04a\uc9c0 \ub9c8\uc138\uc694."
    return None


def get_initial_prompt(language: str | None, prompt_terms: str = "") -> str | None:
    base = _get_language_initial_prompt(language)
    terms = normalize_space(prompt_terms or "")
    if terms and base:
        return f"{base} {terms}"
    return base or terms or None


def should_retry_without_vad(no_vad_filter: bool, audio_duration: float, raw_segments: list[dict], last_end: float) -> bool:
    if no_vad_filter or not audio_duration:
        return False
    if not raw_segments:
        # VAD suppressed the entire file: allow one whole-file no-VAD retry.
        return True
    missing_tail = max(0.0, audio_duration - last_end)
    missing_ratio = missing_tail / max(audio_duration, 1.0)
    dynamic_tail_threshold = min(300.0, max(75.0, audio_duration * 0.08))
    if audio_duration < 300.0:
        dynamic_tail_threshold = min(dynamic_tail_threshold, max(3.0, audio_duration * 0.12))
    return last_end < audio_duration * 0.88 and missing_tail >= dynamic_tail_threshold and missing_ratio >= 0.08


def choose_retry_language(config_language: str | None, info, raw_segments: list[dict]) -> str | None:
    explicit_language = normalize_space(config_language or "").lower()
    if explicit_language and explicit_language != "auto":
        return explicit_language

    detected_language = normalize_space(getattr(info, "language", "") or "").lower()
    try:
        language_probability = float(getattr(info, "language_probability", 0) or 0)
    except Exception:
        language_probability = 0.0
    script_language = infer_language_from_segments(raw_segments)

    if script_language in {"ja", "ko", "zh"} and (
        detected_language in {"", "en"} or language_probability < 0.75 or script_language == detected_language
    ):
        return script_language
    if detected_language:
        return detected_language
    return script_language


def infer_language_from_segments(raw_segments: list[dict]) -> str | None:
    text = "".join(normalize_space(segment.get("text", "")) for segment in raw_segments[:2000])
    if not text:
        return None

    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    hangul = len(re.findall(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", text))
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))

    if kana >= 3 or (kana >= 1 and kana >= cjk * 0.05):
        return "ja"
    if hangul >= 3:
        return "ko"
    if cjk >= 3 and cjk >= latin:
        return "zh"
    if latin >= 10:
        return "en"
    return None


def get_tail_retry_offset(raw_segments: list[dict], audio_duration: float) -> float:
    if not raw_segments:
        return 0.0
    last_end = max(float(segment.get("end", 0) or 0) for segment in raw_segments)
    overlap_seconds = 2.0
    return max(0.0, min(last_end - overlap_seconds, max(0.0, audio_duration - 1.0)))


def create_tail_audio(audio_path: Path, start_seconds: float) -> Path:
    """Return an audio file containing only the tail from `start_seconds`.

    Returns the original path when the tail cannot be cut (non-WAV without a
    working ffmpeg); callers must then retry with offset 0 and rely on
    merge-time dedup instead of shifting timestamps.
    """
    if audio_path.suffix.lower() != ".wav":
        return create_tail_audio_with_ffmpeg(audio_path, start_seconds)

    descriptor, temp_name = tempfile.mkstemp(prefix="subtitle-tail-", suffix=".wav")
    os.close(descriptor)
    output_path = Path(temp_name)

    with wave.open(str(audio_path), "rb") as source:
        params = source.getparams()
        frame_rate = float(source.getframerate() or 1)
        start_frame = max(0, min(source.getnframes(), int(start_seconds * frame_rate)))
        source.setpos(start_frame)
        with wave.open(str(output_path), "wb") as target:
            target.setparams(params)
            while True:
                chunk = source.readframes(16000 * 30)
                if not chunk:
                    break
                target.writeframes(chunk)

    return output_path


def create_tail_audio_with_ffmpeg(audio_path: Path, start_seconds: float) -> Path:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return audio_path
    descriptor, temp_name = tempfile.mkstemp(prefix="subtitle-tail-", suffix=".wav")
    os.close(descriptor)
    output_path = Path(temp_name)
    try:
        completed = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss", f"{max(0.0, start_seconds):.3f}",
                "-i", str(audio_path),
                "-ac", "1",
                "-ar", "16000",
                "-f", "wav",
                str(output_path),
            ],
            capture_output=True,
            timeout=600,
        )
        if completed.returncode == 0 and output_path.stat().st_size > 44:
            return output_path
    except Exception:
        pass
    try:
        output_path.unlink(missing_ok=True)
    except Exception:
        pass
    return audio_path


def pick_best_language_detection(candidates: list[dict]) -> dict | None:
    """Pick the winner among detection windows.

    The language seen by the most windows wins (agreement beats one lucky
    high-probability window); within that language the highest-probability
    window is returned. Ties on count fall back to overall best probability.
    """
    scored = [
        candidate for candidate in (candidates or [])
        if candidate and str(candidate.get("language", "") or "").strip()
    ]
    if not scored:
        return None
    counts: dict[str, int] = {}
    for candidate in scored:
        language = str(candidate["language"]).strip().lower()
        counts[language] = counts.get(language, 0) + 1
    best_count = max(counts.values())
    leaders = {language for language, count in counts.items() if count == best_count}
    in_leaders = [c for c in scored if str(c["language"]).strip().lower() in leaders]
    return max(in_leaders, key=lambda c: float(c.get("probability", 0) or 0))


# --- No-VAD tail-retry hallucination guard -----------------------------------
# Transcribing a long non-speech tail without VAD invites classic Whisper
# failure loops: the initial_prompt echoed back as "recognition", and endless
# あっあっ/ああああ repetitions. These filters run ONLY on the tail-retry
# segments (never the main pass), so real content stays untouched.

TAIL_LOOP_MIN_CHARS = 6

def is_repetition_loop_text(text: str) -> bool:
    stripped = RETRY_TEXT_STRIP_RE.sub("", normalize_space(text or ""))
    if len(stripped) < TAIL_LOOP_MIN_CHARS:
        return False
    if len(set(stripped)) <= 2:
        return True
    for unit_len in (1, 2, 3):
        unit = stripped[:unit_len]
        repeats = len(stripped) // unit_len
        if (
            repeats >= 4
            and unit * repeats == stripped[: unit_len * repeats]
            and unit_len * repeats >= len(stripped) * 0.85
        ):
            return True
    return False


def group_entries_by_segment(entries: list[dict]) -> list[list[dict]]:
    """Word entries of one Whisper segment (same segmentId, consecutive) form
    one group; entries without a segmentId stand alone."""
    groups: list[list[dict]] = []
    for entry in entries or []:
        segment_id = entry.get("segmentId")
        if groups and segment_id is not None and groups[-1][-1].get("segmentId") == segment_id:
            groups[-1].append(entry)
        else:
            groups.append([entry])
    return groups


def filter_hallucinated_tail_segments(segments: list[dict], initial_prompt: str | None) -> tuple[list[dict], int]:
    """Drops prompt echoes and repetition loops from the no-VAD tail retry.
    With word timestamps the retry yields word entries; every rule judges the
    whole Whisper segment (prompt echoes are 8+ characters, loops repeat
    multi-word lines), and a dropped segment takes all its words along."""
    prompt_stripped = RETRY_TEXT_STRIP_RE.sub("", normalize_space(initial_prompt or ""))
    kept: list[dict] = []
    dropped = 0
    run_text = ""
    run_count = 0
    for group in group_entries_by_segment(segments):
        text = ""
        for entry in group:
            text = join_text(text, str(entry.get("text", "")))
        text = normalize_space(text)
        stripped = RETRY_TEXT_STRIP_RE.sub("", text)
        drop = False
        if not stripped:
            drop = True
        elif prompt_stripped and len(stripped) >= 8 and (stripped in prompt_stripped or prompt_stripped in stripped):
            # The punctuation-guidance initial_prompt echoed back verbatim.
            drop = True
        elif is_repetition_loop_text(text):
            drop = True
        elif stripped == run_text:
            # The same line looping over and over: keep the first two
            # occurrences (real dialogue does repeat), drop the rest.
            run_count += 1
            if run_count >= 3:
                drop = True
        else:
            run_text = stripped
            run_count = 1
        if drop:
            dropped += 1
        else:
            kept.extend(group)
    return kept, dropped


def merge_retry_tail_segments(existing_segments: list[dict], retry_segments: list[dict], previous_last_end: float) -> list[dict]:
    cutoff = max(0.0, float(previous_last_end or 0) - 0.25)
    merged = [dict(segment) for segment in existing_segments]
    for segment in retry_segments:
        start = float(segment.get("start", 0) or 0)
        end = float(segment.get("end", start) or start)
        text = normalize_space(segment.get("text", ""))
        if not text or end <= cutoff:
            continue
        if is_duplicate_retry_segment(merged, start, end, text):
            continue
        merged.append({**segment, "start": start, "end": end, "text": text})
    return sorted(merged, key=lambda item: (float(item.get("start", 0) or 0), float(item.get("end", 0) or 0)))


def is_duplicate_retry_segment(existing_segments: list[dict], start: float, end: float, text: str) -> bool:
    for previous in reversed(existing_segments[-40:]):
        previous_text = normalize_space(previous.get("text", ""))
        if not previous_text:
            continue
        previous_start = float(previous.get("start", 0) or 0)
        previous_end = float(previous.get("end", previous_start) or previous_start)
        time_close = abs(previous_start - start) <= 0.35 or abs(previous_end - end) <= 0.35
        intervals_overlap = min(previous_end, end) - max(previous_start, start) > 0.05
        if previous_text == text:
            # Exact text still needs tight timing: legit repeated lines ("はい。"
            # twice, lyric refrains) are seconds apart and must survive.
            if time_close:
                return True
            continue
        if (time_close or intervals_overlap) and retry_texts_near_duplicate(previous_text, text):
            return True
    return False


RETRY_TEXT_STRIP_RE = re.compile(r"[\s.,!?;:'\"()\[\]\-‐-―。、，．！？；：…‥・「」『』（）【】〈〉《》～~]+")


def normalize_retry_text(text: str) -> str:
    """Aggressive normalization for cross-pass dedup: drop punctuation/space so
    the same utterance recognized with punctuation differences still matches."""
    return RETRY_TEXT_STRIP_RE.sub("", str(text or "")).lower()


def retry_texts_near_duplicate(previous_text: str, text: str) -> bool:
    a = normalize_retry_text(previous_text)
    b = normalize_retry_text(text)
    if not a or not b or a == b:
        return bool(a) and a == b
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 2 and shorter in longer:
        return True
    common = 0
    for left, right in zip(a, b):
        if left != right:
            break
        common += 1
    if common / max(len(a), len(b)) >= 0.8:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def collect_word_segments(segment, segment_id: int = 0) -> list[dict]:
    segment_start = float(getattr(segment, "start", 0.0) or 0.0)
    segment_end = float(getattr(segment, "end", segment_start) or segment_start)
    segment_text = normalize_space(getattr(segment, "text", ""))
    no_speech_prob = getattr(segment, "no_speech_prob", None)
    words = []
    needs_repair = False
    carried_text = ""
    for word in getattr(segment, "words", None) or []:
        text = normalize_space(getattr(word, "word", ""))
        start = getattr(word, "start", None)
        end = getattr(word, "end", None)
        if not text or start is None or end is None:
            continue
        if carried_text:
            text = join_text(carried_text, text)
            carried_text = ""
        start = float(start)
        end = float(end)
        if start < segment_start - 0.25 or end > segment_end + 0.25:
            needs_repair = True
        start = min(max(start, segment_start), segment_end)
        end = min(max(end, start + 0.001), segment_end)
        if end <= start:
            needs_repair = True
            # Clamping collapsed this word to an empty range. Merge its text
            # into the previous valid word (or carry it to the next one) so
            # recognized text is never dropped.
            if words:
                words[-1]["text"] = join_text(words[-1]["text"], text)
            else:
                carried_text = text
            continue
        if words and start < float(words[-1]["end"]) - 0.05:
            needs_repair = True
        entry = {
            "start": start,
            "end": end,
            "text": text,
            "segmentId": segment_id,
            "segmentStart": segment_start,
            "segmentEnd": segment_end,
        }
        probability = getattr(word, "probability", None)
        if probability is not None:
            entry["probability"] = round(float(probability), 4)
        if no_speech_prob is not None:
            # Segment-level no_speech_prob from faster-whisper, propagated onto
            # each word so the sidecar can mark likely music/song spans later.
            entry["no_speechProb"] = round(float(no_speech_prob), 4)
        words.append(entry)
    if carried_text and words:
        words[-1]["text"] = join_text(words[-1]["text"], carried_text)
    # When no word survived, carried text (and every other word) is preserved by
    # the caller's segment-level fallback entry.
    return repair_word_segments_with_anchor(words, segment_start, segment_end, segment_text, needs_repair)


def repair_word_segments_with_anchor(
    words: list[dict],
    segment_start: float,
    segment_end: float,
    segment_text: str,
    needs_repair: bool = False,
) -> list[dict]:
    """Keep word timings inside their stable Whisper segment anchor.

    For CJK/Korean, faster-whisper word timestamps can jump inside one otherwise
    continuous segment. When the internal gaps are implausible, redistributing
    words over the segment is safer than letting one bad word timestamp create a
    false subtitle boundary several seconds later.
    """
    if not words:
        return words
    segment_duration = max(0.001, segment_end - segment_start)
    text_for_script = segment_text or "".join(normalize_space(word.get("text", "")) for word in words)
    compact_or_korean = COMPACT_SCRIPT_RE.search(text_for_script) is not None or KOREAN_SCRIPT_RE.search(text_for_script) is not None
    max_gap = 0.0
    for index in range(1, len(words)):
        gap = float(words[index]["start"]) - float(words[index - 1]["end"])
        max_gap = max(max_gap, gap)
        if gap < -0.05:
            needs_repair = True

    suspicious_gap = max_gap > max(1.15, segment_duration * 0.22)
    severe_gap = max_gap > max(3.5, segment_duration * 0.48)
    # Gap-triggered whole-segment redistribution only applies to compact
    # (CJK)/Korean scripts. The language context is per-segment script
    # detection on the Whisper segment text (falling back to the joined word
    # texts) via COMPACT_SCRIPT_RE/KOREAN_SCRIPT_RE above — faster-whisper
    # exposes language only at file level (info.language), which cannot tell
    # code-switched segments apart. In Latin-script speech a severe gap is
    # usually a real pause (dramatic beats in English dialogue), and spreading
    # the words evenly would erase it; in CJK/Korean the same shape is almost
    # always a word-timestamp jump. needs_repair (out-of-bounds or overlapping
    # timestamps) still redistributes for every language.
    if len(words) >= 2 and (needs_repair or (compact_or_korean and (suspicious_gap or severe_gap))):
        return redistribute_words_across_segment(words, segment_start, segment_end)
    return words


def redistribute_words_across_segment(words: list[dict], segment_start: float, segment_end: float) -> list[dict]:
    duration = max(0.001, segment_end - segment_start)
    weights = [max(1.0, text_units(normalize_space(word.get("text", "")))) for word in words]
    total_weight = max(1.0, sum(weights))
    cursor = segment_start
    repaired: list[dict] = []
    for index, (word, weight) in enumerate(zip(words, weights)):
        if index == len(words) - 1:
            end = segment_end
        else:
            share = duration * (weight / total_weight)
            min_share = 0.08 if COMPACT_SCRIPT_RE.search(normalize_space(word.get("text", ""))) else 0.12
            end = min(segment_end, cursor + max(min_share, share))
        if end <= cursor:
            end = min(segment_end, cursor + 0.001)
        repaired.append({**word, "start": cursor, "end": end})
        cursor = end
    return repaired


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def probe_audio_duration(audio_path: Path) -> float:
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as handle:
                return handle.getnframes() / float(handle.getframerate() or 1)
        except Exception:
            return 0.0
    return 0.0


def report_progress(stage: str, percent: int, **extra) -> None:
    payload = {
        "event": "asr-progress",
        "stage": stage,
        "percent": max(0, min(100, int(percent))),
        **extra,
    }
    print(json.dumps(payload, ensure_ascii=True), file=sys.stderr, flush=True)


def report_warning(code: str, message: str) -> None:
    """Non-fatal machine-readable warning (must NOT carry ok:false — the caller
    treats any ok:false JSON line as a terminal process error)."""
    payload = {"event": "asr-warning", "code": code, "message": message}
    print(json.dumps(payload, ensure_ascii=True), file=sys.stderr, flush=True)


def decode_audio_head(audio_path: Path, seconds: float = 60.0, sampling_rate: int = 16000, offset: float = 0.0):
    """Decode a `seconds`-long window starting at `offset` for language detection.

    Avoids decoding the whole file into memory: soundfile reads frame ranges
    directly; other formats go through a short ffmpeg clip; without either
    we fall back to the previous full-decode-and-slice behaviour.
    """
    offset = max(0.0, float(offset or 0.0))
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(str(audio_path))
        start_frame = min(info.frames, int(offset * (info.samplerate or sampling_rate)))
        frames = min(info.frames - start_frame, int(seconds * (info.samplerate or sampling_rate)))
        if frames > 0:
            data, source_rate = sf.read(str(audio_path), start=start_frame, frames=frames, dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype("float32")
            if source_rate and int(source_rate) != sampling_rate and len(mono) > 1:
                target_len = max(1, int(len(mono) * sampling_rate / float(source_rate)))
                mono = np.interp(
                    np.arange(target_len) * (float(source_rate) / sampling_rate),
                    np.arange(len(mono)),
                    mono,
                ).astype("float32")
            return mono
    except Exception:
        pass

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        descriptor, temp_name = tempfile.mkstemp(prefix="subtitle-head-", suffix=".wav")
        os.close(descriptor)
        temp_path = Path(temp_name)
        try:
            completed = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss", str(offset),
                    "-t", str(seconds),
                    "-i", str(audio_path),
                    "-ac", "1",
                    "-ar", str(sampling_rate),
                    "-f", "wav",
                    str(temp_path),
                ],
                capture_output=True,
                timeout=120,
            )
            if completed.returncode == 0 and temp_path.stat().st_size > 44:
                from faster_whisper import decode_audio

                return decode_audio(str(temp_path), sampling_rate=sampling_rate)
        except Exception:
            pass
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    from faster_whisper import decode_audio

    audio = decode_audio(str(audio_path), sampling_rate=sampling_rate)
    start_sample = int(offset * sampling_rate)
    return audio[start_sample: start_sample + int(seconds * sampling_rate)]


def denoise_with_mdx_net(audio_path: Path) -> Path:
    try:
        from audio_separator.separator import Separator
    except ImportError:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        "MDX-Net denoise requires audio-separator. "
                        "Install it in the ASR environment first: uv pip install audio-separator"
                    ),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        raise SystemExit(44)

    output_dir = Path(tempfile.mkdtemp(prefix="subtitle-mdx-"))
    # The vocals WAV of the whole video lives here (hundreds of MB): remove it
    # when the process exits, whichever way it ends.
    atexit.register(shutil.rmtree, output_dir, ignore_errors=True)
    separator = Separator(output_dir=str(output_dir), log_level=30)
    separator.load_model()
    output_files = separator.separate(str(audio_path))
    vocals = find_vocal_file(output_dir, output_files)
    if not vocals:
        print(
            json.dumps(
                {"ok": False, "error": "MDX-Net denoise did not produce a vocals file."},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        raise SystemExit(45)
    return vocals


def find_vocal_file(output_dir: Path, output_files: list[str]) -> Path | None:
    candidates = []
    for file_name in output_files or []:
        path = Path(file_name)
        if not path.is_absolute():
            path = output_dir / path
        candidates.append(path)

    candidates.extend(output_dir.glob("*Vocals*"))
    candidates.extend(output_dir.glob("*vocals*"))
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def rebuild_sentence_segments_word_timed(raw_segments: list[dict]) -> list[dict]:
    units = filter_repetition_loop_units(
        filter_hallucinated_timed_units(sanitize_timed_unit_gaps(normalize_timed_units(raw_segments)))
    )
    if not units:
        return []

    captions: list[dict] = []
    current: list[dict] = []
    recent_gaps: list[float] = []

    for unit in units:
        if current:
            gap = max(0.0, float(unit["start"]) - float(current[-1]["end"]))
            if should_start_new_timed_caption(current, unit, gap, recent_gaps):
                captions.extend(split_timed_group_into_captions(current))
                recent_gaps = update_recent_gaps(recent_gaps, gap)
                current = []

        current.append(unit)

        while current and should_force_split_timed_group(current):
            split_index = find_best_timed_split_index(current, force=True)
            if split_index <= 0 or split_index >= len(current):
                break
            captions.extend(split_timed_group_into_captions(current[:split_index]))
            current = current[split_index:]

        if current and should_close_timed_caption(current):
            captions.extend(split_timed_group_into_captions(current))
            current = []

    if current:
        captions.extend(split_timed_group_into_captions(current))

    return finalize_timed_captions(captions)


def finalize_timed_captions(captions: list[dict]) -> list[dict]:
    """Final safety pass for every ASR subtitle before writing SRT.

    Earlier phases build sentence-sized captions. This pass is intentionally
    conservative and fixes only issues that are almost always wrong in subtitles:
    symbol/Latin debris in CJK/Korean runs, orphan fragments, and stale long end
    times. Keeping this as the last gate avoids each upstream heuristic drifting
    in a different direction.
    """
    repaired = [dict(caption) for caption in captions if normalize_space(caption.get("text", ""))]
    for _ in range(3):
        before = json.dumps(
            [(round(float(item.get("start", 0)), 3), round(float(item.get("end", 0)), 3), item.get("text", "")) for item in repaired],
            ensure_ascii=False,
        )
        repaired = filter_hallucinated_timed_units(repaired)
        repaired = repair_cross_segment_orphan_fragments(repaired)
        repaired = repair_distant_internal_tail_fragments(repaired)
        repaired = repair_detached_compact_fragments(repaired)
        repaired = merge_timed_orphan_fragments(repaired)
        repaired = repair_compact_caption_boundaries(repaired)
        repaired = repair_cross_segment_orphan_fragments(repaired)
        repaired = repair_distant_internal_tail_fragments(repaired)
        repaired = split_overlong_timed_captions(repaired)
        repaired = repair_compact_caption_boundaries(repaired)
        repaired = repair_cross_segment_orphan_fragments(repaired)
        repaired = repair_distant_internal_tail_fragments(repaired)
        after = json.dumps(
            [(round(float(item.get("start", 0)), 3), round(float(item.get("end", 0)), 3), item.get("text", "")) for item in repaired],
            ensure_ascii=False,
        )
        if before == after:
            break
    return renumber_timed_captions(repaired)


def normalize_timed_units(raw_segments: list[dict]) -> list[dict]:
    units: list[dict] = []
    for index, segment in enumerate(raw_segments or []):
        text = normalize_space(segment.get("text", ""))
        if not text:
            continue
        try:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", start))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        unit = {
            "index": index,
            "start": max(0.0, start),
            "end": max(start + 0.001, end),
            "text": text,
        }
        for key in ("segmentId", "segmentStart", "segmentEnd", "probability"):
            if key in segment:
                unit[key] = segment.get(key)
        units.append(unit)
    return units


# Generic English loanwords CJK speakers actually say on air. Kept small and
# domain-neutral on purpose — no content-specific proper nouns.
CJK_COMMON_LATIN_LOANWORDS = {
    "news", "live", "music", "show", "event", "service", "radio", "video",
    "song", "dance", "game", "tour", "fan", "stage", "band", "media",
    "comic", "anime",
}


def unit_recognizer_probability(unit: dict) -> float | None:
    """Best recognizer confidence for a short unit.

    Word-level units carry probability directly; captions built by
    make_caption_from_units nest the original word entries under "words".
    """
    probability = unit.get("probability")
    if probability is not None:
        try:
            return float(probability)
        except (TypeError, ValueError):
            return None
    candidates: list[float] = []
    for word in unit.get("words") or []:
        if not isinstance(word, dict):
            continue
        try:
            candidates.append(float(word.get("probability")))
        except (TypeError, ValueError):
            continue
    return max(candidates) if candidates else None


def latin_loanword_has_recognizer_backing(unit: dict, clean: str) -> bool:
    """Decide whether a short Latin token survives CJK-context noise filtering.

    Probability ≥0.5 means the recognizer is confident it heard the word (real
    loanwords like news/live/music in Japanese speech), below 0.35 — or no
    probability at all — falls back to the shape-based noise rule, and the band
    in between survives only for the small generic loanword list above.
    """
    probability = unit_recognizer_probability(unit)
    if probability is None:
        return False
    if probability >= 0.5:
        return True
    if probability >= 0.35:
        return clean.lower() in CJK_COMMON_LATIN_LOANWORDS
    return False


def filter_hallucinated_timed_units(units: list[dict]) -> list[dict]:
    """Drop obvious non-speech debris when the source is predominantly CJK/Korean."""
    if not units:
        return units

    total_chars = 0
    compact_chars = 0
    korean_chars = 0
    for unit in units:
        text = normalize_space(unit.get("text", ""))
        total_chars += len(re.sub(r"\s+", "", text))
        compact_chars += len(COMPACT_SCRIPT_RE.findall(text))
        korean_chars += len(KOREAN_SCRIPT_RE.findall(text))

    dominant_compact = total_chars > 0 and compact_chars / total_chars >= 0.45
    dominant_korean = total_chars > 0 and korean_chars / total_chars >= 0.45
    if not dominant_compact and not dominant_korean:
        return units

    filtered: list[dict] = []
    for unit in units:
        text = normalize_space(unit.get("text", ""))
        if not text:
            continue
        has_main_script = COMPACT_SCRIPT_RE.search(text) or KOREAN_SCRIPT_RE.search(text)
        clean = re.sub(r"\s+", "", text)
        symbol_count = len(re.findall(r"[^\w\s.,!?;:'\"()\[\]\-]", clean, flags=re.UNICODE))
        is_symbol_noise = clean and symbol_count / max(1, len(clean)) >= 0.35
        if has_main_script:
            compact_or_korean_len = len(COMPACT_SCRIPT_RE.findall(text)) + len(KOREAN_SCRIPT_RE.findall(text))
            if is_symbol_noise and compact_or_korean_len <= 4:
                continue
            filtered.append(unit)
            continue

        is_short_latin_noise = (
            re.fullmatch(r"[A-Za-z][A-Za-z'\-]{0,7}", clean) is not None
            and not re.fullmatch(r"[A-Z]{1,5}", clean)
            and clean.lower() not in {"ok", "okay", "yes", "no", "ng", "tv", "sns"}
        )
        if is_short_latin_noise and latin_loanword_has_recognizer_backing(unit, clean):
            is_short_latin_noise = False
        if is_symbol_noise or is_short_latin_noise:
            continue
        filtered.append(unit)
    return filtered


def repetition_loop_text_key(text: str) -> str:
    """Language-agnostic repetition-loop key: lowercase, punctuation-free, folded whitespace."""
    folded = re.sub(r"[^\w\s]+", "", normalize_space(text).lower(), flags=re.UNICODE)
    return normalize_space(folded)


def filter_repetition_loop_units(units: list[dict]) -> list[dict]:
    """Drop language-agnostic whisper repetition loops at the unit level.

    A loop shows up as the same normalized text repeated three or more times in
    a row in time-adjacent units (gap < 1s) — e.g. an English "the the the the"
    spin, which the CJK/Korean debris filter above never sees. Legit immediate
    repeats ("はい。"/"はい。") come in pairs, and lyric-style repeats are
    separated by real gaps, so both survive. Only the first occurrence of a
    >=3 run is kept. Unlike filter_hallucinated_timed_units this rule has no
    language gate; it complements that filter at the same pipeline point.
    """
    if len(units) < 3:
        return list(units)
    keep = [True] * len(units)
    run_start = 0
    run_key = ""
    previous_end: float | None = None
    for index, unit in enumerate(units):
        key = repetition_loop_text_key(unit.get("text", ""))
        try:
            start = float(unit.get("start", 0.0) or 0.0)
            end = float(unit.get("end", start) or start)
        except (TypeError, ValueError):
            start = end = 0.0
        continues_run = (
            bool(key)
            and key == run_key
            and previous_end is not None
            and start - previous_end < 1.0
        )
        if continues_run and index - run_start >= 2:
            # Third (or later) consecutive repeat: this is a loop. Keep only
            # the first occurrence, so the second is dropped retroactively.
            keep[index] = False
            keep[run_start + 1] = False
        elif not continues_run:
            run_start = index
            run_key = key
        previous_end = end
    return [unit for unit, kept in zip(units, keep) if kept]


def sanitize_timed_unit_gaps(units: list[dict]) -> list[dict]:
    """Repair obvious one-character timestamp drift before sentence rebuilding."""
    if len(units) < 2:
        return units

    sanitized = [dict(unit) for unit in units]
    for index, unit in enumerate(sanitized):
        text = strip_compact_terminal_punctuation(unit.get("text", ""))
        if not text or COMPACT_SCRIPT_RE.search(text) is None or compact_text_length(text) > 2:
            continue

        previous = sanitized[index - 1] if index > 0 else None
        next_unit = sanitized[index + 1] if index + 1 < len(sanitized) else None
        if not next_unit:
            continue

        next_text = normalize_space(next_unit.get("text", ""))
        gap_after = effective_timed_gap(unit, next_unit)
        if gap_after <= 1.8:
            continue
        if is_standalone_compact_utterance(text):
            continue

        should_attach_next = (
            is_compact_prefix_fragment_for_next(text, next_text)
            or (
                compact_text_length(text) == 1
                and starts_with_compact_continuation(next_text)
                and not starts_with_compact_sentence_starter(next_text)
            )
        )
        if not should_attach_next:
            continue

        unit["text"] = text
        next_start = float(next_unit["start"])
        previous_end = float(previous["end"]) if previous else 0.0
        duration = min(0.32, max(0.12, float(unit["end"]) - float(unit["start"])))
        new_end = max(previous_end + 0.05, next_start - 0.02)
        new_start = max(previous_end + 0.04, new_end - duration)
        if new_start < new_end:
            unit["start"] = new_start
            unit["end"] = new_end

    return sanitized


def update_recent_gaps(recent_gaps: list[float], gap: float) -> list[float]:
    if gap <= 0:
        return recent_gaps[-6:]
    return (recent_gaps + [gap])[-6:]


def timed_group_text(units: list[dict]) -> str:
    return join_segments_text(units)


def timed_group_duration(units: list[dict]) -> float:
    if not units:
        return 0.0
    return max(0.0, float(units[-1]["end"]) - float(units[0]["start"]))


def timed_group_gap(left: dict, right: dict) -> float:
    return max(0.0, float(right["start"]) - float(left["end"]))


def same_asr_segment(left: dict, right: dict) -> bool:
    left_id = left.get("segmentId")
    right_id = right.get("segmentId")
    if left_id is None or right_id is None or left_id != right_id:
        return False
    try:
        left_start = float(left.get("segmentStart", -1))
        right_start = float(right.get("segmentStart", -2))
        left_end = float(left.get("segmentEnd", -1))
        right_end = float(right.get("segmentEnd", -2))
    except (TypeError, ValueError):
        return False
    return abs(left_start - right_start) <= 0.02 and abs(left_end - right_end) <= 0.02


def is_suspicious_same_segment_gap(left: dict, right: dict, gap: float) -> bool:
    if gap <= 0.9 or not same_asr_segment(left, right):
        return False
    left_text = normalize_space(left.get("text", ""))
    right_text = normalize_space(right.get("text", ""))
    if not left_text or not right_text:
        return False
    combined = join_text(left_text, right_text)
    if not COMPACT_SCRIPT_RE.search(combined) and not KOREAN_SCRIPT_RE.search(combined):
        return gap >= 3.5
    if has_terminal_punctuation(left_text) and gap >= 0.9:
        return False
    if has_likely_compact_sentence_end(left_text) and starts_with_compact_sentence_starter(right_text):
        return False
    return True


def effective_timed_gap(left: dict, right: dict) -> float:
    gap = timed_group_gap(left, right)
    if is_suspicious_same_segment_gap(left, right, gap):
        return min(gap, 0.18)
    return gap


def timed_group_max_units(text: str) -> float:
    if COMPACT_SCRIPT_RE.search(text):
        return MAX_COMPACT_READABLE_UNITS
    if KOREAN_SCRIPT_RE.search(text):
        return MAX_KOREAN_READABLE_UNITS
    return 76


def timed_group_max_duration(text: str) -> float:
    if COMPACT_SCRIPT_RE.search(text):
        return 5.8
    if KOREAN_SCRIPT_RE.search(text):
        return 6.8
    return 7.8


def min_caption_units(text: str) -> float:
    if COMPACT_SCRIPT_RE.search(text):
        return 9
    if KOREAN_SCRIPT_RE.search(text):
        return 7
    return 12


def should_start_new_timed_caption(current: list[dict], unit: dict, gap: float, recent_gaps: list[float]) -> bool:
    text = timed_group_text(current)
    next_text = normalize_space(unit.get("text", ""))
    if not text or not next_text:
        return True

    local_gap = adaptive_sentence_gap(recent_gaps, text + next_text)
    if is_suspicious_same_segment_gap(current[-1], unit, gap):
        combined_text = join_text(text, next_text)
        if (
            text_units(combined_text) <= timed_group_max_units(combined_text) * 1.35
            and timed_group_duration(current + [unit]) <= timed_group_max_duration(combined_text) * 1.35
        ):
            return False
    if should_split_before_leading_compact_remainder(text, next_text):
        return True
    if gap >= 2.2:
        return not should_bridge_explicit_fragment(text, next_text, gap)
    if gap >= local_gap and not should_bridge_explicit_fragment(text, next_text, gap):
        return True
    if has_terminal_punctuation(text) and gap >= 0.28 and not should_bridge_explicit_fragment(text, next_text, gap):
        return True
    if should_force_split_timed_group(current) and find_best_timed_split_index(current, force=True) > 0:
        return False
    return False


def should_split_before_leading_compact_remainder(text: str, next_text: str) -> bool:
    """Split before a caption that starts with only the previous sentence tail.

    Example: "何度目だ" + "よ弁償..." should become
    "何度目だよ" / "弁償..." instead of one merged caption.
    The boundary repair pass will move the short prefix back to the left caption.
    """
    move = get_leading_compact_fragment_move(text, next_text)
    if not move or not normalize_space(move.get("right_text", "")):
        return False

    left_with_prefix = join_text(text, move["prefix"])
    right_after_prefix = normalize_space(move["right_text"])
    if text_units(left_with_prefix) < min_caption_units(left_with_prefix) * 0.75:
        return False
    if is_compact_prefix_fragment_for_next(strip_compact_terminal_punctuation(left_with_prefix), right_after_prefix):
        return False
    return (
        has_likely_compact_sentence_end(left_with_prefix)
        or starts_with_compact_sentence_starter(right_after_prefix)
        or text_units(left_with_prefix) >= timed_group_max_units(left_with_prefix) * 0.42
    )


def adaptive_sentence_gap(recent_gaps: list[float], text: str) -> float:
    base = 0.78 if COMPACT_SCRIPT_RE.search(text) else 0.92
    if KOREAN_SCRIPT_RE.search(text):
        base = 0.86
    positive = [gap for gap in recent_gaps if gap > 0.12]
    if not positive:
        return base
    average = sum(positive) / len(positive)
    return min(1.35, max(base, average * 2.35))


def should_bridge_explicit_fragment(text: str, next_text: str, gap: float) -> bool:
    clean = normalize_space(text)
    next_clean = normalize_space(next_text)
    if not clean or not next_clean:
        return False
    combined = join_text(clean, next_clean)
    protected_boundary = is_compact_prefix_fragment_for_next(strip_compact_terminal_punctuation(clean), next_clean)
    protected_short_boundary = protected_boundary and compact_text_length(strip_compact_terminal_punctuation(clean)) <= 3
    if gap > 0.95 and not protected_boundary:
        return False
    if COMPACT_SCRIPT_RE.search(combined):
        if is_very_short_compact_fragment(strip_compact_terminal_punctuation(clean)) and should_attach_compact_fragment_to_next(clean, next_clean):
            return gap <= detached_compact_merge_gap(clean, next_clean)
        if protected_boundary:
            return gap <= (PROTECTED_COMPACT_BRIDGE_GAP if protected_short_boundary else 2.4)
        if starts_with_compact_continuation(next_clean) and not starts_with_compact_sentence_starter(next_clean):
            return gap <= 0.75
    if KOREAN_SCRIPT_RE.search(combined):
        return gap <= 1.1 and (ends_with_korean_dangling_particle(clean) or starts_with_korean_continuation(next_clean))
    if ends_with_dangling_latin_word(clean):
        return gap <= 0.9
    return False


def is_unsafe_timed_split_boundary(text: str, next_text: str, gap: float) -> bool:
    clean = normalize_space(text)
    next_clean = normalize_space(next_text)
    if not clean or not next_clean:
        return False
    combined = f"{clean}{next_clean}"
    if should_bridge_explicit_fragment(clean, next_clean, gap):
        return True
    if COMPACT_SCRIPT_RE.search(combined):
        left = strip_compact_terminal_punctuation(clean)
        return (
            is_compact_prefix_fragment_for_next(left, next_clean)
            or is_compact_nominal_modifier_boundary(left, next_clean)
            or ends_with_compact_bridge_prefix(left)
            or starts_with_compact_continuation(next_clean)
            or (
                ends_with_compact_subtitle_particle(left)
                and not has_likely_compact_sentence_end(left)
            )
        )
    if KOREAN_SCRIPT_RE.search(combined):
        return (
            ends_with_korean_dangling_particle(clean)
            or starts_with_korean_continuation(next_clean)
        )
    return ends_with_dangling_latin_word(clean)


def should_close_timed_caption(units: list[dict]) -> bool:
    text = timed_group_text(units)
    if not text:
        return True
    duration = timed_group_duration(units)
    max_units = timed_group_max_units(text)
    if has_terminal_punctuation(text) and text_units(text) >= min_caption_units(text):
        return True
    if duration >= timed_group_max_duration(text) and find_best_timed_split_index(units, force=True) > 0:
        return False
    return text_units(text) >= max_units * 1.2


def should_force_split_timed_group(units: list[dict]) -> bool:
    if len(units) < 2:
        return False
    text = timed_group_text(units)
    duration = timed_group_duration(units)
    max_units = timed_group_max_units(text)
    max_duration = timed_group_max_duration(text)
    if (COMPACT_SCRIPT_RE.search(text) or KOREAN_SCRIPT_RE.search(text)) and text_units(text) <= max_units * 1.08:
        return False
    return duration >= max_duration or text_units(text) >= max_units * 1.18


def split_timed_group_into_captions(units: list[dict]) -> list[dict]:
    queue = [units]
    output: list[dict] = []
    while queue:
        group = queue.pop(0)
        if not group:
            continue
        split_index = find_best_timed_split_index(group, force=should_force_split_timed_group(group))
        if split_index > 0 and split_index < len(group):
            queue.insert(0, group[split_index:])
            queue.insert(0, group[:split_index])
            continue
        output.append(make_caption_from_units(group))
    return output


def find_best_timed_split_index(units: list[dict], force: bool = False) -> int:
    if len(units) < 2:
        return 0
    text = timed_group_text(units)
    total_duration = timed_group_duration(units)
    total_units = max(1.0, text_units(text))
    target_ratio = 0.5
    max_units = timed_group_max_units(text)
    candidates: list[tuple[float, int]] = []

    prefix_text = ""
    for index in range(1, len(units)):
        left_units = units[:index]
        right_units = units[index:]
        left_text = timed_group_text(left_units)
        right_text = timed_group_text(right_units)
        if not left_text or not right_text:
            continue
        left_score_units = text_units(left_text)
        right_score_units = text_units(right_text)
        if left_score_units < min_caption_units(text) * 0.75 or right_score_units < min_caption_units(text) * 0.65:
            continue
        leading_remainder_boundary = should_split_before_leading_compact_remainder(left_text, right_text)
        gap = effective_timed_gap(units[index - 1], units[index])
        if not leading_remainder_boundary and is_unsafe_timed_split_boundary(left_text, right_text, gap):
            continue
        ratio = left_score_units / total_units
        natural_signal = (
            has_terminal_punctuation(left_text)
            or gap >= 0.55
            or leading_remainder_boundary
            or (
                has_likely_compact_sentence_end(left_text)
                and (starts_with_compact_sentence_starter(right_text) or starts_with_korean_sentence_starter(right_text))
            )
        )
        if not force and not natural_signal:
            continue
        score = abs(ratio - target_ratio) * 12
        if has_terminal_punctuation(left_text):
            score -= 8
        if gap >= 0.55:
            score -= min(7, gap * 4)
        if leading_remainder_boundary:
            score -= 9
        if has_likely_compact_sentence_end(left_text) and starts_with_compact_sentence_starter(right_text):
            score -= 6
        if starts_with_compact_sentence_starter(right_text) or starts_with_korean_sentence_starter(right_text):
            score -= 3
        if ends_with_dangling_latin_word(left_text):
            score += 8
        if ends_with_compact_subtitle_particle(left_text) and not has_likely_compact_sentence_end(left_text):
            score += 5
        if left_score_units > max_units * 1.15 or right_score_units > max_units * 1.35:
            score += 2
        candidates.append((score, index))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]
    if not force:
        return 0

    return find_fallback_timed_split_index(units, text, total_units)


def find_fallback_timed_split_index(units: list[dict], text: str, total_units: float) -> int:
    best: tuple[float, int] | None = None
    min_side_units = max(4.0, min_caption_units(text) * 0.65)
    for index in range(1, len(units)):
        left_text = timed_group_text(units[:index])
        right_text = timed_group_text(units[index:])
        if not left_text or not right_text:
            continue
        left_units = text_units(left_text)
        right_units = text_units(right_text)
        if left_units < min_side_units or right_units < min_side_units:
            continue
        leading_remainder_boundary = should_split_before_leading_compact_remainder(left_text, right_text)
        gap = effective_timed_gap(units[index - 1], units[index])
        if not leading_remainder_boundary and is_unsafe_timed_split_boundary(left_text, right_text, gap):
            continue
        ratio = left_units / max(total_units, 1.0)
        if ratio < 0.28 or ratio > 0.78:
            continue
        score = abs(ratio - 0.55) * 14 - min(9.0, gap * 5.0)
        if has_terminal_punctuation(left_text):
            score -= 8
        if leading_remainder_boundary:
            score -= 9
        if has_likely_compact_sentence_end(left_text) and starts_with_compact_sentence_starter(right_text):
            score -= 6
        if starts_with_compact_continuation(right_text):
            score += 8
        if ends_with_compact_subtitle_particle(left_text) and not has_likely_compact_sentence_end(left_text):
            score += 6
        if ends_with_dangling_latin_word(left_text):
            score += 8
        candidate = (score, index)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best:
        return best[1]

    if COMPACT_SCRIPT_RE.search(text) or KOREAN_SCRIPT_RE.search(text):
        return 0

    running_units = 0.0
    target_units = total_units / 2
    for index in range(1, len(units)):
        running_units += text_units(units[index - 1]["text"])
        if running_units >= target_units:
            return index
    return len(units) // 2 if len(units) > 2 else 0


def make_caption_from_units(units: list[dict]) -> dict:
    text = timed_group_text(units)
    return {
        "start": max(0.0, float(units[0]["start"])),
        "end": max(float(units[-1]["end"]), float(units[0]["start"]) + 0.001),
        "text": text,
        "wordStart": int(units[0].get("index", 0)),
        "wordEnd": int(units[-1].get("index", units[0].get("index", 0))) + 1,
        "words": [dict(unit) for unit in units],
    }


def merge_timed_orphan_fragments(captions: list[dict]) -> list[dict]:
    merged: list[dict] = []
    index = 0
    while index < len(captions):
        current = dict(captions[index])
        next_caption = dict(captions[index + 1]) if index + 1 < len(captions) else None
        if next_caption and should_merge_caption_with_next(current, next_caption):
            merged.append(merge_captions(current, next_caption))
            index += 2
            continue
        if merged and should_merge_caption_with_previous(merged[-1], current):
            merged[-1] = merge_captions(merged[-1], current)
            index += 1
            continue
        merged.append(current)
        index += 1
    return merged


def should_merge_caption_with_next(current: dict, next_caption: dict) -> bool:
    text = normalize_space(current.get("text", ""))
    next_text = normalize_space(next_caption.get("text", ""))
    if not text or not next_text:
        return False
    if get_leading_compact_fragment_move(text, next_text) or get_trailing_compact_fragment_move(text, next_text):
        return False
    gap = max(0.0, float(next_caption["start"]) - float(current["end"]))
    compact_clean = strip_compact_terminal_punctuation(text)
    if is_compact_prefix_fragment_for_next(compact_clean, next_text) and gap > 1.8:
        return False
    if is_standalone_compact_utterance(compact_clean) and gap > 0.45:
        return False
    if gap > 0.9 and not is_compact_prefix_fragment_for_next(compact_clean, next_text):
        return False
    combined = join_text(text, next_text)
    close_dangling_phrase = should_merge_close_compact_dangling_phrase(text, next_text, gap)
    max_ratio = 1.35 if close_dangling_phrase else 1.2
    if text_units(combined) > timed_group_max_units(combined) * max_ratio:
        return False
    return close_dangling_phrase or should_bridge_explicit_fragment(text, next_text, gap) or (gap <= 0.65 and is_very_short_caption(text))


def should_merge_close_compact_dangling_phrase(text: str, next_text: str, gap: float) -> bool:
    """Merge nearby CJK captions when the left side is syntactically unfinished.

    This is deliberately grammar-driven rather than content-word driven: it
    catches boundaries such as "...の"+"報告", "...と"+"言える", "...につい"+"て",
    or "...な"+"私" without hard-coding project-specific nouns. Long pauses are
    still respected so separate speakers are not silently joined.
    """
    if gap > 0.72 or COMPACT_SCRIPT_RE.search(f"{text}{next_text}") is None:
        return False
    left = strip_compact_terminal_punctuation(normalize_space(text))
    right = normalize_space(next_text)
    if not left or not right:
        return False
    if is_standalone_compact_utterance(left) or has_likely_compact_sentence_end(left):
        return False
    if starts_with_compact_sentence_starter(right) and not is_compact_prefix_fragment_for_next(left, right):
        return False
    if is_compact_prefix_fragment_for_next(left, right):
        return True
    return ends_with_compact_dangling_phrase(left) and not starts_with_compact_sentence_starter(right)


def ends_with_compact_dangling_phrase(text: str) -> bool:
    clean = strip_compact_terminal_punctuation(normalize_space(text))
    if not clean or COMPACT_SCRIPT_RE.search(clean) is None:
        return False
    return re.search(
        r"(?:\u306b\u3064\u3044|\u306b\u95a2\u3057|\u306b\u5bfe\u3057|\u3068\u3057\u3066|\u3068\u3044\u3046|\u3063\u3066\u3044\u3046|"
        r"\u3053\u3046\u3044\u3046|\u305d\u3046\u3044\u3046|\u3042\u3042\u3044\u3046|\u3069\u3046\u3044\u3046|\u3053\u3093\u306a|\u305d\u3093\u306a|\u3042\u3093\u306a|"
        r"[\u3040-\u30ff\u3400-\u9fff]{2,}(?:\u306e|\u3068|\u306b|\u3092|\u306f|\u304c|\u3082|\u3067|\u3084|\u304b\u3089|\u307e\u3067|\u3088\u308a|\u306a|\u306a\u3089|\u308c\u3070|\u3066|\u3064\u3044))$",
        clean,
    ) is not None


def ends_with_compact_bridge_prefix(text: str) -> bool:
    clean = strip_compact_terminal_punctuation(normalize_space(text))
    if not clean or has_terminal_punctuation(clean):
        return False
    return ends_with_compact_dangling_phrase(clean)


def is_compact_nominal_modifier_boundary(left: str, right: str) -> bool:
    left_clean = re.sub(r"\s+", "", strip_compact_terminal_punctuation(left))
    right_clean = re.sub(r"\s+", "", normalize_space(right))
    if not left_clean or not right_clean or COMPACT_SCRIPT_RE.search(left_clean + right_clean) is None:
        return False
    return (
        re.search(
            r"(?:\u306A\u3044|\u3042\u308B|\u3044\u308B|\u3057\u305F|\u3057\u3066\u3044\u308B|\u3067\u304D\u308B|\u3055\u308C\u308B|\u3089\u308C\u308B|\u308C\u308B|\u306A|\u306E|\u7684\u306A|\u3089\u3057\u3044|\u3063\u307D\u3044)$",
            left_clean,
        )
        is not None
        and re.match(
            r"^(?:\u8005|\u4EBA|\u65B9|\u3053\u3068|\u4E8B|\u3082\u306E|\u7269|\u5834\u5408|\u305F\u3081|\u70BA|\u3088\u3046|\u69D8|\u6240|\u3068\u3053\u308D|\u6642|\u7406\u7531|\u53EF\u80FD\u6027)",
            right_clean,
        )
        is not None
    )


def should_merge_caption_with_previous(previous: dict, current: dict) -> bool:
    text = normalize_space(current.get("text", ""))
    if not text or not is_very_short_caption(text):
        return False
    gap = max(0.0, float(current["start"]) - float(previous["end"]))
    combined = join_text(previous.get("text", ""), text)
    return gap <= 0.9 and text_units(combined) <= timed_group_max_units(combined) * 1.2


def is_very_short_caption(text: str) -> bool:
    clean = normalize_space(text)
    if not clean or has_terminal_punctuation(clean):
        clean = strip_compact_terminal_punctuation(clean)
    if COMPACT_SCRIPT_RE.search(clean):
        return compact_text_length(clean) <= 2
    if KOREAN_SCRIPT_RE.search(clean):
        return len(clean.replace(" ", "")) <= 2
    return len(clean.split()) <= 1


def merge_captions(left: dict, right: dict) -> dict:
    words = list(left.get("words") or []) + list(right.get("words") or [])
    return {
        "start": float(left["start"]),
        "end": float(right["end"]),
        "text": join_text(left.get("text", ""), right.get("text", "")),
        "wordStart": left.get("wordStart"),
        "wordEnd": right.get("wordEnd"),
        "words": words,
    }


def clear_caption_word_alignment(caption: dict) -> None:
    caption.pop("words", None)
    caption["wordStart"] = None
    caption["wordEnd"] = None


def repair_cross_segment_orphan_fragments(captions: list[dict]) -> list[dict]:
    """Relocate tiny CJK fragments whose timestamps drifted far from their sentence."""
    if len(captions) < 2:
        return captions

    repaired: list[dict] = []
    index = 0
    while index < len(captions):
        current = dict(captions[index])
        next_caption = dict(captions[index + 1]) if index + 1 < len(captions) else None
        previous = repaired[-1] if repaired else None

        if next_caption and should_relocate_orphan_before_next(current, next_caption, previous):
            repaired.append(merge_orphan_before_next(current, next_caption, previous))
            index += 2
            continue

        if previous and should_relocate_orphan_after_previous(previous, current, next_caption):
            repaired[-1] = merge_orphan_after_previous(previous, current, next_caption)
            index += 1
            continue

        repaired.append(current)
        index += 1

    return [caption for caption in repaired if normalize_space(caption.get("text", ""))]


def should_relocate_orphan_before_next(current: dict, next_caption: dict, previous: dict | None) -> bool:
    text = normalize_space(current.get("text", ""))
    next_text = normalize_space(next_caption.get("text", ""))
    if not text or not next_text or COMPACT_SCRIPT_RE.search(text + next_text) is None:
        return False
    clean = strip_compact_terminal_punctuation(text)
    if not clean or has_terminal_punctuation(text) or is_standalone_compact_utterance(clean):
        return False
    gap_after = max(0.0, float(next_caption["start"]) - float(current["end"]))
    if gap_after <= 1.25:
        return False
    if previous and float(current["start"]) - float(previous.get("end", 0.0)) <= 0.55:
        return False
    if compact_text_length(clean) > 3:
        return False
    return should_attach_strong_orphan_fragment_to_next(clean, next_text)


def should_relocate_orphan_after_previous(previous: dict, current: dict, next_caption: dict | None) -> bool:
    previous_text = normalize_space(previous.get("text", ""))
    text = normalize_space(current.get("text", ""))
    if not previous_text or not text or COMPACT_SCRIPT_RE.search(previous_text + text) is None:
        return False
    if has_terminal_punctuation(previous_text) and not is_compact_prefix_fragment_for_next(strip_compact_terminal_punctuation(previous_text), text):
        return False
    if is_standalone_compact_utterance(strip_compact_terminal_punctuation(text)):
        return False
    gap_before = max(0.0, float(current["start"]) - float(previous["end"]))
    if gap_before <= 1.25 or gap_before > 55.0:
        return False
    if next_caption and float(next_caption["start"]) - float(current["end"]) <= 0.55:
        return False

    combined = join_text(previous_text, text)
    if text_units(combined) > timed_group_max_units(combined) * 1.35:
        return False
    clean_current = strip_compact_terminal_punctuation(text)
    return should_attach_strong_orphan_fragment_to_previous(
        strip_compact_terminal_punctuation(previous_text),
        clean_current,
    )


def merge_orphan_before_next(current: dict, next_caption: dict, previous: dict | None) -> dict:
    text = join_text(current.get("text", ""), next_caption.get("text", ""))
    next_start = float(next_caption["start"])
    previous_end = float(previous.get("end", 0.0)) if previous else 0.0
    lead_duration = estimate_fragment_duration(current.get("text", ""))
    start = max(previous_end + 0.04, next_start - min(0.9, max(0.18, lead_duration)))
    merged = {
        "start": min(start, next_start),
        "end": float(next_caption["end"]),
        "text": text,
        "wordStart": None,
        "wordEnd": None,
    }
    return merged


def merge_orphan_after_previous(previous: dict, current: dict, next_caption: dict | None) -> dict:
    text = join_text(previous.get("text", ""), current.get("text", ""))
    previous_end = float(previous["end"])
    gap_before = max(0.0, float(current["start"]) - previous_end)
    extra_duration = estimate_fragment_duration(current.get("text", ""))
    end = float(current["end"]) if gap_before <= 1.25 else previous_end + max(0.25, min(2.2, extra_duration + 0.12))
    if next_caption:
        end = min(end, float(next_caption["start"]) - 0.04)
    end = max(previous_end + 0.25, end)
    merged = {
        "start": float(previous["start"]),
        "end": end,
        "text": text,
        "wordStart": None,
        "wordEnd": None,
    }
    return merged


def repair_distant_internal_tail_fragments(captions: list[dict]) -> list[dict]:
    """Split a drifted compact-script tail from the end of the current caption.

    Whisper sometimes gives a stable timestamp to the first character of a later
    phrase, while the rest of that phrase is timestamped many seconds later. A
    whole-caption orphan pass cannot see cases like "はい!殺" + "してやる...".
    This pass only acts when the current caption already has a clear internal
    boundary and the tail can be completed by the next caption's leading text.
    """
    if len(captions) < 2:
        return captions

    repaired: list[dict] = []
    index = 0
    while index < len(captions):
        current = dict(captions[index])
        next_caption = dict(captions[index + 1]) if index + 1 < len(captions) else None
        if not next_caption:
            repaired.append(current)
            index += 1
            continue

        split = split_internal_trailing_compact_tail(current.get("text", ""))
        if not split:
            repaired.append(current)
            index += 1
            continue

        main_text, tail = split
        completion = get_internal_tail_completion(tail, next_caption.get("text", ""))
        if not completion:
            repaired.append(current)
            index += 1
            continue

        prefix, next_remainder, merge_with_next = completion
        current_start = float(current.get("start", 0.0))
        current_end = float(current.get("end", current_start))
        next_start = float(next_caption.get("start", current_end))
        next_end = float(next_caption.get("end", next_start))

        tail_duration = min(0.9, max(0.22, estimate_fragment_duration(tail)))
        gap_to_next = max(0.0, next_start - current_end)
        retime_tail = should_retime_distant_internal_tail_completion(tail, prefix, gap_to_next)
        if retime_tail:
            main_text = re.sub(r"[\u3001\uff0c,]\s*$", "", main_text).strip()
            tail_start = max(current_start, next_start - tail_duration)
        else:
            tail_start = max(current_start, current_end - tail_duration)
        if main_text:
            main_end = current_end if retime_tail else max(current_start + 0.12, tail_start - 0.04)
            main_caption = {**current, "text": main_text, "end": main_end}
            clear_caption_word_alignment(main_caption)
            if float(main_caption["end"]) > float(main_caption["start"]) and normalize_space(main_caption["text"]):
                repaired.append(main_caption)

        completed_text = join_text(tail, prefix)
        if merge_with_next:
            moved_next = {**next_caption, "text": join_text(completed_text, next_remainder), "start": tail_start}
            clear_caption_word_alignment(moved_next)
            repaired.append(moved_next)
            index += 2
            continue

        completed_duration = max(MIN_SUBTITLE_DURATION * 0.45, estimate_fragment_duration(completed_text))
        completed_end = tail_start + min(2.4, max(0.55, completed_duration))
        if next_start > tail_start:
            completed_end = min(completed_end, next_start - 0.04)
        completed_end = max(tail_start + 0.25, completed_end)
        completed_caption = {
            "start": tail_start,
            "end": completed_end,
            "text": completed_text,
            "wordStart": None,
            "wordEnd": None,
        }
        repaired.append(completed_caption)

        if normalize_space(next_remainder):
            remainder_caption = {**next_caption, "text": next_remainder}
            clear_caption_word_alignment(remainder_caption)
            repaired.append(remainder_caption)
        index += 2

    return [caption for caption in repaired if normalize_space(caption.get("text", ""))]


def split_internal_trailing_compact_tail(text: str) -> tuple[str, str] | None:
    clean = normalize_space(text)
    if not clean or COMPACT_SCRIPT_RE.search(clean) is None:
        return None
    match = re.match(r"^(.+[.!?\u3002\uff01\uff1f\u3001\uff0c,])([\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]{1,5})$", clean)
    if not match:
        return None
    main_text = normalize_space(match.group(1))
    tail = normalize_space(match.group(2))
    if not main_text or not tail or is_standalone_compact_utterance(tail):
        return None
    if compact_text_length(tail) > 4 and not re.search(r"(?:\u306f|\u306b|\u3092|\u3068)$", tail):
        return None
    return main_text, tail


def get_internal_tail_completion(tail: str, next_text: str) -> tuple[str, str, bool] | None:
    clean_tail = strip_compact_terminal_punctuation(tail)
    right = normalize_space(next_text)
    if not clean_tail or not right or COMPACT_SCRIPT_RE.search(clean_tail + right) is None:
        return None

    for prefix in COMPACT_PREFIXES_THAT_BELONG_TO_PREVIOUS:
        if not right.startswith(prefix):
            continue
        if not should_attach_compact_prefix_to_previous(clean_tail, prefix):
            continue
        attached_prefix, remainder = consume_following_compact_sentence_punctuation(prefix, right[len(prefix):])
        return attached_prefix, normalize_space(remainder), False

    if re.match(r"^[\u3001\uff0c,]", right) and compact_text_length(clean_tail) <= 4:
        return "", normalize_space(right), True
    return None


def should_retime_distant_internal_tail_completion(tail: str, prefix: str, gap: float) -> bool:
    if gap <= 2.2:
        return False
    clean_tail = strip_compact_terminal_punctuation(tail)
    clean_prefix = strip_compact_terminal_punctuation(prefix)
    return clean_prefix in ("\u4E08\u592B", "\u4E08\u592B\u304B") and should_attach_compact_prefix_to_previous(clean_tail, clean_prefix)


def estimate_fragment_duration(text: str) -> float:
    clean = normalize_space(text)
    if not clean:
        return 0.3
    if COMPACT_SCRIPT_RE.search(clean):
        return estimate_compact_speech_duration(clean)
    if KOREAN_SCRIPT_RE.search(clean):
        return estimate_korean_speech_duration(clean)
    return min(2.4, max(0.4, len(clean.split()) * 0.34 + 0.2))


def repair_compact_caption_boundaries(captions: list[dict]) -> list[dict]:
    """Move tiny CJK fragments across neighboring captions when they split a word or suffix."""
    if len(captions) < 2:
        return captions

    repaired = [dict(caption) for caption in captions]
    for _ in range(3):
        changed = False
        index = 0
        while index < len(repaired) - 1:
            current = repaired[index]
            next_caption = repaired[index + 1]
            left_text = normalize_space(current.get("text", ""))
            right_text = normalize_space(next_caption.get("text", ""))
            if not left_text or not right_text or COMPACT_SCRIPT_RE.search(left_text + right_text) is None:
                index += 1
                continue
            current_end = float(current.get("end", current.get("start", 0.0)))
            next_start = float(next_caption.get("start", current_end))
            boundary_gap = max(0.0, next_start - current_end)
            leading_move = get_leading_compact_fragment_move(left_text, right_text)
            if boundary_gap > 1.25 and not (
                leading_move and should_allow_distant_leading_compact_prefix_move(left_text, leading_move["prefix"], boundary_gap)
            ):
                index += 1
                continue

            trailing_move = None if boundary_gap > 1.25 else get_trailing_compact_fragment_move(left_text, right_text)
            if trailing_move:
                tail = trailing_move["tail"]
                current["text"] = trailing_move["left_text"]
                next_caption["text"] = join_text(tail, right_text)
                clear_caption_word_alignment(current)
                clear_caption_word_alignment(next_caption)

                tail_units = max(1, compact_text_length(strip_compact_terminal_punctuation(tail)))
                tail_duration = min(0.72, max(0.18, tail_units * 0.22))
                if boundary_gap <= 2.2:
                    next_caption["start"] = max(float(current.get("start", 0.0)), current_end - tail_duration)
                else:
                    next_caption["start"] = max(current_end + 0.04, next_start - tail_duration)
                changed = True
                index += 1
                continue

            if leading_move:
                prefix = leading_move["prefix"]
                current_text = strip_incomplete_compact_ellipsis(left_text) if should_drop_incomplete_ellipsis_before_prefix(prefix) else left_text
                current["text"] = join_text(current_text, prefix)
                next_caption["text"] = leading_move["right_text"]
                clear_caption_word_alignment(current)
                clear_caption_word_alignment(next_caption)

                prefix_units = max(1, compact_text_length(strip_compact_terminal_punctuation(prefix)))
                prefix_duration = min(0.9, max(0.22, prefix_units * 0.22))
                next_end = float(next_caption.get("end", next_start))
                prefix_end = min(next_end - 0.04, next_start + prefix_duration)
                if prefix_end > next_start:
                    if boundary_gap <= 2.2:
                        current["end"] = max(float(current.get("end", next_start)), prefix_end)
                    elif should_retime_distant_leading_prefix_group(current_text, prefix, boundary_gap):
                        previous_end = float(repaired[index - 1].get("end", 0.0)) if index > 0 else 0.0
                        total_units = max(1, compact_text_length(strip_compact_terminal_punctuation(current_text)) + prefix_units)
                        total_duration = min(1.8, max(0.32, total_units * 0.22))
                        current["start"] = max(previous_end + 0.04, next_start - total_duration)
                        current["end"] = max(current["start"] + 0.25, prefix_end)
                    if normalize_space(next_caption.get("text", "")):
                        next_caption["start"] = min(next_end, prefix_end + 0.04)
                changed = True
                index += 1
                continue

            index += 1

        repaired = [caption for caption in repaired if normalize_space(caption.get("text", ""))]
        if not changed:
            break
    return repaired


def split_overlong_timed_captions(captions: list[dict]) -> list[dict]:
    output: list[dict] = []
    for caption in captions:
        words = caption.get("words") or []
        text = normalize_space(caption.get("text", ""))
        if len(words) >= 2 and (timed_group_duration(words) > timed_group_max_duration(text) or text_units(text) > timed_group_max_units(text) * 1.18):
            output.extend(split_timed_group_into_captions(words))
        elif len(words) < 2 and is_overlong_timed_caption(caption):
            if should_trim_overlong_single_caption(caption):
                output.append(caption)
            else:
                output.extend(split_single_timed_caption_by_text(caption))
        else:
            output.append(caption)
    return output


def is_overlong_timed_caption(caption: dict) -> bool:
    text = normalize_space(caption.get("text", ""))
    if not text:
        return False
    duration = max(0.0, float(caption.get("end", 0.0)) - float(caption.get("start", 0.0)))
    return duration > timed_group_max_duration(text) or text_units(text) > timed_group_max_units(text) * 1.18


def should_trim_overlong_single_caption(caption: dict) -> bool:
    text = normalize_space(caption.get("text", ""))
    if not text or COMPACT_SCRIPT_RE.search(text) is None:
        return False
    duration = max(0.0, float(caption.get("end", 0.0)) - float(caption.get("start", 0.0)))
    # Only trim genuinely short phrases with stale end timestamps. Longer long-duration
    # captions are more likely to contain multiple phrases and should be split instead.
    return duration > timed_group_max_duration(text) * 1.15 and text_units(text) <= timed_group_max_units(text) * 0.55


def split_single_timed_caption_by_text(caption: dict) -> list[dict]:
    text = normalize_space(caption.get("text", ""))
    start = float(caption.get("start", 0.0))
    end = float(caption.get("end", start))
    if not text or end <= start:
        return [caption]

    units = split_readable_units_for_duration(text, max(0.0, end - start))
    if len(units) <= 1:
        return [caption]

    emitted, _ = allocate_unit_times(units, text, start, end)
    return [
        {
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": normalize_space(segment.get("text", "")),
            "wordStart": caption.get("wordStart"),
            "wordEnd": caption.get("wordEnd"),
        }
        for segment in emitted
        if normalize_space(segment.get("text", ""))
    ] or [caption]


def renumber_timed_captions(captions: list[dict]) -> list[dict]:
    output: list[dict] = []
    previous_end = 0.0
    for caption in captions:
        text = normalize_space(caption.get("text", ""))
        if not text:
            continue
        start = max(0.0, float(caption["start"]))
        end = max(start + 0.001, float(caption["end"]))
        if output and start < previous_end:
            start = previous_end
        end = trim_implausible_caption_duration(start, end, text)
        if end <= start:
            end = start + 0.25
        previous_end = end
        output.append({
            "start": start,
            "end": end,
            "text": text,
            "wordStart": caption.get("wordStart"),
            "wordEnd": caption.get("wordEnd"),
        })
    return output


def trim_implausible_caption_duration(start: float, end: float, text: str) -> float:
    duration = max(0.0, end - start)
    if duration <= 0:
        return end
    if COMPACT_SCRIPT_RE.search(text):
        max_units = timed_group_max_units(text)
        estimated = estimate_compact_speech_duration(text)
        short_or_medium = text_units(text) <= max_units * 0.85
        stale_short_end = short_or_medium and duration > max(estimated * 1.85, estimated + 0.9)
        stale_absolute_end = text_units(text) <= max_units * 1.12 and duration > timed_group_max_duration(text) * 1.12
        if stale_short_end or stale_absolute_end:
            return min(end, start + estimated)
    if KOREAN_SCRIPT_RE.search(text):
        max_units = timed_group_max_units(text)
        estimated = estimate_korean_speech_duration(text)
        short_or_medium = text_units(text) <= max_units * 0.85
        stale_short_end = short_or_medium and duration > max(estimated * 1.85, estimated + 0.9)
        stale_absolute_end = text_units(text) <= max_units * 1.12 and duration > timed_group_max_duration(text) * 1.12
        if stale_short_end or stale_absolute_end:
            return min(end, start + estimated)
    return end


def estimate_compact_speech_duration(text: str) -> float:
    units = max(1.0, compact_text_length(strip_compact_terminal_punctuation(text)))
    return min(6.4, max(1.0, units * 0.18 + 0.55))


def estimate_korean_speech_duration(text: str) -> float:
    units = max(1, len(re.sub(r"\s+", "", text)))
    return min(7.2, max(1.1, units * 0.16 + 0.6))


def ends_with_dangling_latin_word(text: str) -> bool:
    return re.search(r"\b(?:i|we|you|he|she|they|it|a|an|the|to|of|for|from|with|without|about|into|onto|over|under|being|been|be|am|is|are|was|were|did|do|does|have|has|had|can|could|should|would|will|and|or|but|because|so|then|that|which|who|whose|when|while|if|as|my|your|our|their|his|her|its)\s*$", text, re.IGNORECASE) is not None


def ends_with_compact_subtitle_particle(text: str) -> bool:
    return re.search(r"(?:\u306f|\u304c|\u3092|\u306b|\u3078|\u3067|\u3068|\u3082|\u3084|\u306e|\u304b\u3089|\u307e\u3067|\u3088\u308a|\u3063\u3066|\u3068\u3044\u3046|\u7684|\u4e86|\u5f97|\u5730)$", normalize_space(text)) is not None


def starts_with_korean_continuation(text: str) -> bool:
    return re.search(r"^(?:\uc740|\ub294|\uc774|\uac00|\uc744|\ub97c|\uc5d0|\uc5d0\uc11c|\uc5d0\uac8c|\ud55c\ud14c|\uaed8|\ub85c|\uc73c\ub85c|\uc640|\uacfc|\ub3c4|\ub9cc|\ubd80\ud130|\uae4c\uc9c0|\ucc98\ub7fc|\ubcf4\ub2e4|\ub9c8\ub2e4|\ub791|\ud558\uace0|\uc758|\uc544|\uc57c|\uc5b4|\uc5ec|\uc694|\uc8e0|\uc9c0|\ub124|\ub124\uc694|\ub294\ub370|\ub2c8\uae4c|\uc9c0\ub9cc|\ub77c\uace0|\ub77c\ub294|\ub824\uace0|\uac8c|\uaca0|\uace0|\ud574|\ud574\uc57c|\ud558\uba74|\ud574\uc11c|\ud558\uba74\uc11c|\ud588\ub358|\ub418\ub294|\ub41c|\ub358|\ub2e4)", normalize_space(text)) is not None


def ends_with_korean_dangling_particle(text: str) -> bool:
    return re.search(r"(?:\uc740|\ub294|\uc774|\uac00|\uc744|\ub97c|\uc5d0|\uc5d0\uc11c|\uc5d0\uac8c|\ud55c\ud14c|\uaed8|\ub85c|\uc73c\ub85c|\uc640|\uacfc|\ub3c4|\ub9cc|\ubd80\ud130|\uae4c\uc9c0|\ucc98\ub7fc|\ubcf4\ub2e4|\ub9c8\ub2e4|\ub791|\ud558\uace0|\uc758)$", normalize_space(text)) is not None


def starts_with_korean_sentence_starter(text: str) -> bool:
    return re.search(r"^(?:\uadf8\ub7f0\ub370|\uadfc\ub370|\ud558\uc9c0\ub9cc|\uadf8\ub7ec\ub098|\uadf8\ub9ac\uace0|\uadf8\ub798\uc11c|\uadf8\ub7ec\uba74|\uadf8\ub7ec\ub2c8\uae4c|\uadf8\ub7fc|\uc774\uc81c|\uc0ac\uc2e4|\ub610|\ub610\ud55c|\ub2e4\uc74c \ub0a0|\uadf8\ub0a0|\uadf8\ub54c|\uc774\ud6c4|\ub098\uc911\uc5d0|\uacb0\uad6d|\uc544\ubb34\ud2bc|\uc5b4\uca0c\ub4e0|\ubc18\uba74|\ud55c\ud3b8|\uadf8\ub798\ub3c4|\uc65c\ub0d0\ud558\uba74)", normalize_space(text)) is not None


def rebuild_sentence_segments(raw_segments: list[dict]) -> list[dict]:
    return rebuild_sentence_segments_word_timed(raw_segments)


# Sentence mode for the built-in engine: Whisper's own segments (one decoded
# line each, never cut inside a word) are the subtitle units, split further at
# sentence-final punctuation and long pauses (XXL --sentence: --max_gap 3 s).
# This is the shape faster-whisper-XXL delivers on Windows, so the transcript
# follows the same sentence-mode pipeline (boundary repair, speaker split,
# correction, readability split) instead of the character-level LLM
# re-segmentation. Unlike XXL (--max_line_width 30) a long sentence is not cut
# here: windowed decoding yields whole sentences up to ~41 characters on the sample,
# and cutting them at 30 severed words (体力のない|者に); the server's
# readability split cuts them for display after correction, with punctuation
# and bad-cut guards. Only runaway segments beyond twice that width are split.
SENTENCE_MODE_COMPACT_WIDTH = 30
SENTENCE_MODE_LATIN_WIDTH = 90
SENTENCE_MODE_COMPACT_MAX_WIDTH = 2 * SENTENCE_MODE_COMPACT_WIDTH
SENTENCE_MODE_LATIN_MAX_WIDTH = 2 * SENTENCE_MODE_LATIN_WIDTH
SENTENCE_MODE_MAX_GAP = 3.0


def sentence_mode_width(text: str) -> int:
    """Seam-merge limit: shards join a neighbour only up to the XXL width."""
    if COMPACT_SCRIPT_RE.search(text) or KOREAN_SCRIPT_RE.search(text):
        return SENTENCE_MODE_COMPACT_WIDTH
    return SENTENCE_MODE_LATIN_WIDTH


def sentence_mode_max_width(text: str) -> int:
    """Safety cap: only runaway segments beyond this are split here."""
    if COMPACT_SCRIPT_RE.search(text) or KOREAN_SCRIPT_RE.search(text):
        return SENTENCE_MODE_COMPACT_MAX_WIDTH
    return SENTENCE_MODE_LATIN_MAX_WIDTH


def sentence_mode_text_width(text: str) -> int:
    clean = normalize_space(text)
    if COMPACT_SCRIPT_RE.search(clean) or KOREAN_SCRIPT_RE.search(clean):
        return len(clean.replace(" ", ""))
    return len(clean)


def rebuild_sentence_segments_whisper(raw_segments: list[dict]) -> list[dict]:
    # No sanitize_timed_unit_gaps here: it moves short words across a long gap
    # onto the next Whisper segment (and strips their punctuation), which is
    # exactly the structure sentence mode keeps.
    units = filter_repetition_loop_units(filter_hallucinated_timed_units(normalize_timed_units(raw_segments)))
    groups: list[list[dict]] = []
    for unit in units:
        current = groups[-1] if groups else None
        if (
            current
            and unit.get("segmentId") == current[-1].get("segmentId")
            and not has_terminal_punctuation(current[-1]["text"])
            and float(unit["start"]) - float(current[-1]["end"]) < SENTENCE_MODE_MAX_GAP
        ):
            current.append(unit)
        else:
            groups.append([unit])
    captions: list[dict] = []
    for group in groups:
        captions.extend(split_sentence_mode_group(group))
    return renumber_timed_captions(merge_sentence_mode_shards(captions))


# Seam cleanup, the same rule the server applies to XXL --sentence cues
# (mergeTinyXxlFragments): a tiny unpunctuated shard joins its neighbour when
# they are contiguous. Standalone interjections are complete utterances
# (usually another speaker) and stay on their own.
SENTENCE_MODE_SHARD_CHARS = 6
SENTENCE_MODE_SHARD_GAP = 0.25
SENTENCE_MODE_STANDALONE_REPLY_RE = re.compile(r"^(?:はい|いいえ|いえ|ええ|うん|あっ|えっ|え|どうぞ|おい|ね)+[。！？!?…、ー]*$")


def merge_sentence_mode_shards(captions: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for caption in captions:
        previous = merged[-1] if merged else None
        if previous is not None:
            previous_text = normalize_space(previous["text"])
            text = normalize_space(caption["text"])
            gap = float(caption["start"]) - float(previous["end"])
            previous_width = sentence_mode_text_width(previous_text)
            width = sentence_mode_text_width(text)
            reply = SENTENCE_MODE_STANDALONE_REPLY_RE.match(text) or SENTENCE_MODE_STANDALONE_REPLY_RE.match(previous_text)
            if (
                not has_terminal_punctuation(previous_text)
                and not reply
                and gap <= SENTENCE_MODE_SHARD_GAP
                and min(previous_width, width) <= SENTENCE_MODE_SHARD_CHARS
                and previous_width + width <= sentence_mode_width(previous_text + text)
            ):
                merged[-1] = make_caption_from_units(previous["words"] + caption["words"])
                continue
        merged.append(caption)
    return merged


def split_sentence_mode_group(units: list[dict]) -> list[dict]:
    text = timed_group_text(units)
    if len(units) < 2 or sentence_mode_text_width(text) <= sentence_mode_max_width(text):
        return [make_caption_from_units(units)]
    index = find_best_timed_split_index(units, force=True)
    if index <= 0 or index >= len(units):
        return [make_caption_from_units(units)]
    return split_sentence_mode_group(units[:index]) + split_sentence_mode_group(units[index:])




def join_segments_text(source_segments: list[dict]) -> str:
    text = ""
    for segment in source_segments:
        text = join_text(text, segment.get("text", ""))
    return normalize_space(text)




def allocate_unit_times(units: list[str], full_text: str, start: float, end: float) -> tuple[list[dict], float]:
    emitted = []
    total_units = max(text_units(full_text), 1)
    span = max(end - start, 0.01)
    cursor_time = start
    elapsed_units = 0.0

    for unit in units:
        elapsed_units += text_units(unit)
        unit_end = start + span * min(elapsed_units / total_units, 1)
        unit_end = max(unit_end, cursor_time + MIN_SUBTITLE_DURATION)
        unit_end = min(unit_end, end)
        emitted.append({"start": cursor_time, "end": unit_end, "text": unit})
        cursor_time = unit_end

    return emitted, cursor_time










def hard_split_words(text: str, max_units: float) -> list[str]:
    words = normalize_space(text).split(" ")
    if len(words) <= 1:
        return hard_split_char_units(text, max_units)

    units = []
    current = ""
    for word in words:
        candidate = join_text(current, word)
        if current and text_units(candidate) > max_units:
            units.append(current)
            current = word
        else:
            current = candidate

    if current:
        units.append(current)

    return units


def hard_split_char_units(text: str, max_units: float) -> list[str]:
    chunks = []
    current = ""
    for char in str(text or ""):
        candidate = current + char
        if current and text_units(candidate) > max_units:
            chunks.append(current.strip())
            current = char
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks or [text]




def repair_detached_compact_fragments(segments: list[dict]) -> list[dict]:
    repaired: list[dict] = []
    index = 0
    while index < len(segments):
        current = dict(segments[index])
        next_segment = dict(segments[index + 1]) if index + 1 < len(segments) else None
        if next_segment and should_attach_compact_fragment(current, next_segment):
            text = strip_compact_terminal_punctuation(current.get("text", ""))
            gap = float(next_segment["start"]) - float(current["end"])
            merged = {
                **next_segment,
                "text": join_text(text, next_segment.get("text", "")),
            }
            if is_compact_prefix_fragment_for_next(text, next_segment.get("text", "")) and gap > 1.8:
                lead_duration = min(0.7, max(0.26, compact_text_length(text) * 0.22))
                previous_end = repaired[-1]["end"] if repaired else 0.0
                merged["start"] = max(previous_end + 0.04, float(next_segment["start"]) - lead_duration)
            else:
                merged["start"] = current["start"]
            repaired.append(merged)
            index += 2
            continue
        repaired.append(current)
        index += 1

    return repaired


def should_attach_compact_fragment(current: dict, next_segment: dict) -> bool:
    text = normalize_space(current.get("text", ""))
    next_text = normalize_space(next_segment.get("text", ""))
    if not text or not next_text:
        return False
    duration = float(current["end"]) - float(current["start"])
    gap = float(next_segment["start"]) - float(current["end"])
    if duration > 1.8 or gap < 0:
        return False
    clean = strip_compact_terminal_punctuation(text)
    if not is_very_short_compact_fragment(clean):
        return False
    if is_standalone_compact_utterance(clean) and gap > 0.45:
        return False
    if has_terminal_punctuation(text) and not (
        compact_text_length(clean) <= 2 and gap <= 0.7 and should_attach_compact_fragment_to_next(clean, next_text)
    ):
        return False
    if gap > 1.25:
        return gap <= detached_compact_merge_gap(clean, next_text) and should_attach_strong_orphan_fragment_to_next(clean, next_text)
    return gap <= detached_compact_merge_gap(clean, next_text) and should_attach_compact_fragment_to_next(clean, next_text)


def should_attach_compact_fragment_to_next(text: str, next_text: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    next_clean = normalize_space(next_text)
    if not clean or not next_clean or COMPACT_SCRIPT_RE.search(clean + next_clean) is None:
        return False
    if is_compact_sentence_tail_fragment(clean) and not is_compact_prefix_fragment_for_next(clean, next_clean):
        return False
    return (
        starts_with_compact_continuation(next_clean)
        or is_compact_prefix_fragment_for_next(clean, next_clean)
        or (compact_text_length(clean) <= 1 and not starts_with_compact_sentence_starter(next_clean))
    )


def has_protected_compact_boundary(left: str, right: str) -> bool:
    left_clean = re.sub(r"\s+", "", strip_compact_terminal_punctuation(left))
    right_clean = re.sub(r"\s+", "", normalize_space(right))
    if not left_clean or not right_clean:
        return False
    for word in PROTECTED_COMPACT_BOUNDARY_WORDS:
        compact_word = re.sub(r"\s+", "", word)
        for split_index in range(1, len(compact_word)):
            if left_clean.endswith(compact_word[:split_index]) and right_clean.startswith(compact_word[split_index:]):
                return True
    return False


def should_attach_strong_orphan_fragment_to_next(text: str, next_text: str) -> bool:
    """Stricter gate for long-gap cross-segment relocation.

    Close captions can use broad readability repairs, but distant timestamp
    relocation should only move fragments that look like real orphan pieces.
    """
    clean = strip_compact_terminal_punctuation(text)
    next_clean = normalize_space(next_text)
    if not should_attach_compact_fragment_to_next(clean, next_clean):
        return False
    if has_protected_compact_boundary(clean, next_clean):
        return True

    left_run = trailing_compact_run(clean)
    right_run = leading_compact_run(next_clean)
    left_len = compact_text_length(left_run)
    right_len = compact_text_length(right_run)
    if left_len <= 1:
        return True
    if has_compact_kana(left_run) and has_compact_kana(right_run) and left_len <= 2 and right_len <= 4:
        return True
    if starts_with_compact_continuation(next_clean) and left_len <= 2:
        return True
    return False


def should_attach_strong_orphan_fragment_to_previous(previous_text: str, text: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    if not previous_text or not clean:
        return False
    if has_protected_compact_boundary(previous_text, clean):
        return True
    if starts_with_compact_continuation(clean) and compact_text_length(clean) <= 3:
        return True
    if is_compact_prefix_fragment_for_next(previous_text, clean):
        left_run = trailing_compact_run(previous_text)
        right_run = leading_compact_run(clean)
        if compact_text_length(right_run) <= 1:
            return True
        if has_compact_kana(left_run) and has_compact_kana(right_run) and compact_text_length(right_run) <= 2:
            return True
    return False


def detached_compact_merge_gap(text: str, next_text: str) -> float:
    clean = strip_compact_terminal_punctuation(text)
    if is_compact_prefix_fragment_for_next(clean, next_text):
        return PROTECTED_COMPACT_BRIDGE_GAP if compact_text_length(clean) <= 3 else 4.0
    if compact_text_length(clean) <= 1:
        return 2.4
    return 1.4


def is_very_short_compact_fragment(text: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    return bool(clean and COMPACT_SCRIPT_RE.search(clean) and compact_text_length(clean) <= 3 and not has_terminal_punctuation(text))






def compact_text_length(text: str) -> int:
    return len(re.sub(r"\s+", "", str(text or "")))








def join_text(left: str, right: str) -> str:
    left = normalize_space(left)
    right = normalize_space(right)
    if not left:
        return right
    if not right:
        return left
    if should_join_without_space(left[-1], right[0]):
        return f"{left}{right}"
    return f"{left} {right}"




def text_units(text: str) -> float:
    units = 0.0
    for char in str(text or ""):
        if "\u3040" <= char <= "\u30ff" or "\u3400" <= char <= "\u9fff" or "\uff00" <= char <= "\uffef":
            units += 1.8
        elif "\uac00" <= char <= "\ud7af" or "\u1100" <= char <= "\u11ff" or "\u3130" <= char <= "\u318f":
            units += 1.45
        elif char.isspace():
            units += 0.35
        else:
            units += 1.0
    return units


def max_readable_units(text: str) -> float:
    clean = str(text or "")
    if COMPACT_SCRIPT_RE.search(clean):
        return MAX_COMPACT_READABLE_UNITS
    if KOREAN_SCRIPT_RE.search(clean):
        return MAX_KOREAN_READABLE_UNITS
    return MAX_LATIN_READABLE_UNITS
















def should_join_without_space(left_char: str, right_char: str) -> bool:
    compact_or_punctuation = r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef\u3001\u3002\uFF0C\uFF01\uFF1F\uFF1B\uFF1A]"
    return re.search(compact_or_punctuation, left_char or "") is not None or re.search(compact_or_punctuation, right_char or "") is not None








def split_readable_units(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    max_units = max_readable_units(text)
    if COMPACT_SCRIPT_RE.search(text):
        return split_compact_readable_units(text, max_units)
    if text_units(text) <= max_units:
        return [text]

    parts = [
        part.strip()
        for part in re.split(
            r"(?<=[,;:\uFF0C\u3001\uFF1B\uFF1A])\s*|\s+(?=(?:because|but|and|and then|then|so|which|when|while|if|as|to|for|about|with|from|into|over)\b)",
            text,
            flags=re.IGNORECASE,
        )
        if part.strip()
    ]
    if len(parts) <= 1:
        return hard_split_words(text, max_units)

    units: list[str] = []
    current = ""
    for part in parts:
        candidate = join_text(current, part)
        if current and text_units(candidate) > max_units:
            units.extend(hard_split_words(current, max_units))
            current = part
        else:
            current = candidate
    if current:
        units.extend(hard_split_words(current, max_units))
    return units










def strip_compact_terminal_punctuation(text: str) -> str:
    return re.sub(r"(?:[.!?\u3002\uFF01\uFF1F]+|\u2026+|\.{2,})$", "", normalize_space(text)).strip()


def has_terminal_punctuation(text: str) -> bool:
    return re.search(r"(?:[.!?\u3002\uFF01\uFF1F]+|\u2026+|\.{2,})$", normalize_space(text)) is not None




def strip_incomplete_compact_ellipsis(text: str) -> str:
    return re.sub(r"(?:\.{2,}|\u2026)+$", "", normalize_space(text)).strip()


def should_drop_incomplete_ellipsis_before_prefix(prefix: str) -> bool:
    return prefix in ("\u3066\u3084\u308B", "\u3066\u3084\u308B\u305E", "\u3055\u3044", "\u308D", "\u308B\u305E", "\u308B\u3088", "\u308B\u306D")


def consume_following_compact_sentence_punctuation(prefix: str, remainder: str) -> tuple[str, str]:
    rest = normalize_space(remainder)
    match = re.match(r"^([.!?\u3002\uff01\uff1f\u2026]+)(.*)$", rest)
    if not match:
        return prefix, rest
    return prefix + match.group(1), normalize_space(match.group(2))


def get_leading_compact_fragment_move(left_text: str, right_text: str) -> dict | None:
    left = normalize_space(left_text)
    right = normalize_space(right_text)
    if not left or not right or COMPACT_SCRIPT_RE.search(left + right) is None:
        return None
    if has_terminal_punctuation(left) and not re.search(r"(?:\.{2,}|\u2026)$", left):
        return None

    left_clean = strip_compact_terminal_punctuation(left)
    for prefix in COMPACT_PREFIXES_THAT_BELONG_TO_PREVIOUS:
        if not right.startswith(prefix):
            continue
        if not should_attach_compact_prefix_to_previous(left, prefix):
            continue
        attached_prefix, remainder = consume_following_compact_sentence_punctuation(prefix, right[len(prefix):])
        if not remainder and compact_text_length(prefix) <= 1:
            continue
        return {"prefix": attached_prefix, "right_text": remainder}
    return None


COMPACT_PREFIXES_THAT_BELONG_TO_PREVIOUS = (
    "\u3081\u3066",
    "\u308B\u304B\u3089",
    "\u529B",
    "\u8005",
    "\u4EBA",
    "\u5FDC",
    "\u5E74",
    "\u65E5",
    "\u3057\u3066\u3084\u308B\u305E",
    "\u3057\u3066\u3084\u308B",
    "\u4E08\u592B\u304B",
    "\u4E08\u592B",
    "\u3087\u3046\u3051\u3069",
    "\u3046\u3051\u3069",
    "\u8A00\u3048\u308B",
    "\u3067\u3057\u3087\u3046\u304B",  # でしょうか
    "\u307E\u3057\u305F\u304B",        # ましたか
    "\u3067\u3059\u304B",              # ですか
    "\u307E\u3059\u304B",              # ますか
    "\u3066\u3084\u308B\u305E",        # てやるぞ
    "\u3066\u3084\u308B",              # てやる
    "\u304F\u3060\u3055\u3044",        # ください
    "\u3089\u3046\u305E",              # らうぞ
    "\u3063\u305F",                    # った
    "\u3063\u3066",                    # って
    "\u304D\u305F",                    # きた
    "\u305F",                          # た
    "\u524D\u305F\u3061\u306F",        # 前たちは
    "\u524D\u305F\u3061",              # 前たち
    "\u524D",                          # 前
    "\u3089",                          # ら
    "\u52D5\u8ECA",                    # 動車
    "\u3059\u304B",                    # すか
    "\u308B\u305E",                    # るぞ
    "\u308B\u3088",                    # るよ
    "\u308B\u306D",                    # るね
    "\u307E\u3057\u305F",              # ました
    "\u307E\u3059",                    # ます
    "\u3067\u3059",                    # です
    "\u3055\u3044",                    # さい
    "\u3059",                          # す
    "\u3057",                          # し
    "\u3044",                          # い
    "\u3066",                          # て
    "\u308B",                          # る
    "\u308D",                          # ろ
    "\u3088",                          # よ
    "\u305E",                          # ぞ
    "\u304B",                          # か
    "\u306D",                          # ね
)


def should_attach_compact_prefix_to_previous(left: str, prefix: str) -> bool:
    clean_left = strip_compact_terminal_punctuation(left)
    targeted_endings = {
        "\u3057\u3066\u3084\u308B": (r"(?:\u6BBA)$"),
        "\u3057\u3066\u3084\u308B\u305E": (r"(?:\u6BBA)$"),
        "\u3066\u3084\u308B": (r"(?:\u6BBA\u3057|\u3057)$"),
        "\u3066\u3084\u308B\u305E": (r"(?:\u6BBA\u3057|\u3057)$"),
        "\u4E08\u592B": (r"(?:\u5927)$"),
        "\u4E08\u592B\u304B": (r"(?:\u5927)$"),
        "\u3087\u3046\u3051\u3069": (r"(?:\u3067\u3057|\u3067\u3057\u3087)$"),
        "\u3046\u3051\u3069": (r"(?:\u3087)$"),
        "\u8A00\u3048\u308B": (r"(?:\u3068)$"),
        "\u3089\u3046\u305E": (r"(?:\u3066\u3082)$"),
        "\u3063\u305F": (r"(?:\u5909\u308F|\u306A|\u3042|\u3057|\u884C|\u5E30|\u623B|\u6765)$"),
        "\u3063\u3066": (r"(?:\u5E30|\u623B|\u884C|\u8A00|\u601D)$"),
        "\u304D\u305F": (r"(?:\u5E30\u3063\u3066|\u623B\u3063\u3066)$"),
        "\u3089": (r"(?:\u3057|\u304B\u3057|\u3082)$"),
        "\u524D": (r"(?:\u304A)$"),
        "\u524D\u305F\u3061\u306F": (r"(?:\u304A)$"),
        "\u524D\u305F\u3061": (r"(?:\u304A)$"),
        "\u308D": (r"(?:\u6D88\u3048|\u3084\u3081|\u3084)$"),
        "\u3055\u3044": (r"(?:\u304F\u3060)$"),
        "\u3059\u304B": (r"(?:\u3067)$"),
        "\u52D5\u8ECA": (r"(?:\u81EA)$"),
        "\u308B\u305E": (r"(?:\u3084)$"),
        "\u308B\u3088": (r"(?:\u3044|\u3084|\u308B)$"),
        "\u308B\u306D": (r"(?:\u3044|\u3084|\u308B)$"),
        "\u307E\u3059": (r"(?:[\u3057\u304D\u304E\u307F\u3073\u308A\u3044\u3048\u3061\u306B\u3072]|\u9001\u308A|\u3044\u305F\u3057)$"),
        "\u307E\u3057\u305F": (r"(?:[\u3057\u304D\u304E\u307F\u3073\u308A\u3044\u3048\u3061\u306B\u3072]|\u3044\u305F\u3057)$"),
        "\u305F": (r"(?:\u3057|\u3060\u3063|\u304B\u3063|\u306A\u3063)$"),
        "\u3067\u3059": (r"(?:\u65E5\u672C\u4EBA|\u305D\u3046|\u3053\u3068|\u306E)$"),
        "\u3059": (r"(?:\u3067|\u307E)$"),
        "\u3057": (r"(?:\u3060|\u6BBA|\u9001\u308A|\u51FA)$"),
        "\u3044": (r"(?:\u306A|\u9593\u9055\u3044\u306A|\u7121)$"),
        "\u3066": (r"(?:\u3057|\u51FA|\u66F8\u304D|\u8003\u3048|\u3064\u3044)$"),
        "\u308B": (r"(?:\u3084|\u3059|\u3044|\u3042)$"),
        "\u3067\u3059\u304B": (r".+"),
        "\u307E\u3059\u304B": (r".+"),
        "\u307E\u3057\u305F\u304B": (r".+"),
        "\u3067\u3057\u3087\u3046\u304B": (r".+"),
        "\u304F\u3060\u3055\u3044": (r"(?:\u3066)$"),
        "\u3081\u3066": (r"(?:\u8CAF)$"),
        "\u308B\u304B\u3089": (r"(?:\u3057\u3066)$"),
        "\u529B": (r"(?:\u4F53)$"),
        "\u8005": (r"(?:\u306E\u3042\u308B|\u306E\u306A\u3044)$"),
        "\u4EBA": (r"(?:\u88AB\u544A)$"),
        "\u5FDC": (r"(?:\u4E00)$"),
        "\u5E74": (r"(?:[0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343])$"),
        "\u65E5": (r"(?:[0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343])$"),
    }
    pattern = targeted_endings.get(prefix)
    if pattern and re.search(pattern, clean_left):
        return True

    if not clean_left or has_likely_compact_sentence_end(clean_left):
        return prefix in ("\u3088", "\u305E", "\u304B", "\u306D") and re.search(r"(?:\u3060|\u3067\u3059|\u307E\u3059|\u307E\u3057\u305F|\u3067\u3057\u3087\u3046|\u3057\u305F|\u308B|\u306A\u3044)$", clean_left)

    if prefix in ("\u3088", "\u305E", "\u304B", "\u306D"):
        return re.search(r"(?:\u3060|\u3067\u3059|\u307E\u3059|\u307E\u3057\u305F|\u3067\u3057\u3087\u3046|\u3057\u305F|\u3059\u308B|\u3044\u308B|\u3042\u308B|\u308B|\u306A\u3044)$", clean_left) is not None

    return False


def should_allow_distant_leading_compact_prefix_move(left_text: str, prefix: str, gap: float) -> bool:
    if gap <= 1.25:
        return True
    if gap > distant_leading_compact_prefix_max_gap(left_text, prefix):
        return False
    clean_prefix = strip_compact_terminal_punctuation(prefix)
    clean_left = strip_compact_terminal_punctuation(left_text)
    if has_protected_compact_boundary(clean_left, clean_prefix):
        return True
    allow = {
        "\u3055\u3044",                    # さい
        "\u3066",                          # て
        "\u3087\u3046\u3051\u3069",        # ょうけど
        "\u3046\u3051\u3069",              # うけど
        "\u4E08\u592B\u304B",              # 丈夫か
        "\u4E08\u592B",                    # 丈夫
        "\u3057\u3066\u3084\u308B",        # してやる
        "\u3057\u3066\u3084\u308B\u305E",  # してやるぞ
        "\u3066\u3084\u308B",              # てやる
        "\u3066\u3084\u308B\u305E",        # てやるぞ
        "\u8A00\u3048\u308B",              # 言える
    }
    return clean_prefix in allow and should_attach_compact_prefix_to_previous(clean_left, clean_prefix)


def distant_leading_compact_prefix_max_gap(left_text: str, prefix: str) -> float:
    clean_left = strip_compact_terminal_punctuation(left_text)
    clean_prefix = strip_compact_terminal_punctuation(prefix)
    strong_prefixes = {
        "\u4E08\u592B",
        "\u4E08\u592B\u304B",
        "\u3055\u3044",
        "\u3057\u3066\u3084\u308B",
        "\u3057\u3066\u3084\u308B\u305E",
        "\u3066\u3084\u308B",
        "\u3066\u3084\u308B\u305E",
        "\u8A00\u3048\u308B",
    }
    if clean_prefix in strong_prefixes and should_attach_compact_prefix_to_previous(clean_left, clean_prefix):
        return 120.0 if is_short_relocatable_compact_prefix_group(clean_left, clean_prefix) else 80.0
    return 55.0


def should_retime_distant_leading_prefix_group(left_text: str, prefix: str, gap: float) -> bool:
    if gap <= 2.2:
        return False
    clean_left = strip_compact_terminal_punctuation(left_text)
    clean_prefix = strip_compact_terminal_punctuation(prefix)
    return is_very_short_compact_fragment(clean_left) or is_short_relocatable_compact_prefix_group(clean_left, clean_prefix)


def is_short_relocatable_compact_prefix_group(left_text: str, prefix: str) -> bool:
    clean_left = strip_compact_terminal_punctuation(left_text)
    clean_prefix = strip_compact_terminal_punctuation(prefix)
    if not clean_left or not clean_prefix or has_likely_compact_sentence_end(clean_left):
        return False
    if compact_text_length(clean_left) > 8:
        return False
    return clean_prefix in ("\u4E08\u592B", "\u4E08\u592B\u304B", "\u3055\u3044", "\u3057\u3066\u3084\u308B", "\u3057\u3066\u3084\u308B\u305E") and should_attach_compact_prefix_to_previous(clean_left, clean_prefix)


def is_compact_sentence_tail_fragment(text: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    return re.search(
        r"(?:\u3060\u3088|\u3060\u305E|\u3067\u3059\u304B|\u307E\u3059\u304B|\u307E\u3057\u305F\u304B|\u3067\u3057\u3087\u3046\u304B|"
        r"\u3088|\u305E|\u304B|\u306D|\u306A|\u308D|\u3060|\u3067\u3059|\u307E\u3059|\u307E\u3057\u305F|\u3067\u3057\u3087\u3046|"
        r"\u3055\u3044|\u3066\u3084\u308B|\u308B\u305E)$",
        clean,
    ) is not None




def split_readable_units_for_duration(text: str, duration: float) -> list[str]:
    clean = normalize_space(text)
    if not clean:
        return []
    units = split_readable_units(clean)
    if len(units) > 1:
        return units

    max_units = max_readable_units(clean)
    if duration <= MAX_SUBTITLE_DURATION * 1.15 and text_units(clean) <= max_units * 1.15:
        return units

    target_parts = min(4, max(2, int(duration / MAX_SUBTITLE_DURATION + 0.95)))
    if COMPACT_SCRIPT_RE.search(clean):
        forced_units = max(18, min(max_units, int(text_units(clean) / target_parts) + 3))
        compact_units = split_compact_readable_units(clean, forced_units)
        if len(compact_units) > 1:
            return compact_units
    if KOREAN_SCRIPT_RE.search(clean):
        forced_units = max(28, min(max_units, int(text_units(clean) / target_parts) + 4))
        return hard_split_char_units(clean, forced_units)

    forced_units = max(32, min(max_units, int(text_units(clean) / target_parts) + 6))
    return hard_split_words(clean, forced_units)


def get_trailing_compact_fragment_move(left_text: str, right_text: str) -> dict | None:
    left = normalize_space(left_text)
    right = normalize_space(right_text)
    if not left or not right or COMPACT_SCRIPT_RE.search(left + right) is None:
        return None
    if get_leading_compact_fragment_move(left, right):
        return None
    punctuation_match = re.search(r"[.!?\u3002\uff01\uff1f]+$", left)
    terminal_punctuation = punctuation_match.group(0) if punctuation_match else ""
    stripped = strip_compact_terminal_punctuation(left)
    if not stripped:
        stripped = left
    for size in range(1, 4):
        if compact_text_length(stripped) <= size:
            break
        tail = stripped[-size:]
        remainder = normalize_space(stripped[:-size])
        protected_boundary = is_compact_prefix_fragment_for_next(tail, right)
        if not remainder or (compact_text_length(remainder) < 4 and not protected_boundary) or not tail:
            continue
        if is_protected_compact_tail_split(stripped, tail):
            continue
        if ends_with_attached_compact_prefix(stripped):
            continue
        if should_attach_compact_prefix_to_previous(remainder, tail):
            continue
        if compact_text_length(tail) > 2 and not protected_boundary:
            continue
        if not should_attach_compact_fragment_to_next(tail, right):
            continue
        if has_likely_compact_sentence_end(remainder) and starts_with_compact_sentence_starter(tail + right):
            continue
        return {"left_text": remainder, "tail": tail + terminal_punctuation}
    return None


def ends_with_attached_compact_prefix(text: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    for prefix in COMPACT_PREFIXES_THAT_BELONG_TO_PREVIOUS:
        if len(prefix) <= 1 or not clean.endswith(prefix):
            continue
        base = clean[: -len(prefix)]
        if base and should_attach_compact_prefix_to_previous(base, prefix):
            return True
    return False


def is_protected_compact_tail_split(text: str, tail: str) -> bool:
    clean = strip_compact_terminal_punctuation(text)
    protected_endings = (
        "\u304B\u3089", "\u306A\u3089", "\u3051\u3069", "\u3051\u308C\u3069", "\u306E\u3067", "\u307E\u3067",
        "\u3088\u308A", "\u306B\u306F", "\u3067\u306F", "\u3068\u306F", "\u3066\u3082", "\u3067\u3082",
        "\u3063\u3066", "\u3068\u3044\u3046", "\u3082\u306E", "\u3053\u3068",
    )
    return any(clean.endswith(ending) and ending.endswith(tail) for ending in protected_endings)


def starts_with_compact_sentence_starter(text: str) -> bool:
    clean = normalize_space(text)
    starters = (
        "\u6B21\u306E\u65E5", "\u7FCC\u65E5", "\u305D\u306E\u65E5", "\u305D\u3057\u3066", "\u3067\u3082", "\u3060\u304B\u3089",
        "\u3057\u304B\u3057", "\u305D\u308C\u3067", "\u305D\u308C\u304B\u3089", "\u3059\u308B\u3068", "\u3068\u3053\u308D\u304C",
        "\u3061\u306A\u307F\u306B", "\u3058\u3083\u3042", "\u3067\u306F", "\u307E\u3042", "\u3042\u306E", "\u3042\u306A\u305F",
        "\u541B", "\u304A\u524D", "\u79C1", "\u50D5", "\u4FFA", "\u5F7C", "\u5F7C\u5973", "\u3053\u308C", "\u305D\u308C",
        "\u3042\u308C", "\u3053\u3046\u3044\u3046", "\u3053\u3093\u306A", "\u305D\u3093\u306A", "\u3042\u3093\u306A",
        "\u3082\u3061\u308D\u3093", "\u305F\u3060", "\u3044\u3084", "\u3044\u3044\u52A0\u6E1B", "\u306F\u3044", "\u3044\u3044\u3048", "\u304A\u3063\u3068",
        "\u3059\u307E\u3093", "\u3054\u3081\u3093", "\u3044\u3089\u3063\u3057\u3083\u3044\u307E\u305B", "\u4F55", "\u4E00\u4F53", "\u4F8B\u3048\u3070",
        "\u304A\u3044", "\u304A\u3044\u304A\u3044", "\u307E\u3060", "\u3067\u3057\u305F\u3089",
        "\u7B2C\u4E8C\u5929", "\u90A3\u5929", "\u8FD9\u65F6", "\u8FD9\u65F6\u5019",
        "\u7136\u540E", "\u4F46\u662F", "\u53EF\u662F", "\u56E0\u4E3A", "\u56E0\u6B64", "\u56E0\u800C", "\u6240\u4EE5",
        "\u4E0D\u8FC7", "\u540E\u6765", "\u63A5\u7740", "\u4E8E\u662F", "\u5176\u5B9E", "\u53E6\u5916", "\u7ED3\u679C",
        "\u4F60", "\u6211", "\u4ED6", "\u5979", "\u5B83", "\u8FD9", "\u90A3", "\u5F53\u7136", "\u6CA1\u9519", "\u4E0D", "\u5BF9",
    )
    return any(clean.startswith(starter) for starter in starters)


def starts_with_compact_continuation(text: str) -> bool:
    clean = normalize_space(text)
    if not clean or starts_with_compact_sentence_starter(clean):
        return False
    if re.match(r"^[\u3041-\u3096\u30a1-\u30f6\u30fc]", clean):
        return not is_standalone_compact_utterance(clean)
    prefixes = (
        "\u306f", "\u304c", "\u3092", "\u306b", "\u3078", "\u3067", "\u3068", "\u3082", "\u3084", "\u306e",
        "\u304b\u3089", "\u307e\u3067", "\u3088\u308a", "\u3063\u3066", "\u3068\u3044\u3046", "\u306e\u3067",
        "\u3051\u3069", "\u3051\u308c\u3069", "\u3081\u3066", "\u308B\u304B\u3089", "\u3055\u3093", "\u3061\u3083\u3093", "\u304F\u3093", "\u69D8",
        "\u3058\u3083", "\u3067\u306F", "\u3067\u3059", "\u3067\u3057\u305F",
        "\u5DEE\u3057\u4E0A\u3052", "\u7533\u3057\u4E0A\u3052", "\u9802\u304D", "\u4E0B\u3055", "\u51FA\u6765",
    )
    return any(clean.startswith(prefix) for prefix in prefixes)


def trailing_compact_run(text: str) -> str:
    match = re.search(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]+$", str(text or ""))
    return match.group(0) if match else ""


def leading_compact_run(text: str) -> str:
    match = re.match(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]+", str(text or ""))
    return match.group(0) if match else ""


def has_compact_ideograph(text: str) -> bool:
    return re.search(r"[\u3400-\u9fff]", str(text or "")) is not None


def has_compact_kana(text: str) -> bool:
    return re.search(r"[\u3040-\u30ff]", str(text or "")) is not None


def is_likely_short_compact_word_split(left: str, right: str) -> bool:
    left_run = trailing_compact_run(left)
    right_run = leading_compact_run(right)
    if not left_run or not right_run:
        return False
    if has_likely_compact_sentence_end(left) and compact_text_length(right_run) > 2:
        return False
    left_len = compact_text_length(left_run)
    right_len = compact_text_length(right_run)
    if (left_len <= 2 or right_len <= 2) and left_len + right_len <= 8:
        return True
    if left_len <= 3 and has_compact_ideograph(left_run[-1:]) and has_compact_ideograph(right_run[:1]):
        return True
    if left_len <= 3 and has_compact_kana(left_run[-1:]) and has_compact_kana(right_run[:1]):
        return True
    return False


def is_compact_prefix_fragment_for_next(left: str, right: str) -> bool:
    left_clean = re.sub(r"\s+", "", strip_compact_terminal_punctuation(left))
    right_clean = re.sub(r"\s+", "", normalize_space(right))
    if not left_clean or not right_clean or COMPACT_SCRIPT_RE.search(left_clean + right_clean) is None:
        return False

    if has_protected_compact_boundary(left_clean, right_clean):
        return True
    return is_likely_short_compact_word_split(left_clean, right_clean)


def is_standalone_compact_utterance(text: str) -> bool:
    clean = re.sub(r"[\s.!?\u3002\uff01\uff1f\u2026]+", "", normalize_space(text))
    if not clean:
        return False
    if clean in STANDALONE_COMPACT_UTTERANCES:
        return True
    if re.fullmatch(r"(?:\u306f\u3044){1,5}", clean):  # はい repeated
        return True
    return False


def has_likely_compact_sentence_end(text: str) -> bool:
    clean = normalize_space(text)
    return re.search(
        r"(?:\u3057\u308D\u3088[\u3040-\u30ff\u3400-\u9fff]{1,4}|\u3060\u3088|\u3060\u305E|\u3060\u306D|\u3057\u308D\u3088|\u3057\u308D|\u3044\u305F|\u306A\u3063\u305F|\u3061\u3083\u3063\u305F|\u307E\u3059|\u307E\u305B\u3093|\u307E\u3057\u305F|\u3067\u3059|\u3067\u3057\u305F|\u3067\u3057\u305F\u3089|\u3067\u3057\u3087\u3046|\u3067\u3057\u3087|\u305D\u3046\u3067\u3059\u3088\u306D|\u3067\u3059\u3088\u306D|\u304F\u3060\u3055\u3044|\u3060|\u3060\u3063\u305F|\u306A\u3044|\u3082\u306E\u3067|\u308F\u3051\u3067|\u3053\u3068\u3067|\u3059\u308B|\u3057\u305F|\u3057\u3066\u308B|\u3057\u3066\u3044\u308B|\u3044\u308B|\u3042\u308B|\u308C\u308B|\u3089\u308C\u308B|\u304B|\u4E86|\u7684|\u5427|\u5417|\u5462|\u554A|\u5440|\u5594|\u54E6)$",
        clean,
    ) is not None


def find_compact_clause_ending_break_candidates(text: str, max_units: float) -> list[int]:
    clean = str(text or "")
    candidates: list[int] = []
    soft_markers = (
        "\u3063\u3066\u3044\u3046\u304B", "\u3068\u3044\u3046\u304B",
        "\u3060\u3068\u601D\u3044\u307E\u305B\u3093\u304B", "\u3068\u601D\u3044\u307E\u305B\u3093\u304B",
        "\u3067\u3057\u3087\u3046\u304B", "\u3067\u3059\u304B", "\u307E\u3059\u304B",
        "\u601D\u3044\u307E\u3059", "\u3067\u3057\u305F\u3089", "\u3067\u3057\u3087",
        "\u305D\u3046\u3067\u3059\u3088\u306D", "\u3067\u3059\u3088\u306D",
    )
    for marker in soft_markers:
        start = 0
        while True:
            marker_index = clean.find(marker, start)
            if marker_index < 0:
                break
            index = marker_index + len(marker)
            left = clean[:index].strip()
            right = clean[index:].strip()
            if text_units(left) >= 5 and text_units(right) >= 5 and text_units(left) <= max_units * 1.18:
                candidates.append(index)
            start = index
    for marker in ("\u3060\u304B\u3089", "\u3067\u3057\u305F\u3089"):
        if not clean.startswith(marker):
            continue
        index = len(marker)
        left = clean[:index].strip()
        right = clean[index:].strip()
        if text_units(left) >= 3 and text_units(right) >= 8:
            candidates.append(index)
    for index in range(2, max(2, len(clean) - 2)):
        left = clean[:index].strip()
        right = clean[index:].strip()
        if not left or not right:
            continue
        left_units = text_units(left)
        right_units = text_units(right)
        strong_boundary = has_likely_compact_sentence_end(left)
        max_left_units = max_units * (1.45 if strong_boundary else 1.18)
        if left_units < 8 or right_units < 8 or left_units > max_left_units:
            continue
        if left[-1] in "\u3001\uFF0C,\uFF1B;\uFF1A:":
            continue
        if strong_boundary and (
            starts_with_compact_sentence_starter(right)
            or (
                left_units >= max_units * 0.52
                and not starts_with_compact_continuation(right)
                and not is_compact_prefix_fragment_for_next(left, right)
            )
        ):
            candidates.append(index)
    return sorted(set(candidates))


def find_compact_sentence_break_index(text: str, max_units: float) -> int:
    clean = str(text or "")
    natural = find_compact_clause_ending_break_candidates(clean, max_units)
    if natural:
        return natural[0]

    candidates: list[int] = []
    for index in range(2, max(2, len(clean) - 2)):
        right = clean[index:].strip()
        if right and starts_with_compact_sentence_starter(right):
            candidates.append(index)

    usable = []
    for index in candidates:
        left = clean[:index].strip()
        right = clean[index:].strip()
        if not left or not right:
            continue
        left_units = text_units(left)
        right_units = text_units(right)
        if left_units < 8 or right_units < 8 or left_units > max_units * 1.18:
            continue
        if left[-1] in "\u3001\uFF0C,\uFF1B;\uFF1A:":
            continue
        if has_likely_compact_sentence_end(left) or left_units >= max_units * 0.62:
            usable.append(index)
    if not usable:
        return 0
    ideal = len(clean) * 0.55
    return min(usable, key=lambda item: abs(item - ideal))


def split_compact_readable_units(text: str, max_units: float) -> list[str]:
    clean = normalize_space(text)
    if not clean:
        return []
    result: list[str] = []
    queue = [part for part in re.split(r"(?<=[\u3002\uFF01\uFF1F])", clean) if part.strip()] or [clean]
    while queue:
        item = normalize_space(queue.pop(0))
        if not item:
            continue
        break_index = find_compact_sentence_break_index(item, max_units)
        if break_index:
            left = item[:break_index].strip()
            right = item[break_index:].strip()
            if left and right:
                if text_units(left) > max_units * 1.45:
                    queue.insert(0, right)
                    queue.insert(0, left)
                else:
                    result.append(left)
                    queue.insert(0, right)
                continue
        if text_units(item) <= max_units:
            result.append(item)
            continue
        result.extend(hard_split_compact_units(item, max_units))
    return [part for part in result if part]


def hard_split_compact_units(text: str, max_units: float) -> list[str]:
    remaining = normalize_space(text)
    chunks: list[str] = []
    while remaining and text_units(remaining) > max_units:
        index = find_compact_hard_split_index(remaining, max_units)
        if index <= 0 or index >= len(remaining):
            break
        chunks.append(remaining[:index].strip())
        remaining = remaining[index:].strip()

    if remaining:
        if chunks and text_units(remaining) < 8 and text_units(join_text(chunks[-1], remaining)) <= max_units * 1.35:
            chunks[-1] = join_text(chunks[-1], remaining)
        else:
            chunks.append(remaining)
    return [chunk for chunk in chunks if chunk] or [text]


def find_compact_hard_split_index(text: str, max_units: float) -> int:
    clean = normalize_space(text)
    if len(clean) <= 1:
        return len(clean)

    running = 0.0
    target_index = len(clean) - 1
    min_index = 1
    for index, char in enumerate(clean, start=1):
        running += text_units(char)
        if running >= max_units * 0.45 and min_index == 1:
            min_index = index
        if running >= max_units:
            target_index = max(1, index - 1)
            break

    max_index = min(len(clean) - 1, target_index + 8)
    min_index = max(1, min(min_index, target_index))
    candidates = [
        index for index in range(min_index, max_index + 1)
        if is_safe_compact_char_boundary(clean, index)
    ]
    if candidates:
        return min(candidates, key=lambda item: abs(item - target_index))

    for index in range(target_index, min_index - 1, -1):
        if is_safe_compact_char_boundary(clean, index):
            return index
    for index in range(target_index + 1, max_index + 1):
        if is_safe_compact_char_boundary(clean, index):
            return index
    return max(1, min(target_index, len(clean) - 1))


def is_safe_compact_char_boundary(text: str, index: int) -> bool:
    left = normalize_space(text[:index])
    right = normalize_space(text[index:])
    if not left or not right or text_units(left) < 4 or text_units(right) < 4:
        return False
    if re.search(r"[0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343]$", left) and re.match(r"^(?:\u6642\u9593|\u65e5|\u6708|\u5e74|\u5206|\u79d2|\u676f|\u4eba)", right):
        return False
    if re.search(r"[0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]\u6708$", left) and re.match(r"^[0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]", right):
        return False
    if is_compact_prefix_fragment_for_next(left, right):
        return False
    if ends_with_compact_subtitle_particle(left) and not has_likely_compact_sentence_end(left):
        return False
    if starts_with_compact_continuation(right) and not starts_with_compact_sentence_starter(right):
        return False
    return True


def format_time(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000
    minutes = milliseconds // 60_000
    milliseconds %= 60_000
    secs = milliseconds // 1000
    millis = milliseconds % 1000
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


if __name__ == "__main__":
    exit_code = main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(exit_code)
