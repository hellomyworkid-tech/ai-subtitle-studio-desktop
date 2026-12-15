"""Hermetic tests for scripts/mlx_whisper_backend.py (no MLX, no model).

- VAD: silero chunks are cut before decoding and every word/segment time is
  mapped back to the original timeline (faster-whisper's own restore logic).
- Contract: detection is eager, decoding lazy; best_of/initial_prompt/language
  reach mlx-whisper; empty speech skips decoding.
- The wrapper plugs into transcribe.collect_segments unchanged.
- download_whisper_model.py --format mlx fetches mlx-community weights.

Run: .venv/bin/python tests/test_mlx_whisper_backend.py
"""

import dataclasses
import importlib.util
import sys
import tempfile
import types
import unittest
import unittest.mock
import wave
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def load_module(alias: str, file_stem: str):
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS_DIR / f"{file_stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = load_module("mlx_whisper_backend_under_test", "mlx_whisper_backend")
transcribe = load_module("transcribe_under_test", "transcribe")

SR = 16000
# Speech at 2-4 s and 10-11 s of a 12 s file: the decoder sees 3 s of audio.
SPEECH_CHUNKS = [{"start": 2 * SR, "end": 4 * SR}, {"start": 10 * SR, "end": 11 * SR}]


def fake_mlx_result():
    # Times on the VAD-concatenated audio (chunk 1 = 0-2 s, chunk 2 = 2-3 s).
    return {
        "language": "ja",
        "segments": [
            {
                "start": 0.4,
                "end": 1.6,
                "text": "本当に申し訳",
                "no_speech_prob": 0.01,
                "words": [
                    {"word": "本当に", "start": 0.4, "end": 0.9, "probability": 0.9},
                    {"word": "申し訳", "start": 0.9, "end": 1.6, "probability": 0.8},
                ],
            },
            {"start": 1.9, "end": 1.9, "text": "", "words": []},
            {
                "start": 2.1,
                "end": 2.7,
                "text": "どうぞ",
                "no_speech_prob": 0.02,
                "words": [{"word": "どうぞ", "start": 2.1, "end": 2.7, "probability": 0.95}],
            },
        ],
    }


class RecordingTranscribe:
    def __init__(self, result=None):
        self.calls = []
        self.result = result or fake_mlx_result()

    def __call__(self, audio, **options):
        self.calls.append((audio, options))
        return self.result


def silent_audio(seconds: float = 12.0):
    return np.zeros(int(seconds * SR), dtype=np.float32)


class VadAndTimestampTests(unittest.TestCase):
    def test_vad_cuts_non_speech_and_restores_original_times(self):
        fake = RecordingTranscribe()
        model = backend.MlxWhisperModel("/models/mlx-whisper-large-v2", transcribe_fn=fake)
        with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=SPEECH_CHUNKS):
            segments, info = model.transcribe(
                silent_audio(),
                language="ja",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500, "threshold": 0.4},
                word_timestamps=True,
                initial_prompt="以下は日本語の映画字幕です。",
            )
            segments = list(segments)
        audio, options = fake.calls[0]
        self.assertEqual(len(audio), 3 * SR)  # only the speech reached the decoder
        self.assertEqual(options["language"], "ja")
        self.assertEqual(options["best_of"], 5)
        # Passed explicitly: BestAttemptDecode judges attempts by these.
        self.assertEqual(options["temperature"], backend.FALLBACK_TEMPERATURES)
        self.assertEqual((options["compression_ratio_threshold"], options["logprob_threshold"], options["no_speech_threshold"]), (2.4, -1.0, 0.6))
        self.assertEqual(options["initial_prompt"], "以下は日本語の映画字幕です。")
        self.assertTrue(options["condition_on_previous_text"])
        self.assertEqual(info.duration, 12.0)
        self.assertEqual(info.language_probability, 1.0)
        self.assertEqual([round(w.start, 2) for w in segments[0].words], [2.4, 2.9])
        self.assertEqual((segments[0].start, segments[0].end), (2.4, 3.6))
        # A word in the second chunk lands after the 6 s of removed silence.
        self.assertEqual((segments[2].words[0].start, segments[2].words[0].end), (10.1, 10.7))
        self.assertEqual(segments[2].no_speech_prob, 0.02)

    def test_without_vad_times_pass_through(self):
        fake = RecordingTranscribe()
        model = backend.MlxWhisperModel("m", transcribe_fn=fake)
        segments = list(model.transcribe(silent_audio(), language="ja", vad_filter=False, word_timestamps=True)[0])
        self.assertEqual(len(fake.calls[0][0]), 12 * SR)
        self.assertEqual(segments[2].words[0].start, 2.1)

    def test_clips_mode_decodes_each_speech_chunk_on_the_original_timeline(self):
        # Times in clips mode are already original-timeline times.
        result = {
            "segments": [
                {"start": 2.4, "end": 3.6, "text": "本当に申し訳", "words": [{"word": "本当に", "start": 2.4, "end": 2.9}]},
                {"start": 10.1, "end": 10.7, "text": "どうぞ", "words": [{"word": "どうぞ", "start": 10.1, "end": 10.7}]},
            ]
        }
        fake = RecordingTranscribe(result)
        model = backend.MlxWhisperModel("m", transcribe_fn=fake, vad_decode="clips")
        with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=SPEECH_CHUNKS):
            segments, info = model.transcribe(silent_audio(), language="ja", vad_filter=True, vad_parameters={"threshold": 0.4})
            segments = list(segments)
        audio, options = fake.calls[0]
        self.assertEqual(len(audio), 12 * SR)  # the whole file, clipped by timestamps
        self.assertEqual(options["clip_timestamps"], [2.0, 4.0, 10.0, 11.0])
        self.assertEqual(info.duration_after_vad, 3.0)
        self.assertEqual([(s.start, s.end) for s in segments], [(2.4, 3.6), (10.1, 10.7)])

    def test_windows_mode_merges_chunks_separated_by_short_pauses(self):
        # Speech at 1-3, 3.5-6, 6.6-8 s (pauses <= 1 s) and 20-22 s: the first
        # three become one window, the far chunk its own; windows cap at 30 s.
        chunks = [
            {"start": 1 * SR, "end": 3 * SR},
            {"start": int(3.5 * SR), "end": 6 * SR},
            {"start": int(6.6 * SR), "end": 8 * SR},
            {"start": 20 * SR, "end": 22 * SR},
        ]
        self.assertEqual(
            backend.merge_speech_windows(chunks),
            [{"start": 1 * SR, "end": 8 * SR}, {"start": 20 * SR, "end": 22 * SR}],
        )
        long_run = [{"start": i * 10 * SR, "end": (i * 10 + 9.5) * SR} for i in range(5)]
        windows = backend.merge_speech_windows(long_run)
        self.assertTrue(all((w["end"] - w["start"]) / SR <= 30 for w in windows))
        self.assertEqual(len(windows), 2)

        fake = RecordingTranscribe({"segments": []})
        model = backend.MlxWhisperModel("m", transcribe_fn=fake, vad_decode="windows")
        with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=chunks):
            list(model.transcribe(np.zeros(24 * SR, dtype=np.float32), language="ja", vad_filter=True, vad_parameters={"threshold": 0.4})[0])
        # Clips are contiguous: the second window opens at the first one's end,
        # so the 12 s gap is decoded as its lead-in. That is what mlx-whisper
        # 0.4.3 does with [1, 8, 20, 22] anyway (it never seeks to a clip's
        # start) and what the sample was measured on; really skipping gaps lost
        # quiet lines VAD missed (12-20 missed vs 8-9) and looped.
        self.assertEqual(fake.calls[0][1]["clip_timestamps"], [1.0, 8.0, 8.0, 22.0])

    def test_failed_decodes_are_dropped(self):
        # A decode still looping after the last temperature, or with a NaN
        # log-probability, is a failed decode (the sample: 歓歓歓..., よかった x17).
        # Low confidence alone is kept, as Whisper keeps it.
        result = {
            "segments": [
                {"start": 1.0, "end": 2.0, "text": "本当に", "avg_logprob": -0.3, "compression_ratio": 1.2, "words": [{"word": "本当に", "start": 1.0, "end": 2.0}]},
                {"start": 2.0, "end": 3.0, "text": "歓歓歓歓歓歓歓歓", "avg_logprob": -0.1, "compression_ratio": 17.5, "words": [{"word": "歓歓歓歓歓歓歓歓", "start": 2.0, "end": 3.0}]},
                {"start": 3.0, "end": 4.0, "text": "よかった", "avg_logprob": float("nan"), "compression_ratio": 1.1, "words": [{"word": "よかった", "start": 3.0, "end": 4.0}]},
                {"start": 4.0, "end": 5.0, "text": "えっ", "avg_logprob": -1.4, "compression_ratio": 0.9, "words": [{"word": "えっ", "start": 4.0, "end": 5.0}]},
            ]
        }
        dropped = []
        model = backend.MlxWhisperModel("m", transcribe_fn=RecordingTranscribe(result), on_failed_decode=dropped.append)
        segments = list(model.transcribe(silent_audio(6.0), language="ja", vad_filter=False, word_timestamps=True)[0])
        self.assertEqual([s.text for s in segments], ["本当に", "えっ"])
        self.assertEqual(len(dropped), 2)

    def test_no_speech_skips_decoding(self):
        fake = RecordingTranscribe()
        model = backend.MlxWhisperModel("m", transcribe_fn=fake, detect_fn=lambda audio: self.fail("no detection on empty audio"))
        with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=[]):
            segments, info = model.transcribe(silent_audio(), vad_filter=True, vad_parameters={"threshold": 0.4})
            self.assertEqual(list(segments), [])
        self.assertEqual(fake.calls, [])
        self.assertEqual(info.language, "")


class UnheardDecodeTests(unittest.TestCase):
    """In windows mode mlx-whisper decodes what is left of a window after its
    last word (often just the VAD padding) and a long window's leading gap as
    decodes of their own. Whisper then writes the closing line it learned from
    subtitle files: a sample (large-v3) had ご視聴ありがとうございました 12 times,
    all of them in the translated subtitles. A decode is dropped when Whisper's
    no-speech head says no speech (no_speech_prob >= 0.6, its own threshold)
    and its text needs more speech than silero hears in the audio that decode
    saw (over 15 kana/kanji per second of speech, plus 3 for an interjection
    VAD can miss). mlx-whisper's seek is in 10 ms frames."""

    def run_model(self, chunks, segments, heard):
        """heard maps a decode's (start, end) span to seconds of speech."""
        dropped, measured = [], []

        def speech_fn(audio, start, end, threshold):
            measured.append((round(start, 2), round(end, 2), threshold))
            return heard.get((round(start, 2), round(end, 2)), 0.0)

        model = backend.MlxWhisperModel(
            "m",
            transcribe_fn=RecordingTranscribe({"segments": segments}),
            vad_decode="windows",
            on_unheard_decode=dropped.append,
            speech_fn=speech_fn,
        )
        with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=chunks):
            kept = list(model.transcribe(silent_audio(60.0), language="ja", vad_filter=True, vad_parameters={"threshold": 0.4}, word_timestamps=True)[0])
        return [s.text for s in kept], [s["text"] for s in dropped], measured

    @staticmethod
    def segment(seek, start, end, text, no_speech_prob):
        return {"seek": seek, "start": start, "end": end, "text": text, "no_speech_prob": no_speech_prob, "words": [{"word": text, "start": start, "end": end, "probability": 0.9}]}

    def test_a_closing_line_written_into_a_window_tail_is_dropped(self):
        # at 998.0 s: the window's last words end 0.5 s before the window
        # does; that tail, decoded on its own, came back as the closing line
        # (silero heard 0.26 s of speech in it, no-speech 0.89).
        window = [{"start": 1 * SR, "end": 30 * SR}]
        texts, dropped, measured = self.run_model(window, [
            self.segment(100, 2.0, 29.5, "社長の最大の無駄遣いは", 0.16),
            self.segment(2950, 29.5, 29.6, "ご視聴ありがとうございました。", 0.89),
        ], {(29.5, 30.0): 0.26})
        self.assertEqual(texts, ["社長の最大の無駄遣いは"])
        self.assertEqual(dropped, ["ご視聴ありがとうございました。"])
        # Only the decode Whisper doubted is measured, over the audio it saw.
        self.assertEqual(measured, [(29.5, 30.0, 0.4)])

    def test_a_line_written_over_a_long_silent_lead_in_is_dropped(self):
        # at 2418 s: a window opening with 30 s of no speech, decoded as
        # お疲れ様でした (no-speech 0.93, silero heard nothing). The decode
        # saw 30 s of audio, not the whole 40 s window.
        chunks = [{"start": 1 * SR, "end": 5 * SR}, {"start": 40 * SR, "end": 45 * SR}]
        texts, dropped, measured = self.run_model(chunks, [
            self.segment(100, 1.5, 4.5, "準備が遅れてごめんなさい", 0.31),
            self.segment(500, 20.0, 22.0, "お疲れ様でした", 0.93),
            self.segment(3500, 40.5, 44.0, "お前かなんだあ", 0.05),
        ], {})
        self.assertEqual(texts, ["準備が遅れてごめんなさい", "お前かなんだあ"])
        self.assertEqual(dropped, ["お疲れ様でした"])
        self.assertEqual(measured, [(5.0, 35.0, 0.4)])

    def test_lines_with_speech_under_them_are_kept_whatever_whisper_doubts(self):
        # example lines from no-speech >= 0.6 decodes: アキ先生は… (16
        # characters over 2.14 s of speech) and あれ? (2 characters, within
        # what VAD can miss, so not even measured).
        window = [{"start": 1 * SR, "end": 30 * SR}]
        texts, dropped, measured = self.run_model(window, [
            self.segment(100, 2.0, 26.5, "あなたにはできない", 0.2),
            self.segment(2650, 26.5, 28.6, "アキ先生はコミカド先生を追い出し", 0.77),
            self.segment(2900, 29.2, 29.4, "あれ?", 0.87),
        ], {(26.5, 30.0): 2.14})
        self.assertEqual(texts, ["あなたにはできない", "アキ先生はコミカド先生を追い出し", "あれ?"])
        self.assertEqual(dropped, [])
        self.assertEqual(measured, [(26.5, 30.0, 0.4)])

    def test_silero_alone_never_drops_a_line_whisper_heard(self):
        # Dialogue under music often scores below the VAD threshold: the sample
        # 話だけでも聞いていただけませんか had 0.29 s of silero speech for 16
        # characters, but Whisper heard speech (no-speech 0.14).
        window = [{"start": 1 * SR, "end": 6 * SR}]
        texts, dropped, measured = self.run_model(window, [
            self.segment(100, 1.5, 5.5, "話だけでも聞いていただけませんか", 0.14),
        ], {(1.0, 6.0): 0.29})
        self.assertEqual(texts, ["話だけでも聞いていただけませんか"])
        self.assertEqual(measured, [])

    def test_a_quiet_interjection_vad_missed_is_kept(self):
        # The gaps are decoded to catch quiet lines VAD misses (どうぞ, 行くぞ).
        window = [{"start": 1 * SR, "end": 31 * SR}]
        texts, dropped, _ = self.run_model(window, [self.segment(100, 2.5, 4.0, "どうぞ", 0.36), self.segment(400, 4.0, 5.0, "行くぞ", 0.9)], {})
        self.assertEqual(texts, ["どうぞ", "行くぞ"])

    def test_latin_script_text_is_not_judged(self):
        # Measured on Japanese only; other scripts keep the previous behaviour.
        window = [{"start": 1 * SR, "end": 30 * SR}]
        texts, dropped, _ = self.run_model(window, [self.segment(2950, 29.5, 29.6, "Thank you for watching.", 0.95)], {})
        self.assertEqual(texts, ["Thank you for watching."])

    def test_the_default_speech_measure_is_silero(self):
        # No mocks: silence holds no speech for the real VAD model.
        self.assertEqual(backend.heard_speech_seconds(silent_audio(3.0), 0.5, 2.5, 0.4), 0.0)


class PreviousTextConditioningTests(unittest.TestCase):
    """large-v3 cascades hallucinations when each window is conditioned on the
    previous one's text: the sample came out at CER 0.571 with 20 repetition loops,
    0.222 without (large-v2 0.238). large-v2 and turbo do better with it
    (0.238 vs 0.265, 0.253 vs 0.280), so it is decided per model, from the
    model's own config: large-v3 is 128 mel bins with 32 decoder layers."""

    def model_dir(self, n_mels, n_text_layer):
        import json, tempfile

        path = Path(tempfile.mkdtemp())
        (path / "config.json").write_text(json.dumps({"n_mels": n_mels, "n_text_layer": n_text_layer, "n_audio_layer": 32}))
        return str(path)

    def decode_options(self, model_path):
        fake = RecordingTranscribe()
        model = backend.MlxWhisperModel(model_path, transcribe_fn=fake)
        list(model.transcribe(silent_audio(), language="ja", vad_filter=False, condition_on_previous_text=True)[0])
        return fake.calls[0][1]

    def test_large_v3_decodes_each_window_on_its_own(self):
        self.assertFalse(self.decode_options(self.model_dir(128, 32))["condition_on_previous_text"])

    def test_large_v2_and_turbo_keep_the_previous_text(self):
        self.assertTrue(self.decode_options(self.model_dir(80, 32))["condition_on_previous_text"])
        self.assertTrue(self.decode_options(self.model_dir(128, 4))["condition_on_previous_text"])

    def test_a_model_without_a_readable_config_keeps_the_previous_text(self):
        self.assertTrue(self.decode_options("/nonexistent/mlx-whisper-model")["condition_on_previous_text"])


class ContractTests(unittest.TestCase):
    def test_detection_is_eager_and_decoding_lazy(self):
        fake = RecordingTranscribe()
        detected = []

        def detect(audio):
            detected.append(len(audio))
            return "ja", 0.98

        model = backend.MlxWhisperModel("m", transcribe_fn=fake, detect_fn=detect)
        segments, info = model.transcribe(silent_audio(60.0), beam_size=1)
        # The --detect-language-only probe reads info and never iterates.
        self.assertEqual((info.language, info.language_probability), ("ja", 0.98))
        self.assertEqual(detected, [60 * SR])
        self.assertEqual(fake.calls, [])
        list(segments)
        self.assertEqual(fake.calls[0][1]["language"], "ja")


class CollectSegmentsIntegrationTests(unittest.TestCase):
    def test_collect_segments_accepts_the_mlx_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "audio.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(SR)
                handle.writeframes(b"\x00\x00" * 12 * SR)
            model = backend.MlxWhisperModel("m", transcribe_fn=RecordingTranscribe())
            with unittest.mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=SPEECH_CHUNKS), \
                    unittest.mock.patch.object(transcribe, "report_progress"):
                raw_segments, info, duration = transcribe.collect_segments(
                    model, wav_path, "ja", True, 500, 0.4, "silero_v4", True, 12.0
                )
        self.assertEqual(info.language, "ja")
        self.assertEqual(duration, 12.0)
        self.assertEqual([entry["text"] for entry in raw_segments], ["本当に", "申し訳", "どうぞ"])
        self.assertEqual(raw_segments[-1]["start"], 10.1)
        self.assertEqual(raw_segments[-1]["segmentId"], 2)
        self.assertEqual(raw_segments[0]["probability"], 0.9)
        self.assertEqual(raw_segments[0]["no_speechProb"], 0.01)



class DownloadFormatTests(unittest.TestCase):
    def test_mlx_format_uses_mlx_community_weights(self):
        download = load_module("download_whisper_model_under_test", "download_whisper_model")
        self.assertEqual(download.resolve_repo_id("large-v2", "mlx"), "mlx-community/whisper-large-v2-mlx")
        self.assertEqual(download.model_files_for_format("mlx"), (["config.json", "weights.npz"], []))
        # The CTranslate2 path is unchanged.
        self.assertEqual(download.resolve_repo_id("large-v2"), "Systran/faster-whisper-large-v2")
        self.assertEqual(download.model_files_for_format("ct2")[0], ["model.bin", "config.json", "tokenizer.json"])


class DecodeProgressTests(unittest.TestCase):
    """mlx_whisper.transcribe decodes the whole file in one call; the segments
    only come back at the end. Its tqdm bar (one update per decoded window)
    is routed to a callback so long videos show live progress — a 2-hour
    video used to show none for 13 minutes."""

    def test_progress_bar_updates_reach_the_callback(self):
        import types

        module = types.SimpleNamespace(tqdm="original-tqdm")
        fractions = []
        with backend.report_decode_progress(module, fractions.append):
            with module.tqdm.tqdm(total=200, unit="frames", disable=True) as bar:
                bar.update(50)
                bar.update(150)
        self.assertEqual(fractions, [0.25, 1.0])
        self.assertEqual(module.tqdm, "original-tqdm")

    def test_real_decode_path_reports_progress_while_decoding(self):
        import types

        fractions = []

        def fake_mlx_transcribe(audio, **options):
            with fake_module.tqdm.tqdm(total=1000, unit="frames", disable=options.get("verbose") is not False) as bar:
                bar.update(400)
                self.assertEqual(fractions, [0.4], "progress must arrive during the decode")
                bar.update(600)
            return {"segments": [{"start": 0.0, "end": 1.0, "text": "テスト", "words": []}]}

        fake_model = types.SimpleNamespace(decode="Whisper.decode")
        loaded = []

        def get_model(path, dtype):
            loaded.append((path, dtype))
            return fake_model

        fake_module = types.SimpleNamespace(tqdm=types.SimpleNamespace(tqdm=None), transcribe=fake_mlx_transcribe, ModelHolder=types.SimpleNamespace(get_model=get_model))
        fake_package = types.SimpleNamespace(transcribe=fake_mlx_transcribe)
        fake_decoding = types.SimpleNamespace(categorical="mlx-whisper's compiled sampler")
        seeds = []
        fake_core = types.SimpleNamespace(random=types.SimpleNamespace(seed=seeds.append), float16="float16")
        # MLX itself is faked too: a real import inside patch.dict would be
        # dropped from sys.modules afterwards, and importing its extension a
        # second time aborts the process.
        fake_mlx = types.SimpleNamespace(core=fake_core)
        with unittest.mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_core, "mlx_whisper": fake_package, "mlx_whisper.transcribe": fake_module, "mlx_whisper.decoding": fake_decoding}):
            model = backend.MlxWhisperModel("m")
            segments, _ = model.transcribe(silent_audio(2.0), language="ja", vad_filter=False)
            # Hooked after transcribe() returns, as collect_segments does: it
            # only knows the timeline mapping once it has the info object.
            model.on_progress = fractions.append
            segments = list(segments)
        self.assertEqual([segment.text for segment in segments], ["テスト"])
        self.assertEqual(fractions, [0.4, 1.0])
        # The real decode path samples fallback temperatures with fresh noise,
        # from the same seed every transcription.
        self.assertIs(fake_decoding.categorical, backend.sample_with_fresh_noise)
        self.assertEqual(seeds, [backend.SAMPLING_SEED])
        # ... and keeps the best attempt when every temperature fails, on the
        # fp16 model mlx_whisper.transcribe decodes with.
        self.assertEqual(loaded, [("m", "float16")])
        self.assertIsInstance(fake_model.decode, backend.BestAttemptDecode)
        self.assertEqual(fake_model.decode.decode, "Whisper.decode")


class BestAttemptTests(unittest.TestCase):
    """When every fallback temperature fails, mlx-whisper (like openai-whisper)
    keeps the last attempt, the temperature-1.0 one, usually the worst.
    faster-whisper keeps the attempt with the highest average log-probability
    among those that did not loop; so does the backend now. The kept attempt
    carries the last temperature, as in faster-whisper, so a failed window is
    never the next one's context."""

    @dataclasses.dataclass(frozen=True)
    class Result:  # the fields of mlx_whisper.decoding.DecodingResult used here
        text: str
        avg_logprob: float
        compression_ratio: float
        no_speech_prob: float = 0.1
        temperature: float = 0.0

    def run_fallback(self, attempts):
        """Feed the attempts to the wrapper the way decode_with_fallback calls
        it, one temperature at a time, until one passes; return what
        decode_with_fallback would get back from the last call."""
        queue = list(attempts)
        decode = backend.BestAttemptDecode(lambda segment, options: dataclasses.replace(queue.pop(0), temperature=options.temperature))
        for temperature in backend.FALLBACK_TEMPERATURES:
            result = decode("mel", types.SimpleNamespace(temperature=temperature))
            if not backend.fallback_needed(result):
                break
        return result

    def test_the_best_attempt_wins_when_every_temperature_fails(self):
        # at 1121 s with fresh sampling noise: 0.8 had the line, just under
        # the log-probability bar; 1.0 came back as me2持った持った持った.
        result = self.run_fallback([
            self.Result("んんんんんんんんんんんんんん", -0.49, 3.0),
            self.Result("んんんんんんんんんんんんんん", -0.49, 3.0),
            self.Result("んんんんんんんんんんんん", -0.54, 2.6),
            self.Result("天文台の前で 天文台の前で 天文台の前で", -0.79, 4.6),
            self.Result("うんここからでもほしがきれいにみえています", -1.05, 1.2),
            self.Result("me2持った持った持った", -3.11, 1.4),
        ])
        self.assertEqual(result.text, "うんここからでもほしがきれいにみえています")
        self.assertEqual(result.temperature, 1.0)

    def test_a_nan_attempt_is_never_kept(self):
        # at 653 s with the frozen sampling noise: 26 s of music, ここ at
        # every temperature until 1.0 looped with a NaN log-probability.
        result = self.run_fallback([
            self.Result("ここ", -1.16, 0.4),
            self.Result("ここ", -1.16, 0.4),
            self.Result("ここ", -1.16, 0.4),
            self.Result("ここえ?え?え?え?え?え?え?え?", -1.2, 3.1),
            self.Result("ああああああああああああ", -1.4, 9.0),
            self.Result("ここってってってってってってって", float("nan"), 19.3),
        ])
        self.assertEqual((result.text, result.temperature), ("ここ", 1.0))

    def test_a_last_attempt_with_a_nan_log_probability_counts_as_failed(self):
        # mlx-whisper's own check lets NaN through (it compares as False).
        result = self.run_fallback([self.Result("ここ", -1.16, 0.4)] * 5 + [self.Result("ここ", float("nan"), 0.4)])
        self.assertEqual(result.avg_logprob, -1.16)

    def test_when_every_attempt_loops_the_most_probable_loop_is_kept(self):
        # It is dropped downstream as a failed decode, as before.
        result = self.run_fallback([self.Result("ああああ", -1.2 - i / 10, 5.0) for i in range(6)])
        self.assertEqual(result.text, "ああああ")
        self.assertEqual(result.avg_logprob, -1.2)

    def test_an_attempt_that_passes_is_returned_as_is(self):
        result = self.run_fallback([self.Result("んんんんんんんん", -0.5, 3.0), self.Result("いえ", -0.85, 0.4)])
        self.assertEqual((result.text, result.temperature), ("いえ", 0.2))

    def test_silence_is_not_a_failure(self):
        # Whisper's own rule: no-speech over 0.6 ends the fallback.
        result = self.run_fallback([self.Result("ここ", -1.3, 0.4, no_speech_prob=0.8)])
        self.assertEqual((result.text, result.temperature), ("ここ", 0.0))


class SamplingContractTests(unittest.TestCase):
    def test_sampling_uses_new_draws_and_resets_once_per_transcription(self):
        random = unittest.mock.Mock()
        random.categorical.side_effect = [11, 22, 11]
        core = types.SimpleNamespace(random=random)
        decoding = types.SimpleNamespace()
        logits = np.array([1.0, 2.0])
        with unittest.mock.patch.dict(sys.modules, {"mlx": types.SimpleNamespace(core=core), "mlx.core": core}):
            backend.use_fresh_sampling_noise(decoding, random)
            self.assertEqual(decoding.categorical(logits, 0.5), 11)
            self.assertEqual(decoding.categorical(logits, 0.5), 22)
            random.seed.assert_called_once_with(backend.SAMPLING_SEED)
            backend.use_fresh_sampling_noise(decoding, random)
            self.assertEqual(decoding.categorical(logits, 0.5), 11)
            self.assertEqual(random.seed.call_count, 2)
            np.testing.assert_array_equal(random.categorical.call_args.args[0], logits / 0.5)


@unittest.skipUnless(importlib.util.find_spec("mlx_whisper"), "needs mlx-whisper (Apple Silicon)")
class FallbackSamplingTests(unittest.TestCase):
    """mlx-whisper 0.4.3 samples its fallback temperatures with an
    mx.compile'd function that does not declare mx.random.state: it draws
    the same noise on every call, at every step, whatever the seed. Each step
    of a fallback decode then favours the same tokens and loops (the sample:
    シシシ…, keyskeys…, ỏỏỏ…, with NaN log-probabilities), so a window that
    failed at temperature 0 was lost whatever the fallback."""

    @classmethod
    def setUpClass(cls):
        # MLX may be installed on a headless Mac without an accessible GPU.
        # Retrying a failed native import can abort Python in nanobind.
        try:
            import mlx.core as mx
        except ImportError as error:
            if "No Metal device available" in str(error):
                raise unittest.SkipTest("MLX sampling requires an accessible Metal device") from error
            raise
        cls.mx = mx
        cls.decoding = importlib.import_module("mlx_whisper.decoding")

    def setUp(self):
        self.original = self.decoding.categorical
        self.addCleanup(setattr, self.decoding, "categorical", self.original)

    def draws(self, count):
        logits = self.mx.zeros((5, 1000))  # uniform: every draw should differ
        return [tuple(self.decoding.categorical(logits, 1.0).tolist()) for _ in range(count)]

    def test_each_sampling_step_draws_fresh_noise(self):
        backend.use_fresh_sampling_noise(self.decoding, self.mx.random)
        self.assertEqual(len(set(self.draws(4))), 4)

    def test_a_transcription_samples_the_same_way_every_run(self):
        backend.use_fresh_sampling_noise(self.decoding, self.mx.random)
        first = self.draws(3)
        backend.use_fresh_sampling_noise(self.decoding, self.mx.random)
        self.assertEqual(self.draws(3), first)


if __name__ == "__main__":
    unittest.main()
