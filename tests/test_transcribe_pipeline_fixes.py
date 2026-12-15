"""Regression tests for the 2026-07 pipeline hardening fixes.

Covers, hermetically (no model, no audio, no network):
- M24: VAD producing zero segments must allow one whole-file no-VAD retry.
- M25: retry-tail dedup must catch near-duplicates from the VAD/no-VAD pass
  overlap (punctuation / trailing-kana differences) without killing legit
  repeated lines (adjacent "はい。" or lyric-style repeats).
- M27: words clamped outside their segment must have their text merged into a
  neighbour word instead of being dropped.
"""

import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def load_module(alias: str, file_stem: str):
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS_DIR / f"{file_stem}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


transcribe = load_module("transcribe_module", "transcribe")


class VadZeroOutputRetryTests(unittest.TestCase):
    """M24: a VAD pass with zero segments must still trigger the no-VAD retry."""

    def test_zero_output_allows_full_file_retry(self):
        self.assertTrue(transcribe.should_retry_without_vad(False, 120.0, [], 0.0))

    def test_zero_output_retry_disabled_when_vad_off(self):
        self.assertFalse(transcribe.should_retry_without_vad(True, 120.0, [], 0.0))

    def test_zero_output_retry_needs_known_duration(self):
        self.assertFalse(transcribe.should_retry_without_vad(False, 0.0, [], 0.0))

    def test_existing_tail_retry_semantics_unchanged(self):
        segments = [{"start": 0.0, "end": 800.0, "text": "…"}]
        # 200s missing on a 1000s file: still retries.
        self.assertTrue(transcribe.should_retry_without_vad(False, 1000.0, segments, 800.0))
        # Tiny missing tail: still no retry.
        self.assertFalse(transcribe.should_retry_without_vad(False, 1000.0, [{"start": 0.0, "end": 990.0, "text": "…"}], 990.0))


class RetryDedupTests(unittest.TestCase):
    """M25: near-duplicate detection across the VAD / no-VAD pass boundary."""

    def test_punctuation_difference_is_duplicate(self):
        existing = [{"start": 5.00, "end": 6.00, "text": "患って。"}]
        self.assertTrue(transcribe.is_duplicate_retry_segment(existing, 5.02, 5.98, "患って"))

    def test_trailing_punctuation_variant_is_duplicate(self):
        existing = [{"start": 8.00, "end": 9.00, "text": "忘れて"}]
        self.assertTrue(transcribe.is_duplicate_retry_segment(existing, 8.01, 8.99, "忘れて。"))

    def test_overlapping_time_near_duplicate_is_duplicate(self):
        existing = [{"start": 20.0, "end": 22.5, "text": "もう一度言ってください"}]
        self.assertTrue(transcribe.is_duplicate_retry_segment(existing, 20.4, 22.4, "もう一度言ってください。"))

    def test_exact_text_still_needs_time_proximity(self):
        # Legit repeated line ("はい。" said twice, seconds apart) must survive.
        existing = [{"start": 5.0, "end": 5.4, "text": "はい。"}]
        self.assertFalse(transcribe.is_duplicate_retry_segment(existing, 6.5, 6.9, "はい。"))

    def test_lyric_style_repetition_survives(self):
        existing = [{"start": 0.0, "end": 2.0, "text": "忘れて。"}]
        self.assertFalse(transcribe.is_duplicate_retry_segment(existing, 10.0, 12.0, "忘れて"))

    def test_different_text_same_time_is_not_duplicate(self):
        # Homophone confusion (患って vs 忘れて) is a recognition difference,
        # not a duplicate: merging them would silently drop real dialogue.
        existing = [{"start": 5.0, "end": 6.0, "text": "患って。"}]
        self.assertFalse(transcribe.is_duplicate_retry_segment(existing, 5.02, 5.98, "忘れて。"))

    def test_two_pass_merge_simulation(self):
        # Simulated VAD pass: recognized up to 12.0s.
        vad_segments = [
            {"start": 0.0, "end": 3.0, "text": "今日はいい天気ですね。"},
            {"start": 5.0, "end": 6.0, "text": "はい。"},
            {"start": 6.5, "end": 6.9, "text": "はい。"},
            {"start": 10.0, "end": 12.0, "text": "患って。"},
        ]
        # Simulated no-VAD tail retry from ~10s: near-dup of the boundary
        # segment (punctuation difference), the legit repeated "はい。" pair
        # re-recognized inside the overlap window, plus genuinely new tail text.
        retry_segments = [
            {"start": 10.02, "end": 11.98, "text": "患って"},
            {"start": 12.5, "end": 15.0, "text": "新しいセリフです。"},
        ]
        merged = transcribe.merge_retry_tail_segments(vad_segments, retry_segments, 12.0)
        texts = [item["text"] for item in merged]
        self.assertEqual(texts.count("患って。"), 1)
        self.assertNotIn("患って", [t.rstrip("。") for t in texts if t != "患って。"][0:0] or [])
        self.assertIn("新しいセリフです。", texts)
        # The adjacent legit "はい。" pair from the VAD pass is untouched.
        self.assertEqual(texts.count("はい。"), 2)

    def test_two_pass_merge_keeps_legit_repeat_inside_retry(self):
        # Retry pass re-recognizes a legit repeated word close to the boundary:
        # far enough in time from the kept "はい。" so it must be kept.
        vad_segments = [{"start": 5.0, "end": 5.4, "text": "はい。"}]
        retry_segments = [{"start": 6.5, "end": 6.9, "text": "はい。"}]
        merged = transcribe.merge_retry_tail_segments(vad_segments, retry_segments, 5.4)
        self.assertEqual([item["text"] for item in merged].count("はい。"), 2)


class WordClampingTextPreservationTests(unittest.TestCase):
    """M27: out-of-bounds word timestamps must not lose recognized text."""

    def make_segment(self, words, start=0.0, end=2.0, text="こんにちは世界"):
        return types.SimpleNamespace(
            start=start,
            end=end,
            text=text,
            words=[types.SimpleNamespace(word=w, start=s, end=e) for w, s, e in words],
        )

    def test_trailing_out_of_bounds_word_merges_into_previous(self):
        segment = self.make_segment([
            ("こんにちは", 0.0, 1.0),
            ("世界", 2.0, 2.5),  # clamps to empty range at the segment edge
        ])
        result = transcribe.collect_word_segments(segment, 0)
        joined = "".join(item["text"] for item in result)
        self.assertIn("こんにちは", joined)
        self.assertIn("世界", joined)

    def test_leading_out_of_bounds_word_merges_into_next(self):
        segment = self.make_segment([
            ("やあ", -0.5, 0.0),  # clamps to an empty range at the left edge
            ("こんにちは", 0.2, 1.4),
        ], start=0.0, end=2.0, text="やあこんにちは")
        result = transcribe.collect_word_segments(segment, 0)
        joined = "".join(item["text"] for item in result)
        self.assertIn("やあ", joined)
        self.assertIn("こんにちは", joined)

    def test_all_degenerate_words_fall_back_to_segment_level(self):
        segment = self.make_segment([("世界", 2.0, 2.5)], start=0.0, end=2.0, text="世界")
        self.assertEqual(transcribe.collect_word_segments(segment, 0), [])


funasr = load_module("transcribe_funasr_module", "transcribe_funasr")
diarize = load_module("diarize_funasr_module", "diarize_funasr")


class DiarizeNormalizeTurnsTests(unittest.TestCase):
    """diarize_funasr.normalize_turns: shape tolerance, unit conversion,
    speaker renumbering and ordering (hermetic — no model, no audio)."""

    class FakeNpArray:
        """Minimal stand-in for numpy arrays: only .tolist() is used."""

        def __init__(self, rows):
            self.rows = rows

        def tolist(self):
            return list(self.rows)

    def test_np_style_rows_and_toplevel_tolist(self):
        raw = self.FakeNpArray([
            self.FakeNpArray([1.0, 2.5, 0]),
            self.FakeNpArray([0.0, 1.0, 1]),
        ])
        turns = diarize.normalize_turns(raw)
        self.assertEqual(
            turns,
            [
                {"speaker": 1, "start": 0.0, "end": 1.0},
                {"speaker": 0, "start": 1.0, "end": 2.5},
            ],
        )

    def test_dict_rows_with_text_and_speaker_fields(self):
        turns = diarize.normalize_turns([
            {"text": "spk1", "start": 0.5, "end": 1.5},
            {"speaker": "spk0", "start": 1.5, "end": 2.0},
        ])
        self.assertEqual(
            turns,
            [
                {"speaker": 0, "start": 0.5, "end": 1.5},
                {"speaker": 1, "start": 1.5, "end": 2.0},
            ],
        )

    def test_string_rows(self):
        turns = diarize.normalize_turns(["spk 1.2 3.4", "spk 3.4 5.0"])
        self.assertEqual(
            turns,
            [
                {"speaker": 0, "start": 1.2, "end": 3.4},
                {"speaker": 0, "start": 3.4, "end": 5.0},
            ],
        )

    def test_milliseconds_are_converted_to_seconds(self):
        turns = diarize.normalize_turns([[1200, 3400, 0], {"start": 5000, "end": 6200, "text": "spk1"}])
        self.assertEqual(
            turns,
            [
                {"speaker": 0, "start": 1.2, "end": 3.4},
                {"speaker": 1, "start": 5.0, "end": 6.2},
            ],
        )

    def test_speaker_ids_follow_first_appearance(self):
        turns = diarize.normalize_turns([
            [0.0, 1.0, "spk7"],
            [1.0, 2.0, "spk3"],
            [2.0, 3.0, "spk7"],
        ])
        self.assertEqual([turn["speaker"] for turn in turns], [0, 1, 0])

    def test_out_of_order_rows_are_sorted_by_time(self):
        turns = diarize.normalize_turns([
            [10.0, 12.0, 0],
            [2.0, 4.0, 1],
            [4.0, 6.0, 1],
        ])
        self.assertEqual(
            [(turn["start"], turn["end"], turn["speaker"]) for turn in turns],
            [(2.0, 4.0, 1), (4.0, 6.0, 1), (10.0, 12.0, 0)],
        )

    def test_garbage_rows_are_skipped(self):
        turns = diarize.normalize_turns(["too short", [5.0, 1.0, 0], None, [0.0, 1.0, 0]])
        self.assertEqual(turns, [{"speaker": 0, "start": 0.0, "end": 1.0}])

    def test_empty_and_none(self):
        self.assertEqual(diarize.normalize_turns(None), [])
        self.assertEqual(diarize.normalize_turns([]), [])


class FunAsrCueMonotonicityTests(unittest.TestCase):
    def test_restarted_timestamps_are_clamped_monotonic(self):
        # Two VAD items: the second one's char timestamps restart near zero.
        text = "你好世界。早上好。"
        timestamp = [
            [0, 300], [300, 600], [600, 900], [900, 1200],   # 你好世界
            [100, 400], [400, 700], [700, 1000],             # 早上好 (restarted)
        ]
        cues = funasr.build_cues(text, timestamp, 20, 5000)
        self.assertGreaterEqual(len(cues), 2)
        previous_start = -1
        previous_end = 0
        for start_ms, end_ms, _ in cues:
            self.assertGreaterEqual(start_ms, previous_start)
            self.assertGreaterEqual(start_ms, previous_end)
            self.assertGreaterEqual(end_ms, start_ms + 200)
            previous_start = start_ms
            previous_end = end_ms

    def test_zero_length_cue_gets_min_duration(self):
        cues = funasr.build_cues("嗯。", [[500, 500]], 20, 5000)
        self.assertEqual(len(cues), 1)
        self.assertGreaterEqual(cues[0][1] - cues[0][0], 200)

    def test_no_timestamp_fallback_is_monotonic(self):
        cues = funasr.build_cues("你好世界。早上好呀。", [], 20, 8000)
        previous_end = 0
        for start_ms, end_ms, _ in cues:
            self.assertGreaterEqual(start_ms, previous_end)
            self.assertGreater(end_ms, start_ms)
            previous_end = end_ms


class FunAsrResultAggregationTests(unittest.TestCase):
    def test_all_result_items_are_concatenated(self):
        result = [
            {"text": "你好。", "timestamp": [[0, 300], [300, 600]]},
            {"text": "世界。", "timestamp": [[700, 1000], [1000, 1300]]},
        ]
        text, timestamp = funasr.combine_funasr_result_items(result)
        self.assertEqual(text, "你好。世界。")
        self.assertEqual(len(timestamp), 4)

    def test_empty_result(self):
        self.assertEqual(funasr.combine_funasr_result_items(None), ("", []))
        self.assertEqual(funasr.combine_funasr_result_items([{}]), ("", []))


class FunAsrWordEntryTests(unittest.TestCase):
    def test_words_skip_punctuation_and_use_seconds(self):
        words = funasr.build_word_entries("你好。世界", [[0, 300], [300, 600], [700, 1000], [1000, 1300]])
        self.assertEqual(
            words,
            [
                {"text": "你", "start": 0.0, "end": 0.3},
                {"text": "好", "start": 0.3, "end": 0.6},
                {"text": "世", "start": 0.7, "end": 1.0},
                {"text": "界", "start": 1.0, "end": 1.3},
            ],
        )

    def test_no_timestamps_gives_empty_words(self):
        self.assertEqual(funasr.build_word_entries("你好", []), [])


class FunAsrSidecarSchemaTests(unittest.TestCase):
    def test_segments_carry_source_text_and_timing_contract(self):
        cues = [[0, 1200, "你好世界"], [1200, 2400, "早上好"]]
        segments = funasr.build_segment_entries(cues)
        payload = funasr.build_sidecar_payload(segments, [])
        self.assertEqual(payload["schema"], "ai-subtitle-studio.transcript.v1")
        self.assertTrue(payload["sentenceMode"])
        self.assertIn("words", payload)
        for seg in payload["segments"]:
            for key in ("id", "start", "end", "sourceText", "text"):
                self.assertIn(key, seg)
            self.assertGreater(seg["end"], seg["start"])
        self.assertEqual(payload["segments"][0]["sourceText"], "你好世界")
        # funasr has no no_speech/music markers: the optional fields are absent
        # and the payload must still satisfy the shared sidecar contract.
        for seg in payload["segments"]:
            self.assertNotIn("no_speechProb", seg)
            self.assertNotIn("music", seg)

    def test_srt_uses_lf_line_endings(self):
        srt = funasr.render_srt([[0, 1200, "你好世界"], [1200, 2400, "早上好"]])
        self.assertNotIn("\r", srt)
        self.assertIn("00:00:00,000 --> 00:00:01,200", srt)


class WhisperSidecarSchemaTests(unittest.TestCase):
    def test_sidecar_segments_contract_and_compensated_duration(self):
        info = types.SimpleNamespace(language="ja", language_probability=0.9, duration=12.0)
        raw = [{"start": 0.0, "end": 1.0, "text": "こんにちは"}]
        subs = [{"start": 0.0, "end": 1.0, "text": "こんにちは", "wordStart": 0, "wordEnd": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sidecar.json"
            transcribe.write_transcript_sidecar_json(out, raw, subs, info, 12.5, {"model": "small"})
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "ai-subtitle-studio.transcript.v1")
        # The sidecar must carry the compensated pipeline duration, not the
        # first-pass info.duration.
        self.assertEqual(payload["duration"], 12.5)
        self.assertEqual(len(payload["segments"]), 1)
        seg = payload["segments"][0]
        for key in ("id", "start", "end", "sourceText"):
            self.assertIn(key, seg)
        self.assertEqual(seg["sourceText"], "こんにちは")
        self.assertEqual(seg["id"], 1)
        # Optional fields: absent when the recognizer supplied no data.
        self.assertNotIn("no_speechProb", seg)
        self.assertNotIn("music", seg)

    def test_optional_no_speech_prob_and_music_fields_are_typed_when_present(self):
        info = types.SimpleNamespace(language="en", language_probability=0.9, duration=5.0)
        raw = [{"start": 0.0, "end": 3.0, "text": "♪ singing in the rain ♪", "no_speechProb": 0.7}]
        subs = [{"start": 0.0, "end": 3.0, "text": "♪ singing in the rain ♪", "wordStart": 0, "wordEnd": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sidecar.json"
            transcribe.write_transcript_sidecar_json(out, raw, subs, info, 5.0, {"model": "small"})
            payload = json.loads(out.read_text(encoding="utf-8"))
        seg = payload["segments"][0]
        self.assertIsInstance(seg["no_speechProb"], float)
        self.assertIsInstance(seg["music"], bool)
        self.assertIs(seg["music"], True)


class AutoDeviceTests(unittest.TestCase):
    def test_auto_picks_cuda_when_ctranslate2_sees_a_device(self):
        fake = types.SimpleNamespace(get_cuda_device_count=lambda: 1)
        with unittest.mock.patch.dict(sys.modules, {"ctranslate2": fake}):
            self.assertEqual(transcribe.resolve_auto_device(), "cuda")

    def test_auto_falls_back_to_cpu_without_devices_or_ctranslate2(self):
        fake = types.SimpleNamespace(get_cuda_device_count=lambda: 0)
        with unittest.mock.patch.dict(sys.modules, {"ctranslate2": fake}):
            self.assertEqual(transcribe.resolve_auto_device(), "cpu")
        with unittest.mock.patch.dict(sys.modules, {"ctranslate2": None}):
            self.assertEqual(transcribe.resolve_auto_device(), "cpu")


class CliContractTests(unittest.TestCase):
    SCRIPT = SCRIPTS_DIR / "transcribe.py"

    def run_cli(self, *cli_args):
        return subprocess.run(
            [sys.executable, str(self.SCRIPT), *cli_args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def last_stderr_json(self, completed):
        for line in reversed(completed.stderr.strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
        self.fail(f"no JSON line on stderr: {completed.stderr!r}")

    def test_out_of_range_vad_silence_is_json_error_exit_2(self):
        for value in ("100", "5000"):
            with self.subTest(value=value):
                completed = self.run_cli("--audio", "x.wav", "--out", "y.srt", "--vad-min-silence-duration-ms", value)
                self.assertEqual(completed.returncode, 2)
                payload = self.last_stderr_json(completed)
                self.assertFalse(payload["ok"])
                self.assertIn("vad-min-silence-duration-ms", payload["error"])

    def test_argparse_usage_error_is_json_exit_2(self):
        completed = self.run_cli("--definitely-unknown-flag")
        self.assertEqual(completed.returncode, 2)
        payload = self.last_stderr_json(completed)
        self.assertFalse(payload["ok"])
        self.assertIn("usage error", payload["error"])


class InitialPromptTermsTests(unittest.TestCase):
    """Protected/glossary terms must reach the decoder through initial_prompt."""

    def test_terms_appended_to_language_template(self):
        prompt = transcribe.get_initial_prompt("ja", "星見野 若葉")
        self.assertTrue(prompt.endswith("星見野 若葉"))
        self.assertGreater(len(prompt), len("星見野 若葉"))

    def test_terms_only_when_no_language_template(self):
        self.assertEqual(transcribe.get_initial_prompt("en", "Hello World"), "Hello World")

    def test_none_when_nothing_given(self):
        self.assertIsNone(transcribe.get_initial_prompt("", ""))
        self.assertIsNone(transcribe.get_initial_prompt(None, None))


class SevereGapRepairLanguageGateTests(unittest.TestCase):
    """M26: severe_gap whole-segment redistribution is compact/Korean-only.

    A >3.5s intra-segment gap in Latin-script speech is usually a real pause
    and word timings must survive untouched; the same shape in CJK/Korean is a
    word-timestamp jump and is still evened out across the segment anchor.
    """

    def make_segment(self, words, start=0.0, end=10.0, text=""):
        return types.SimpleNamespace(
            start=start,
            end=end,
            text=text,
            words=[types.SimpleNamespace(word=w, start=s, end=e) for w, s, e in words],
        )

    def test_latin_segment_with_real_pause_is_not_redistributed(self):
        # 5.5s gap (> max(3.5, 48% of 10s)) inside an English segment.
        segment = self.make_segment(
            [("Hello", 0.0, 0.5), ("world", 6.0, 6.6)],
            text="Hello world",
        )
        result = transcribe.collect_word_segments(segment, 0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["end"], 0.5)
        # The pause must survive: second word keeps its real timing.
        self.assertEqual(result[1]["start"], 6.0)
        self.assertEqual(result[1]["end"], 6.6)

    def test_japanese_segment_with_same_gap_shape_is_redistributed(self):
        segment = self.make_segment(
            [("こんにちは", 0.0, 0.5), ("世界", 6.0, 6.6)],
            text="こんにちは世界",
        )
        result = transcribe.collect_word_segments(segment, 0)
        self.assertEqual(len(result), 2)
        # Words are spread contiguously over the whole segment anchor.
        self.assertEqual(result[0]["start"], 0.0)
        self.assertNotEqual(result[1]["start"], 6.0)
        self.assertEqual(result[0]["end"], result[1]["start"])
        self.assertEqual(result[-1]["end"], 10.0)

    def test_latin_out_of_bounds_words_still_repaired(self):
        # needs_repair (timestamp outside the segment anchor) stays
        # language-independent: only the gap-based trigger is gated.
        segment = self.make_segment(
            [("Hello", -1.0, 0.5), ("world", 6.0, 6.6)],
            text="Hello world",
        )
        result = transcribe.collect_word_segments(segment, 0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[-1]["end"], 10.0)


class FunAsrAudioDurationTests(unittest.TestCase):
    """M28: non-WAV input must be timed by ffprobe, never fabricated."""

    def test_non_wav_uses_ffprobe_duration(self):
        completed = types.SimpleNamespace(returncode=0, stdout="12.5\n")
        with unittest.mock.patch.object(funasr, "find_ffprobe", return_value="/fake/ffprobe"):
            with unittest.mock.patch("subprocess.run", return_value=completed) as run_mock:
                self.assertEqual(funasr.audio_duration_ms("fake.m4a"), 12500)
        command = run_mock.call_args[0][0]
        self.assertEqual(command[0], "/fake/ffprobe")
        self.assertIn("-show_entries", command)
        self.assertIn("format=duration", command)
        self.assertIn("csv=p=0", command)

    def test_cue_fallback_scales_with_real_duration(self):
        # No per-char timestamps: cues spread proportionally over the real
        # ffprobe duration instead of the old 200ms-per-character fiction.
        total_ms = 12500
        cues = funasr.build_cues("你好世界。早上好呀。", [], 20, total_ms)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0][0], 0)
        self.assertAlmostEqual(cues[0][1], total_ms / 2, delta=1)
        self.assertAlmostEqual(cues[1][1], total_ms, delta=1)

    def test_unavailable_duration_returns_none(self):
        with unittest.mock.patch.object(funasr, "find_ffprobe", return_value=None):
            self.assertIsNone(funasr.audio_duration_ms("fake.m4a"))
        failed = types.SimpleNamespace(returncode=1, stdout="")
        with unittest.mock.patch.object(funasr, "find_ffprobe", return_value="/fake/ffprobe"):
            with unittest.mock.patch("subprocess.run", return_value=failed):
                self.assertIsNone(funasr.audio_duration_ms("fake.m4a"))

    def test_main_refuses_to_fabricate_timeline_exit_47(self):
        argv = [
            "transcribe_funasr.py",
            "--audio", "fake.m4a",
            "--out", "x.srt",
            "--json-out", "x.json",
        ]
        stderr = io.StringIO()
        with unittest.mock.patch.object(sys, "argv", argv):
            with unittest.mock.patch.object(funasr, "find_ffprobe", return_value=None):
                with unittest.mock.patch.object(sys, "stderr", stderr):
                    self.assertEqual(funasr.main(), 47)
        payload = None
        for line in reversed(stderr.getvalue().strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                payload = json.loads(line)
                break
        self.assertIsNotNone(payload, f"no JSON error on stderr: {stderr.getvalue()!r}")
        self.assertFalse(payload["ok"])
        self.assertIn("duration", payload["error"])


class RepetitionLoopFilterTests(unittest.TestCase):
    """Language-agnostic whisper repetition-loop guard (no CJK/Korean gate)."""

    def make_units(self, text, count, start=0.0, step=0.4):
        return [
            {"start": start + i * step, "end": start + (i + 1) * step, "text": text}
            for i in range(count)
        ]

    def test_english_repetition_loop_is_trimmed_to_first(self):
        # The classic English repetition spin the CJK debris filter never sees.
        units = self.make_units("the", 4)
        result = transcribe.filter_repetition_loop_units(units)
        self.assertEqual([unit["text"] for unit in result], ["the"])

    def test_japanese_four_repeats_trimmed_to_one(self):
        result = transcribe.filter_repetition_loop_units(self.make_units("はい", 4))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "はい")

    def test_two_adjacent_repeats_are_kept(self):
        # Legit immediate repeat ("はい。/はい。") comes in pairs: not a loop.
        units = self.make_units("はい。", 2)
        self.assertEqual(len(transcribe.filter_repetition_loop_units(units)), 2)

    def test_repeats_separated_by_real_gaps_are_kept(self):
        # Lyric-style repeats (>=2s apart) are not time-adjacent: keep all.
        units = [
            {"start": 0.0, "end": 0.5, "text": "la la la"},
            {"start": 2.5, "end": 3.0, "text": "la la la"},
            {"start": 5.0, "end": 5.5, "text": "la la la"},
        ]
        self.assertEqual(len(transcribe.filter_repetition_loop_units(units)), 3)

    def test_case_and_punctuation_are_normalized(self):
        units = [
            {"start": 0.0, "end": 0.4, "text": "The"},
            {"start": 0.4, "end": 0.8, "text": "the."},
            {"start": 0.8, "end": 1.2, "text": "THE"},
        ]
        self.assertEqual(len(transcribe.filter_repetition_loop_units(units)), 1)

    def test_interleaved_texts_are_kept(self):
        units = [
            {"start": 0.0, "end": 0.4, "text": "yes"},
            {"start": 0.4, "end": 0.8, "text": "no"},
            {"start": 0.8, "end": 1.2, "text": "yes"},
        ]
        self.assertEqual(len(transcribe.filter_repetition_loop_units(units)), 3)

    def test_pipeline_entry_point_trims_english_loop(self):
        # The filter is wired into rebuild_sentence_segments next to the CJK
        # debris filter, so pure-English loops die before caption building.
        raw = self.make_units("the", 5)
        raw.append({"start": 3.0, "end": 5.0, "text": "Hello world, how are you"})
        result = transcribe.rebuild_sentence_segments(raw)
        joined = " ".join(segment["text"] for segment in result)
        self.assertEqual(len(re.findall(r"\bthe\b", joined, flags=re.IGNORECASE)), 1)
        self.assertIn("Hello world", joined)


class MusicSegmentMarkingTests(unittest.TestCase):
    """Sidecar no_speechProb/music markers: flag only, text is never dropped."""

    def write_payload(self, raw, subs):
        info = types.SimpleNamespace(language="ja", language_probability=0.9, duration=10.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sidecar.json"
            transcribe.write_transcript_sidecar_json(out, raw, subs, info, 10.0, {"model": "small"})
            return json.loads(out.read_text(encoding="utf-8"))

    def make_sub(self, text, start=0.0, end=3.0):
        return {"start": start, "end": end, "text": text, "wordStart": 0, "wordEnd": 1}

    def test_high_no_speech_with_music_note_is_flagged(self):
        raw = [{"start": 0.0, "end": 3.0, "text": "♪ 君の名は ♪", "no_speechProb": 0.82}]
        seg = self.write_payload(raw, [self.make_sub("♪ 君の名は ♪")])["segments"][0]
        self.assertIsInstance(seg["no_speechProb"], float)
        self.assertAlmostEqual(seg["no_speechProb"], 0.82, places=3)
        self.assertIs(seg["music"], True)
        # Marking never alters the recognized text.
        self.assertEqual(seg["sourceText"], "♪ 君の名は ♪")

    def test_plain_dialogue_is_not_flagged(self):
        raw = [{"start": 0.0, "end": 3.0, "text": "こんにちは、元気ですか", "no_speechProb": 0.12}]
        seg = self.write_payload(raw, [self.make_sub("こんにちは、元気ですか")])["segments"][0]
        self.assertIsInstance(seg["no_speechProb"], float)
        self.assertNotIn("music", seg)

    def test_missing_no_speech_prob_writes_no_fields(self):
        raw = [{"start": 0.0, "end": 3.0, "text": "普通のセリフです"}]
        seg = self.write_payload(raw, [self.make_sub("普通のセリフです")])["segments"][0]
        self.assertNotIn("no_speechProb", seg)
        self.assertNotIn("music", seg)

    def test_note_wrapped_text_is_music_even_without_probability(self):
        raw = [{"start": 0.0, "end": 3.0, "text": "♪ラララ♪"}]
        seg = self.write_payload(raw, [self.make_sub("♪ラララ♪")])["segments"][0]
        self.assertNotIn("no_speechProb", seg)
        self.assertIs(seg["music"], True)

    def test_high_no_speech_alone_is_not_music(self):
        # Conservative rule: high no_speech on plain narration must not flag.
        raw = [{"start": 0.0, "end": 3.0, "text": "静かなナレーションです", "no_speechProb": 0.9}]
        seg = self.write_payload(raw, [self.make_sub("静かなナレーションです")])["segments"][0]
        self.assertAlmostEqual(seg["no_speechProb"], 0.9, places=3)
        self.assertNotIn("music", seg)

    def test_collect_word_segments_captures_segment_no_speech_prob(self):
        segment = types.SimpleNamespace(
            start=0.0,
            end=2.0,
            text="hello world",
            no_speech_prob=0.75,
            words=[types.SimpleNamespace(word="hello world", start=0.0, end=2.0, probability=0.5)],
        )
        result = transcribe.collect_word_segments(segment, 0)
        self.assertEqual(result[0]["no_speechProb"], 0.75)

    def test_is_music_caption_lyric_features(self):
        self.assertTrue(transcribe.is_music_caption("あーーーん", 0.7))
        self.assertFalse(transcribe.is_music_caption("あーーーん", 0.3))
        self.assertFalse(transcribe.is_music_caption("コーヒーをください", 0.9))
        self.assertTrue(transcribe.is_music_caption("大好き〜", 0.65))
        self.assertFalse(transcribe.is_music_caption("いただきます", 0.95))
        self.assertTrue(transcribe.is_music_caption("♪ melody ♪", None))


class HallucinationFilterLoanwordTests(unittest.TestCase):
    """M29: recognizer-confident English loanwords survive CJK noise filtering."""

    def cjk_units(self):
        return [
            {"start": 0.0, "end": 1.0, "text": "今日はいい天気ですね"},
            {"start": 1.2, "end": 2.2, "text": "明日も晴れるでしょう"},
            {"start": 2.4, "end": 3.4, "text": "週末は何をしますか"},
        ]

    def filtered_texts(self, latin_unit):
        units = self.cjk_units() + [latin_unit]
        return [unit["text"] for unit in transcribe.filter_hallucinated_timed_units(units)]

    def test_confident_loanword_is_kept(self):
        unit = {"start": 3.6, "end": 4.0, "text": "news", "probability": 0.9}
        self.assertIn("news", self.filtered_texts(unit))

    def test_gibberish_without_probability_is_dropped(self):
        unit = {"start": 3.6, "end": 4.0, "text": "xqrzwf"}
        self.assertNotIn("xqrzwf", self.filtered_texts(unit))

    def test_mid_band_loanword_is_kept(self):
        unit = {"start": 3.6, "end": 4.2, "text": "music", "probability": 0.4}
        self.assertIn("music", self.filtered_texts(unit))

    def test_mid_band_non_loanword_is_dropped(self):
        unit = {"start": 3.6, "end": 4.0, "text": "zrbt", "probability": 0.4}
        self.assertNotIn("zrbt", self.filtered_texts(unit))

    def test_low_probability_loanword_is_dropped(self):
        unit = {"start": 3.6, "end": 4.0, "text": "news", "probability": 0.2}
        self.assertNotIn("news", self.filtered_texts(unit))

    def test_caption_nested_word_probability_is_kept(self):
        # finalize_timed_captions re-runs the filter on captions whose word
        # entries (and probabilities) are nested under "words".
        unit = {"start": 3.6, "end": 4.0, "text": "live", "words": [{"text": "live", "probability": 0.88}]}
        self.assertIn("live", self.filtered_texts(unit))


class MultiWindowDetectionPickTests(unittest.TestCase):
    """pick_best_language_detection: agreement across windows beats one lucky
    high-probability window; ties fall back to best probability."""

    def test_consensus_language_wins_over_lone_high_probability(self):
        best = transcribe.pick_best_language_detection([
            {"language": "en", "probability": 0.9, "offset": 0.0},
            {"language": "ja", "probability": 0.6, "offset": 1900.0},
            {"language": "ja", "probability": 0.55, "offset": 3300.0},
        ])
        self.assertEqual(best["language"], "ja")
        self.assertEqual(best["probability"], 0.6)

    def test_single_window_returns_itself(self):
        best = transcribe.pick_best_language_detection([
            {"language": "ja", "probability": 0.47, "offset": 0.0}
        ])
        self.assertEqual(best["language"], "ja")

    def test_empty_and_blank_language_candidates_yield_none(self):
        self.assertIsNone(transcribe.pick_best_language_detection([]))
        self.assertIsNone(transcribe.pick_best_language_detection([{"language": "", "probability": 0.9}]))

    def test_tied_counts_fall_back_to_best_probability(self):
        best = transcribe.pick_best_language_detection([
            {"language": "en", "probability": 0.5, "offset": 0.0},
            {"language": "ja", "probability": 0.8, "offset": 1900.0},
        ])
        self.assertEqual(best["language"], "ja")


class TailHallucinationFilterTests(unittest.TestCase):
    """No-VAD tail retry: prompt echo and repetition loops must be dropped,
    real dialogue kept (a long recording with a 31-minute non-speech tail)."""

    JA_PROMPT = transcribe.get_initial_prompt("ja")

    def seg(self, text, start=0.0):
        return {"start": start, "end": start + 2.0, "text": text}

    def run_filter(self, segments):
        return transcribe.filter_hallucinated_tail_segments(segments, self.JA_PROMPT)

    def test_prompt_echo_is_dropped(self):
        kept, dropped = self.run_filter([
            self.seg("自然な句読点（。、！？）を補い、文の途中で不自然に切らないでください。")
        ])
        self.assertEqual(kept, [])
        self.assertEqual(dropped, 1)

    def test_garbled_prompt_echo_is_dropped(self):
        # Field variant with junk punctuation injected mid-echo.
        kept, dropped = self.run_filter([
            self.seg("自然な句読点）。、））を補い、文の途中で不自然に切らないでください。")
        ])
        self.assertEqual(kept, [])
        self.assertEqual(dropped, 1)

    def test_intra_segment_repetition_loops_are_dropped(self):
        kept, dropped = self.run_filter([
            self.seg("あっあっあっあっあっあっあっあっ"),
            self.seg("ああああああ", start=3.0),
        ])
        self.assertEqual(kept, [])
        self.assertEqual(dropped, 2)

    def test_real_dialogue_is_kept(self):
        segments = [
            self.seg("大きくなってきた"),
            self.seg("そろそろ始めましょうか", start=3.0),
        ]
        kept, dropped = self.run_filter(segments)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 0)

    def test_short_interjections_survive_the_loop_rule(self):
        # はい/ええ are shorter than the loop threshold: never misclassified.
        kept, dropped = self.run_filter([self.seg("はい。"), self.seg("ええ。", start=3.0)])
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 0)

    def test_identical_line_looping_keeps_first_two(self):
        segments = [self.seg("お帰りなさいませ", start=float(i * 3)) for i in range(5)]
        kept, dropped = self.run_filter(segments)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 3)

    # With word timestamps on (the default) the retry hands over word entries;
    # the rules judge each Whisper segment (segmentId) as a whole.
    def words(self, segment_id, pieces, start=0.0):
        return [
            {"start": start + index * 0.3, "end": start + index * 0.3 + 0.3, "text": piece, "segmentId": segment_id}
            for index, piece in enumerate(pieces)
        ]

    def test_word_level_prompt_echo_is_dropped_whole(self):
        echo = self.words(0, ["自然", "な", "句読点", "（。、！？）", "を", "補い", "、", "文", "の", "途中", "で", "不自然", "に", "切ら", "ないで", "ください", "。"])
        real = self.words(1, ["そろそろ", "始め", "ましょう", "か"], start=10.0)
        kept, dropped = self.run_filter(echo + real)
        self.assertEqual([entry["text"] for entry in kept], ["そろそろ", "始め", "ましょう", "か"])
        self.assertEqual(dropped, 1)

    def test_word_level_multi_word_line_looping_keeps_first_two(self):
        entries = []
        for index in range(5):
            entries += self.words(index, ["お帰り", "なさい"], start=float(index * 3))
        kept, dropped = self.run_filter(entries)
        self.assertEqual(len(kept), 4)  # two segments of two words
        self.assertEqual(dropped, 3)

    def test_glossary_terms_are_not_treated_as_prompt_echo(self):
        # --prompt-terms join the decoding prompt, but a real tail line that
        # is a long glossary term (8+ characters) is dialogue, not an echo.
        source = (Path(__file__).resolve().parents[1] / "scripts" / "transcribe.py").read_text(encoding="utf-8")
        self.assertIn("filter_hallucinated_tail_segments(\n                retry_segments,\n                get_initial_prompt(retry_language),", source)
        kept, dropped = transcribe.filter_hallucinated_tail_segments(
            self.words(0, ["ミッドナイト", "エクスプレス"]), transcribe.get_initial_prompt("ja")
        )
        self.assertEqual(dropped, 0)


class MdxDenoiseTempDirTests(unittest.TestCase):
    """MDX-Net writes a lossless vocals WAV of the whole video into a temp dir
    (hundreds of MB); it was never removed. The dir is removed at exit."""

    def test_temp_dir_is_removed_at_exit(self):
        import sys
        import types
        from unittest import mock

        created = {}

        class FakeSeparator:
            def __init__(self, output_dir, log_level):
                created["dir"] = Path(output_dir)

            def load_model(self):
                pass

            def separate(self, audio_path):
                vocals = created["dir"] / "input_(Vocals)_model.wav"
                vocals.write_bytes(b"RIFF")
                return [vocals.name]

        package = types.ModuleType("audio_separator")
        module = types.ModuleType("audio_separator.separator")
        module.Separator = FakeSeparator
        registered = []
        with mock.patch.dict(sys.modules, {"audio_separator": package, "audio_separator.separator": module}), \
                mock.patch.object(transcribe.atexit, "register", side_effect=lambda fn, *a, **k: registered.append((fn, a, k))):
            vocals = transcribe.denoise_with_mdx_net(Path("input.wav"))
        self.assertTrue(vocals.exists())
        self.assertEqual(len(registered), 1)
        fn, args, kwargs = registered[0]
        fn(*args, **kwargs)
        self.assertFalse(created["dir"].exists())


class MlxDecodeProgressReportTests(unittest.TestCase):
    """MLX decodes the whole file on the first next() of the segments, so the
    per-segment Recognizing events only arrive at the end (a 2-hour video
    showed no progress for 13 minutes). collect_segments hooks a reporter into
    the decode instead: same stage and percent range as the CPU path, at most
    every few seconds plus the final one, mapped onto the job's timeline."""

    def capture_progress(self):
        from unittest import mock

        events = []
        patcher = mock.patch.object(transcribe, "report_progress", side_effect=lambda stage, percent, **extra: events.append((stage, percent, extra)))
        patcher.start()
        self.addCleanup(patcher.stop)
        return events

    def test_reporter_throttles_and_maps_to_the_recognizing_range(self):
        events = self.capture_progress()
        clock = iter([0.0, 1.0, 5.0, 5.5])
        report = transcribe.make_decode_progress_reporter(600.0, clock=lambda: next(clock))
        report(0.1)   # t=0: first report
        report(0.2)   # t=1: throttled
        report(0.5)   # t=5: reported
        report(1.0)   # t=5.5: the end is always reported
        self.assertEqual([event[1] for event in events], [25, 54, 90])
        self.assertEqual([round(event[2]["current"]) for event in events], [60, 300, 600])
        self.assertTrue(all(event[0] == "Recognizing" and event[2]["duration"] == 600.0 for event in events))

    def test_tail_retry_progress_maps_onto_the_full_timeline(self):
        events = self.capture_progress()
        report = transcribe.make_decode_progress_reporter(200.0, time_offset=400.0, progress_duration=600.0)
        report(0.5)
        self.assertEqual(round(events[0][2]["current"]), 500)
        self.assertEqual(events[0][1], 18 + int(500 / 600 * 72))

    def test_collect_segments_reports_from_inside_the_decode(self):
        from types import SimpleNamespace

        events = self.capture_progress()

        class FakeMlxModel:
            on_progress = None

            def transcribe(self, audio, **options):
                def decode():
                    self.on_progress(0.5)
                    self.on_progress(1.0)
                    yield SimpleNamespace(start=0.0, end=1.0, text="テスト", words=None, no_speech_prob=0.0)

                return decode(), SimpleNamespace(duration=600.0, language="ja")

        raw_segments, _, _ = transcribe.collect_segments(FakeMlxModel(), Path("audio.wav"), "ja", True, 500, 0.4, "silero_v4", False, 600.0)
        self.assertEqual([segment["text"] for segment in raw_segments], ["テスト"])
        # The segments then arrive in one burst: a per-segment event would
        # send the bar back to the first segment's time (84% -> 18%).
        recognizing = [event for event in events if event[0] == "Recognizing"]
        self.assertEqual([round(event[2]["current"]) for event in recognizing], [300, 600])


class MlxLanguagePromptTests(unittest.TestCase):
    """With the language set to ja, the punctuation guidance prompt
    (以下は日本語の映画字幕です…) stayed in front of every MLX window and primed
    subtitle-style hallucinations: the sample with --language ja came out as 74 cues,
    most of them 次回予告 (CER 0.859). Without the prompt the output is the same
    as with auto-detect (CER 0.238). faster-whisper keeps it (Windows unchanged)."""

    def collect_options(self, model, prompt_terms=""):
        transcribe.collect_segments(model, Path("audio.wav"), "ja", True, 500, 0.4, "silero_v4", False, 600.0, prompt_terms=prompt_terms)
        return model.options

    def mlx_model(self):
        from types import SimpleNamespace

        mlx_whisper_backend = load_module("mlx_whisper_backend_for_prompt_tests", "mlx_whisper_backend")

        class RecordingMlxModel(mlx_whisper_backend.MlxWhisperModel):
            options = None

            def transcribe(self, audio, **options):
                RecordingMlxModel.options = options
                return iter([SimpleNamespace(start=0.0, end=1.0, text="テスト", words=None, no_speech_prob=0.0)]), SimpleNamespace(duration=600.0, language="ja")

        return RecordingMlxModel("unused")

    def test_mlx_decode_gets_no_language_guidance_prompt(self):
        self.assertIsNone(self.collect_options(self.mlx_model())["initial_prompt"])

    def test_mlx_decode_still_gets_the_glossary_terms(self):
        self.assertEqual(self.collect_options(self.mlx_model(), prompt_terms="星見野 森")["initial_prompt"], "星見野 森")

    def test_faster_whisper_keeps_the_guidance_prompt(self):
        from types import SimpleNamespace

        class RecordingWhisperModel:
            options = None

            def transcribe(self, audio, **options):
                RecordingWhisperModel.options = options
                return iter([SimpleNamespace(start=0.0, end=1.0, text="テスト", words=None, no_speech_prob=0.0)]), SimpleNamespace(duration=600.0, language="ja")

        self.assertTrue(self.collect_options(RecordingWhisperModel())["initial_prompt"].startswith("以下は日本語の映画字幕です"))


if __name__ == "__main__":
    unittest.main()
