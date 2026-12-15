"""Unit tests for diarize_funasr.normalize_turns / extract_turns.

The s/ms unit is decided ONCE per batch from the furthest turn end vs the
media duration (or the >1000s fallback when no duration probe is available).
The old per-turn "end > 1000" heuristic misread a millisecond batch's
first-second turn ([200, 800]ms) as 200-800 SECONDS.
"""

import importlib.util
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "diarize_funasr.py"
SPEC = importlib.util.spec_from_file_location("diarize_funasr_module", MODULE_PATH)
diarize_funasr = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(diarize_funasr)

normalize_turns = diarize_funasr.normalize_turns
extract_turns = diarize_funasr.extract_turns


class NormalizeTurnsUnitDecisionTests(unittest.TestCase):
    def test_first_second_turn_of_a_millisecond_batch_is_not_amplified(self):
        # cam++ emits ms; the [200, 800] turn sits in the first second. The old
        # per-turn heuristic kept it at 200-800 "seconds".
        turns = normalize_turns([[200, 800, "spk0"], [5000, 9000, "spk1"]], audio_seconds=10.0)
        self.assertEqual(
            turns,
            [
                {"speaker": 0, "start": 0.2, "end": 0.8},
                {"speaker": 1, "start": 5.0, "end": 9.0},
            ],
        )

    def test_seconds_batch_within_duration_is_untouched(self):
        turns = normalize_turns([[0.2, 0.8, "spk0"], [5, 9, "spk1"]], audio_seconds=10.0)
        self.assertEqual(turns, [{"speaker": 0, "start": 0.2, "end": 0.8}, {"speaker": 1, "start": 5.0, "end": 9.0}])

    def test_long_audio_seconds_turns_are_not_misread_as_ms(self):
        # A 2-hour podcast: end=3600 exceeds the old >1000 per-turn heuristic
        # but is well inside 7200s * 1.5, so the batch stays in seconds.
        turns = normalize_turns([[0, 3600, "spk0"]], audio_seconds=7200.0)
        self.assertEqual(turns, [{"speaker": 0, "start": 0.0, "end": 3600.0}])

    def test_beyond_one_and_a_half_durations_means_milliseconds(self):
        turns = normalize_turns([[500, 4000, "spk0"]], audio_seconds=2.0)
        self.assertEqual(turns, [{"speaker": 0, "start": 0.5, "end": 4.0}])

    def test_fallback_without_duration_converts_whole_batch_when_max_end_gt_1000(self):
        turns = normalize_turns([[200, 800, "spk0"], [500000, 509000, "spk1"]])
        self.assertEqual(turns, [{"speaker": 0, "start": 0.2, "end": 0.8}, {"speaker": 1, "start": 500.0, "end": 509.0}])

    def test_fallback_without_duration_keeps_seconds_when_max_end_le_1000(self):
        turns = normalize_turns([[100, 950, "spk0"]])
        self.assertEqual(turns, [{"speaker": 0, "start": 100.0, "end": 950.0}])

    def test_mixed_boundary_turns_share_one_unit(self):
        # 999s is inside 2000s*1.5 -> seconds, even though a per-turn reading
        # of a larger sibling could have flipped it.
        turns = normalize_turns([[0.5, 999, "spk0"], [1000, 1500, "spk1"]], audio_seconds=2000.0)
        self.assertEqual(turns, [{"speaker": 0, "start": 0.5, "end": 999.0}, {"speaker": 1, "start": 1000.0, "end": 1500.0}])

    def test_dict_and_string_forms_still_parse(self):
        # One seconds batch mixing the dict and string forms: speaker ids
        # follow first appearance (spk1 first), output stays time-sorted.
        turns = normalize_turns(
            [{"text": "spk1", "start": 0.2, "end": 0.8}, "spk0 5.0 9.0"],
            audio_seconds=10.0,
        )
        self.assertEqual(turns, [{"speaker": 0, "start": 0.2, "end": 0.8}, {"speaker": 1, "start": 5.0, "end": 9.0}])

    def test_invalid_items_and_empty_ranges_are_dropped(self):
        turns = normalize_turns([[5, 5, "spk0"], ["garbage"], [0.2, 0.8, "spk0"]], audio_seconds=10.0)
        self.assertEqual(turns, [{"speaker": 0, "start": 0.2, "end": 0.8}])

    def test_extract_turns_passes_audio_seconds_through(self):
        result = {"text_list": [[200, 800, "spk0"], [5000, 9000, "spk1"]]}
        turns = extract_turns(result, 10.0)
        self.assertEqual(turns[0], {"speaker": 0, "start": 0.2, "end": 0.8})
        self.assertEqual(turns[1], {"speaker": 1, "start": 5.0, "end": 9.0})

    def test_empty_input(self):
        self.assertEqual(normalize_turns([]), [])
        self.assertEqual(normalize_turns(None), [])

    def test_probe_media_seconds_falls_back_to_stdlib_wave_when_torchaudio_unavailable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sample.wav"
            with wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\x00\x00" * 32000)  # 2.0 seconds
            with mock.patch.dict(sys.modules, {"torchaudio": None}):
                duration = diarize_funasr.probe_media_seconds(str(wav_path))
            self.assertAlmostEqual(duration, 2.0, places=3)


if __name__ == "__main__":
    unittest.main()
