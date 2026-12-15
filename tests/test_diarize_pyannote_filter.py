import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "diarize_pyannote.py"
SPEC = importlib.util.spec_from_file_location("diarize_pyannote_module", MODULE_PATH)
diarize_pyannote = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(diarize_pyannote)

filter_fragment_turns = diarize_pyannote.filter_fragment_turns


def turn(speaker, start, end):
    return {"speaker": speaker, "start": float(start), "end": float(end)}


class FilterFragmentTurnsTests(unittest.TestCase):
    def test_normal_turns_pass_through_untouched(self):
        turns = [turn(0, 0, 2), turn(1, 2, 5), turn(0, 5.5, 9)]
        result = filter_fragment_turns(turns)
        self.assertEqual(result, turns)
        # New objects, not aliases of the input entries.
        self.assertIsNot(result[0], turns[0])

    def test_fragment_merges_backward_into_same_speaker_turn(self):
        result = filter_fragment_turns([turn(0, 0, 5), turn(0, 5.1, 5.25), turn(1, 5.4, 8)])
        self.assertEqual(result, [turn(0, 0, 5.25), turn(1, 5.4, 8)])

    def test_fragment_merges_forward_into_same_speaker_turn(self):
        result = filter_fragment_turns([turn(1, 0, 0.2), turn(1, 0.4, 3), turn(0, 3.5, 6)])
        self.assertEqual(result, [turn(1, 0, 3), turn(0, 3.5, 6)])

    def test_fragment_between_two_same_speaker_turns_bridges_them(self):
        result = filter_fragment_turns([turn(0, 0, 5), turn(0, 5.1, 5.2), turn(0, 5.3, 8)])
        # Backward merge absorbs the fragment; the following same-speaker turn
        # stays its own entry (turns are not re-merged beyond fragments).
        self.assertEqual(result, [turn(0, 0, 5.2), turn(0, 5.3, 8)])

    def test_isolated_fragment_is_dropped(self):
        result = filter_fragment_turns([turn(0, 0, 5), turn(1, 5.2, 5.35), turn(0, 6, 9)])
        self.assertEqual(result, [turn(0, 0, 5), turn(0, 6, 9)])

    def test_fragment_next_to_different_speaker_only_is_dropped(self):
        # Gap to the next turn is small, but the speaker differs -> no merge.
        result = filter_fragment_turns([turn(0, 0, 0.2), turn(1, 0.3, 4)])
        self.assertEqual(result, [turn(1, 0.3, 4)])

    def test_consecutive_fragments_chain(self):
        result = filter_fragment_turns([turn(0, 0, 5), turn(0, 5.05, 5.15), turn(0, 5.2, 5.28), turn(1, 6, 9)])
        self.assertEqual(result, [turn(0, 0, 5.28), turn(1, 6, 9)])

    def test_output_stays_sorted_and_non_overlapping(self):
        messy = [
            turn(0, 0, 1.0),
            turn(1, 1.0, 1.1),   # isolated -> dropped
            turn(0, 1.4, 1.55),  # fragment, forward-merge into next speaker-0
            turn(0, 1.7, 4.0),
            turn(2, 4.0, 4.15),  # isolated -> dropped
            turn(1, 4.5, 8.0),
        ]
        result = filter_fragment_turns(messy)
        self.assertEqual(result, [turn(0, 0, 1.0), turn(0, 1.4, 4.0), turn(1, 4.5, 8.0)])
        for earlier, later in zip(result, result[1:]):
            self.assertLessEqual(earlier["start"], later["start"])
            self.assertLessEqual(earlier["end"], later["start"] + 1e-9)

    def test_overlapping_speakers_never_invert_a_turn(self):
        # pyannote reports overlapped speech: B talks over A's long turn. B's
        # fragment cannot extend B's next turn without overlapping A, and the
        # clamp used to push that turn's start past its own end (5.0 > 4.0).
        result = filter_fragment_turns([turn(0, 0, 5), turn(1, 2.0, 2.2), turn(1, 2.3, 4.0), turn(0, 6, 8)])
        self.assertEqual(result, [turn(0, 0, 5), turn(1, 2.3, 4.0), turn(0, 6, 8)])
        for entry in result:
            self.assertLess(entry["start"], entry["end"])

    def test_input_is_not_mutated(self):
        turns = [turn(0, 0, 5), turn(0, 5.1, 5.25), turn(1, 0, 0.1)]
        snapshot = [dict(entry) for entry in turns]
        filter_fragment_turns(turns)
        self.assertEqual(turns, snapshot)

    def test_empty_input(self):
        self.assertEqual(filter_fragment_turns([]), [])


if __name__ == "__main__":
    unittest.main()
