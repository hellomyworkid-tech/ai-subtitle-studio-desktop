import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "transcribe.py"
SPEC = importlib.util.spec_from_file_location("transcribe_module", MODULE_PATH)
transcribe = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(transcribe)


class TranscribeDecodingConfigTests(unittest.TestCase):
    def test_decoder_keeps_previous_text_conditioning(self):
        # Context conditioning is why VC's ASR resolves homophones from nearby
        # dialogue (患っていらっしゃる vs 忘れて). Regression-lock the setting.
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn("condition_on_previous_text=True", source)
        self.assertNotIn("condition_on_previous_text=False", source)


class CompactSegmentationTests(unittest.TestCase):
    def test_generic_compact_word_boundary_detection(self):
        cases = [
            ("希", "望を捨てないでください"),
            ("間接", "証拠に過ぎない"),
            ("山下控", "股与隅根人寿的資本業務提携"),
            ("控", "訴するだと?"),
            ("あな", "たは未期法律事務所の前澄と申します"),
        ]
        for left, right in cases:
            with self.subTest(left=left, right=right):
                self.assertTrue(transcribe.is_compact_prefix_fragment_for_next(left, right))

    def test_cross_segment_prefix_moves_to_next_timing(self):
        captions = [
            {"start": 335.56, "end": 335.84, "text": "控", "wordStart": 0, "wordEnd": 1},
            {"start": 374.98, "end": 375.72, "text": "訴するだと?", "wordStart": 1, "wordEnd": 2},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertEqual(len(result), 1)
        self.assertIn("控訴", result[0]["text"])
        self.assertGreater(result[0]["start"], 373.8)
        self.assertLess(result[0]["start"], result[0]["end"])
        self.assertIsNone(result[0]["wordStart"])
        self.assertIsNone(result[0]["wordEnd"])

    def test_leading_suffix_moves_to_previous_without_stale_word_alignment(self):
        captions = [
            {"start": 0.0, "end": 1.4, "text": "あなたも望遠鏡を忘れないでくだ", "wordStart": 0, "wordEnd": 1},
            {"start": 1.45, "end": 4.8, "text": "さいもうこんな駆け出しじゃ手寄りないでしょうけど", "wordStart": 1, "wordEnd": 2},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertGreaterEqual(len(result), 2)
        self.assertIn("ください", result[0]["text"])
        self.assertIsNone(result[0]["wordStart"])
        self.assertIsNone(result[0]["wordEnd"])

    def test_generic_ideograph_boundary_merges_close_caption(self):
        captions = [
            {"start": 0.0, "end": 1.4, "text": "山下控"},
            {"start": 1.44, "end": 3.2, "text": "股与隅根人寿的星空観測会の報告を"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertEqual(len(result), 1)
        self.assertIn("山下控股", result[0]["text"])

    def test_distant_standalone_short_words_are_not_force_merged(self):
        captions = [
            {"start": 0.0, "end": 0.9, "text": "今日"},
            {"start": 3.2, "end": 5.0, "text": "学校に行く"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "今日")
        self.assertEqual(result[1]["text"], "学校に行く")

    def test_standalone_compact_response_is_not_merged_across_gap(self):
        captions = [
            {"start": 0.0, "end": 0.45, "text": "はい"},
            {"start": 2.2, "end": 3.6, "text": "お願いします"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "はい")


    def test_close_dangling_japanese_phrase_boundaries_are_merged(self):
        cases = [
            ("\u8a3c\u62e0\u3068", "\u8a00\u3048\u308b\u3082\u306e\u306f\u3069\u308c\u3082\u72b6\u6cc1\u8a3c\u62e0"),
            ("\u3053\u3046\u3044\u3046", "\u661f\u306e\u4e0b\u306b\u751f\u307e\u308c\u3066\u3093\u3067\u3059\u3088"),
            ("\u8cc7\u672c\u696d\u52d9\u63d0\u643a\u306e", "\u5831\u544a\u3092\u3044\u305f\u3057\u307e\u3059"),
            ("\u8cc7\u7523\u904b\u7528\u53ce\u76ca\u306b\u3064\u3044", "\u3066\u3067\u3059\u304c"),
        ]
        for left, right in cases:
            with self.subTest(left=left, right=right):
                captions = [
                    {"start": 0.0, "end": 1.0, "text": left},
                    {"start": 1.2, "end": 3.0, "text": right},
                ]

                result = transcribe.finalize_timed_captions(captions)

                self.assertEqual(len(result), 1)
                self.assertIn(left, result[0]["text"])
                self.assertIn(right, result[0]["text"])

    def test_distant_internal_tail_keeps_kill_phrase_together(self):
        captions = [
            {"start": 23.8, "end": 24.54, "text": "\u306f\u3044!\u6bba"},
            {"start": 35.88, "end": 38.70, "text": "\u3057\u3066\u3084\u308b\u6bce\u65e5\u306e\u3088\u3046\u306b\u7f75\u3089\u308c\u3066"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertGreaterEqual(len(result), 2)
        self.assertIn("\u6bba\u3057\u3066\u3084\u308b", result[0]["text"])
        self.assertIn("\u6bce\u65e5", result[1]["text"])

    def test_strong_suffix_can_recover_large_timestamp_drift(self):
        self.assertTrue(
            transcribe.should_allow_distant_leading_compact_prefix_move(
                "\u304a\u3044\u304a\u3044\u3001\u5927",
                "\u4e08\u592b\u304b",
                70.0,
            )
        )

    def test_large_drift_suffix_retimes_to_the_later_speech(self):
        captions = [
            {"start": 74.87, "end": 76.59, "text": "\u304a\u3044\u304a\u3044\u3001\u5927"},
            {"start": 145.32, "end": 146.95, "text": "\u4e08\u592b\u304b\u5e2d\u3092\u8b72\u3063\u3066"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        recovered = [item for item in result if "\u5927\u4e08\u592b\u304b" in item["text"]]
        self.assertTrue(recovered)
        self.assertGreater(recovered[0]["start"], 144.0)
        self.assertFalse(
            transcribe.should_allow_distant_leading_compact_prefix_move(
                "\u4eca\u65e5",
                "\u5b66\u6821",
                70.0,
            )
        )


class LatinSegmentationTests(unittest.TestCase):
    """Behavior locks for the Latin-script (English) timed-caption path.

    Recorded from current rebuild_sentence_segments_word_timed /
    finalize_timed_captions behaviour — change the code only with an explicit
    decision to change these outputs.
    """

    def test_english_sentences_split_on_terminal_punctuation(self):
        units = [
            {"start": 0.0, "end": 0.4, "text": "This"}, {"start": 0.4, "end": 0.7, "text": "is"},
            {"start": 0.7, "end": 1.0, "text": "the"}, {"start": 1.0, "end": 1.4, "text": "first"},
            {"start": 1.4, "end": 2.0, "text": "sentence."},
            {"start": 2.4, "end": 2.8, "text": "And"}, {"start": 2.8, "end": 3.1, "text": "here"},
            {"start": 3.1, "end": 3.4, "text": "comes"}, {"start": 3.4, "end": 3.7, "text": "the"},
            {"start": 3.7, "end": 4.4, "text": "second"}, {"start": 4.4, "end": 5.0, "text": "one."},
        ]

        result = transcribe.rebuild_sentence_segments_word_timed(units)

        self.assertEqual(len(result), 2)
        self.assertTrue(result[0]["text"].endswith("sentence."))
        self.assertTrue(result[1]["text"].startswith("And"))
        self.assertTrue(result[1]["text"].endswith("one."))
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["end"], 2.0)
        self.assertEqual(result[1]["start"], 2.4)

    def test_english_long_pause_becomes_caption_boundary(self):
        # 3.0s of silence with no punctuation: the pause is the boundary and
        # word timings on both sides are left as recognized.
        units = [
            {"start": 0.0, "end": 0.4, "text": "We"}, {"start": 0.4, "end": 0.7, "text": "were"},
            {"start": 0.7, "end": 1.1, "text": "talking"}, {"start": 1.1, "end": 1.4, "text": "about"},
            {"start": 1.4, "end": 1.7, "text": "the"}, {"start": 1.7, "end": 2.2, "text": "budget"},
            {"start": 5.2, "end": 5.6, "text": "Then"}, {"start": 5.6, "end": 5.9, "text": "she"},
            {"start": 5.9, "end": 6.4, "text": "left"}, {"start": 6.4, "end": 6.8, "text": "the"},
            {"start": 6.8, "end": 7.4, "text": "room"}, {"start": 7.4, "end": 8.0, "text": "quietly"},
        ]

        result = transcribe.rebuild_sentence_segments_word_timed(units)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "We were talking about the budget")
        self.assertEqual(result[1]["text"], "Then she left the room quietly")
        # The pause itself is preserved, not smoothed over.
        self.assertEqual(result[0]["end"], 2.2)
        self.assertEqual(result[1]["start"], 5.2)

    def test_english_unpunctuated_long_run_is_force_split(self):
        words = (
            "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod "
            "tempor incididunt ut labore et dolore magna aliqua enim ad minim veniam quis nostrud"
        ).split()
        units = []
        cursor = 0.0
        for word in words:
            units.append({"start": cursor, "end": cursor + 0.45, "text": word})
            cursor += 0.5

        result = transcribe.rebuild_sentence_segments_word_timed(units)

        self.assertGreaterEqual(len(result), 2)
        # Every word survives exactly once, in order.
        rebuilt = " ".join(caption["text"] for caption in result)
        self.assertEqual(rebuilt.split(), words)
        for caption in result:
            self.assertLessEqual(caption["end"] - caption["start"], 8.0)

    def test_english_caption_times_are_monotonic(self):
        units = [
            {"start": 0.0, "end": 0.5, "text": "First"}, {"start": 0.45, "end": 0.9, "text": "words"},
            {"start": 0.9, "end": 1.3, "text": "flow"}, {"start": 1.25, "end": 1.7, "text": "smoothly."},
            {"start": 2.5, "end": 2.9, "text": "Second"}, {"start": 2.9, "end": 3.3, "text": "line"},
            {"start": 3.3, "end": 3.6, "text": "stays"}, {"start": 3.6, "end": 4.1, "text": "ordered."},
        ]

        result = transcribe.rebuild_sentence_segments_word_timed(units)

        self.assertEqual(len(result), 2)
        previous_end = 0.0
        for caption in result:
            self.assertGreaterEqual(caption["start"], previous_end)
            self.assertGreater(caption["end"], caption["start"])
            previous_end = caption["end"]

    def test_finalize_keeps_welformed_english_captions_untouched(self):
        # Latin captions must pass through the CJK-oriented repair passes in
        # finalize_timed_captions without being merged, moved, or retimed.
        captions = [
            {"start": 0.0, "end": 2.2, "text": "We were talking about the budget"},
            {"start": 5.2, "end": 8.0, "text": "Then she left the room quietly"},
        ]

        result = transcribe.finalize_timed_captions(captions)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "We were talking about the budget")
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["end"], 2.2)
        self.assertEqual(result[1]["text"], "Then she left the room quietly")
        self.assertEqual(result[1]["start"], 5.2)
        self.assertEqual(result[1]["end"], 8.0)


if __name__ == "__main__":
    unittest.main()
