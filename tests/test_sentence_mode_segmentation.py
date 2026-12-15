"""Sentence mode for the built-in engine (transcribe.py --segmentation sentence).

Whisper's own segments become the cues (XXL --sentence shape): split at
sentence-final punctuation and long pauses, kept under the XXL width, never
cut inside a segment unless it is over the width; tiny unpunctuated shards
join their neighbour like the server's XXL seam cleanup. The sidecar is
flagged sentenceMode so the server runs the sentence-mode pipeline.

Run: .venv/bin/python tests/test_sentence_mode_segmentation.py
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def load_module(alias: str, file_stem: str):
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS_DIR / f"{file_stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transcribe = load_module("transcribe_sentence_mode_under_test", "transcribe")


def words(segment_id: int, start: float, pieces: list[str], step: float = 0.2) -> list[dict]:
    out = []
    cursor = start
    for piece in pieces:
        out.append({"start": cursor, "end": cursor + step, "text": piece, "probability": 0.9, "segmentId": segment_id})
        cursor += step
    return out


def texts(captions: list[dict]) -> list[str]:
    return [caption["text"] for caption in captions]


class SentenceModeTests(unittest.TestCase):
    def test_whisper_segments_become_cues_and_are_never_cut_inside(self):
        raw = (
            words(0, 0.0, ["彼", "は", "見た目", "は", "60", "代", "だが"])
            + words(1, 1.6, ["デザイン", "の教室", "に", "通って", "おり"])
            + words(2, 3.0, ["しかも", "ノート", "の", "力", "の", "入り", "具合", "から"])
        )
        captions = transcribe.rebuild_sentence_segments_whisper(raw)
        self.assertEqual(texts(captions), ["彼は見た目は60代だが", "デザインの教室に通っており", "しかもノートの力の入り具合から"])

    def test_sentence_final_punctuation_and_long_pauses_start_a_new_cue(self):
        raw = (
            words(0, 0.0, ["中国", "の", "方", "ですか?", "在", "日本?"])
            # Same Whisper segment, but a 3.5 s pause inside it.
            + words(1, 5.0, ["老人", "優先"])
            + [{"start": 8.6, "end": 9.0, "text": "日本人", "probability": 0.9, "segmentId": 1}]
        )
        captions = transcribe.rebuild_sentence_segments_whisper(raw)
        self.assertEqual(texts(captions), ["中国の方ですか?", "在日本?", "老人優先", "日本人"])

    def test_a_long_sentence_stays_whole_for_the_display_split(self):
        # An overlong sentence from windowed decoding: splitting it here
        # could cut a word; the server's readability split cuts it for
        # display after correction, with punctuation and bad-cut guards.
        pieces = ["夜", "の", "観測", "会", "で", "周り", "の", "人", "に", "光", "を", "向け", "ない", "の", "が",
                  "基本", "の", "ルール", "で", "あり", "マナー", "だ", "と", "考え", "ません", "か?"]
        captions = transcribe.rebuild_sentence_segments_whisper(words(0, 0.0, pieces))
        self.assertEqual(texts(captions), ["".join(pieces)])

    def test_runaway_segment_over_the_safety_cap_is_split(self):
        # A failed decode that ran on for many characters without punctuation or pause.
        pieces = ["夜", "の", "観測", "会", "で", "周り", "の", "人", "に", "光", "を", "向け", "ない", "の", "が",
                  "基本", "の", "ルール", "で", "あり", "マナー", "だ", "と", "思う", "けど", "最近", "は", "会場", "で",
                  "始まる", "前", "に", "注意", "を", "聞かない", "参加者", "が", "少し", "増えて", "いる", "よう", "に", "思う"]
        captions = transcribe.rebuild_sentence_segments_whisper(words(0, 0.0, pieces))
        self.assertGreater(len(captions), 1)
        self.assertEqual("".join(texts(captions)), "".join(pieces))
        for caption in captions:
            self.assertLessEqual(len(caption["text"]), transcribe.SENTENCE_MODE_COMPACT_MAX_WIDTH)

    def test_tiny_contiguous_shards_join_their_neighbour(self):
        raw = (
            words(0, 0.0, ["思い", "ます"])  # no punctuation, contiguous with the next segment
            + words(1, 0.4, ["です", "から"])
            + words(2, 2.0, ["はい"])         # standalone reply after a pause stays alone
            + words(3, 2.2, ["どうぞ"])       # interjection: never merged
            + words(4, 3.0, ["そう", "ですか?"])
            + words(5, 3.4, ["ええ"])         # previous ends with ? -> stays alone
        )
        captions = transcribe.rebuild_sentence_segments_whisper(raw)
        self.assertEqual(texts(captions), ["思いますですから", "はい", "どうぞ", "そうですか?", "ええ"])

    def test_sentence_mode_sidecar_is_flagged_for_the_server(self):
        raw = words(0, 0.0, ["日本人", "です"])
        captions = transcribe.rebuild_sentence_segments_whisper(raw)
        info = SimpleNamespace(language="ja", language_probability=0.98)
        with tempfile.TemporaryDirectory() as tmp:
            sentence_path = Path(tmp) / "sentence.segments.json"
            transcribe.write_transcript_sidecar_json(sentence_path, raw, captions, info, 1.0, {"segmentation": "sentence", "backend": "mlx"})
            sentence = json.loads(sentence_path.read_text(encoding="utf-8"))
            word_timed_path = Path(tmp) / "word-timed.segments.json"
            transcribe.write_transcript_sidecar_json(word_timed_path, raw, captions, info, 1.0, {"segmentation": "word-timed", "backend": "mlx"})
            word_timed = json.loads(word_timed_path.read_text(encoding="utf-8"))
        self.assertIs(sentence["sentenceMode"], True)
        self.assertEqual(sentence["engine"], "whisper-mlx-sentence")
        self.assertEqual(len(sentence["words"]), 2)
        self.assertNotIn("sentenceMode", word_timed)


if __name__ == "__main__":
    unittest.main()
