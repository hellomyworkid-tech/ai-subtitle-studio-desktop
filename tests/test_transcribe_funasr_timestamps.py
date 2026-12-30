"""FunASR paraformer-zh timestamps: one entry per Chinese character or digit,
ONE per English word (sentence_postprocess merges its BPE pieces), none for
punctuation or other symbols. Consuming one per character drifted every
cue after the first English word ("iPhone" ate six timestamps).

Run: .venv/bin/python tests/test_transcribe_funasr_timestamps.py
"""

import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "transcribe_funasr_under_test", Path(__file__).resolve().parents[1] / "scripts" / "transcribe_funasr.py"
)
funasr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(funasr)


class FunAsrTimestampAlignmentTests(unittest.TestCase):
    def test_dialogue_only_splits_at_real_pauses(self):
        stamps = [[0, 200], [200, 500], [850, 1150], [1150, 1300]]
        self.assertEqual(funasr.build_cues("请进好的", stamps, 20, 1300, dialogue=True),
                         [[0, 500, "请进"], [850, 1300, "好的"]])
        self.assertEqual(len(funasr.build_cues("请进好的", stamps, 20, 1300)), 1)
        stamps[2][0] = 849
        self.assertEqual(len(funasr.build_cues("请进好的", stamps, 20, 1300, dialogue=True)), 1)

    def test_an_english_word_takes_one_timestamp(self):
        text = "我买了 iPhone 然后。还有“PPT”和3台电脑！"
        # 我 买 了 iPhone 然 后 | 还 有 PPT 和 3 台 电 脑
        tokens = ["我", "买", "了", "iPhone", "然", "后", "还", "有", "PPT", "和", "3", "台", "电", "脑"]
        timestamp = [[index * 100, index * 100 + 90] for index in range(len(tokens))]
        cues = funasr.build_cues(text, timestamp, 20, 2000)
        self.assertEqual([cue[2] for cue in cues], ["我买了 iPhone 然后。", "还有“PPT”和3台电脑！"])
        self.assertEqual(cues[0][:2], [0, 590])
        self.assertEqual(cues[1][:2], [600, 1390])
        words = funasr.build_word_entries(text, timestamp)
        self.assertEqual([word["text"] for word in words], tokens)
        self.assertEqual(words[3], {"text": "iPhone", "start": 0.3, "end": 0.39})
        self.assertEqual(words[-1], {"text": "脑", "start": 1.3, "end": 1.39})

    def test_pure_mandarin_is_unchanged(self):
        text = "今天天气很好，我们去公园吧。"
        timestamp = [[index * 200, index * 200 + 180] for index in range(12)]
        cues = funasr.build_cues(text, timestamp, 20, 3000)
        self.assertEqual(cues, [[0, 2380, "今天天气很好，我们去公园吧。"]])
        self.assertEqual(len(funasr.build_word_entries(text, timestamp)), 12)


if __name__ == "__main__":
    unittest.main()
