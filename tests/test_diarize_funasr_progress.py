"""Progress of a cam++ run (diarize_funasr.attach_progress).

ModelScope's speaker-diarization pipeline has no progress hook. It runs VAD
(preprocess), cuts the speech into chunks (chunk), embeds each chunk with one
sv_pipeline call (forward) and clusters (clustering). attach_progress wraps
those on the pipeline instance and reports diarization-progress lines, the
same contract as diarize_pyannote.py: one overall percent per whole-percent
step, never going back within a run; reset() starts a new run (the oracle
retry).

modelscope is faked through sys.modules, so these tests need no FunASR venv.
"""

import importlib.util
import io
import json
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "diarize_funasr.py"
SPEC = importlib.util.spec_from_file_location("diarize_funasr_progress_module", MODULE_PATH)
diarize_funasr = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(diarize_funasr)


class FakeCamPipeline:
    """Shaped like modelscope's SegmentationClusteringPipeline: __call__ runs
    the steps through instance attributes, as the real one does."""

    def __init__(self, chunks=120, speakers=("spk0", "spk1")):
        self.chunks = chunks
        self.speakers = speakers
        self.sv_calls = 0
        self.sv_pipeline = self._embed

    def _embed(self, inputs, output_emb=True):
        self.sv_calls += 1
        return {"embs": "emb"}

    def preprocess(self, audio):
        return [[0.0, 60.0, "speech"]]

    def chunk(self, vad_segments):
        return [[i * 0.75, i * 0.75 + 1.5, "data"] for i in range(self.chunks)]

    def forward(self, segments):
        return [self.sv_pipeline([segment[2]], output_emb=True) for segment in segments]

    def clustering(self, embeddings):
        return [0] * len(embeddings)

    def postprocess(self, segments, labels):
        self.postprocessed = True
        return [[0.0, 1.0, self.speakers[0]], [1.2, 2.0, self.speakers[-1]]]

    def __call__(self, audio, **params):
        segments = self.chunk(self.preprocess(audio))
        labels = self.clustering(self.forward(segments))
        return {"text": self.postprocess(segments, labels)}


def run_with_progress(pipeline, runs=1):
    events = []
    reporter = diarize_funasr.attach_progress(pipeline, events.append)
    for index in range(runs):
        if index:
            reporter.reset()
        pipeline("audio.wav")
    return events


class AttachProgressTests(unittest.TestCase):
    def test_a_run_reports_rising_percentages_through_every_step(self):
        events = run_with_progress(FakeCamPipeline())
        percents = [event["percent"] for event in events]
        self.assertEqual(percents, sorted(percents))
        self.assertEqual(len(percents), len(set(percents)))
        self.assertEqual(percents[0], 0)
        self.assertEqual(percents[-1], 100)
        stages = [event["stage"] for event in events]
        self.assertEqual(stages[0], "vad")
        self.assertIn("embeddings", stages)
        self.assertEqual(stages[-1], "clustering")
        self.assertTrue(all(event["event"] == "diarization-progress" for event in events))
        middle = next(event for event in events if event["stage"] == "embeddings" and 55 <= event.get("completed", 0) <= 65)
        self.assertEqual(middle["total"], 120)
        # 100 only once the labels are merged into turns (postprocess), not
        # right after clustering.
        clustering = [event["percent"] for event in events if event["stage"] == "clustering"]
        self.assertEqual(len(clustering), 2)
        self.assertLess(clustering[0], 100)

    def test_the_pipeline_still_works_the_same(self):
        pipeline = FakeCamPipeline()
        run_with_progress(pipeline)
        self.assertEqual(pipeline.sv_calls, 120, "every chunk embedded once, by the real embedder")
        self.assertEqual(pipeline("audio.wav")["text"][1][2], "spk1")

    def test_reset_starts_the_retry_from_zero(self):
        events = run_with_progress(FakeCamPipeline(), runs=2)
        hundreds = [index for index, event in enumerate(events) if event["percent"] == 100]
        self.assertEqual(len(hundreds), 2)
        self.assertEqual(events[hundreds[0] + 1]["percent"], 0, "the retry restarts at 0")

    def test_a_pipeline_without_the_expected_steps_is_left_alone(self):
        class Other:
            def __call__(self, audio, **params):
                return {"text": []}

        events = []
        diarize_funasr.attach_progress(Other(), events.append)
        self.assertEqual(Other()("audio.wav"), {"text": []})
        self.assertEqual(events, [])


class MainReportsProgressTests(unittest.TestCase):
    def test_main_reports_progress_on_stderr_and_keeps_the_result(self):
        pipeline = FakeCamPipeline()
        fake_modelscope = types.ModuleType("modelscope")
        fake_pipelines = types.ModuleType("modelscope.pipelines")
        fake_pipelines.pipeline = lambda *args, **kwargs: pipeline
        fake_utils = types.ModuleType("modelscope.utils")
        fake_constant = types.ModuleType("modelscope.utils.constant")
        fake_constant.Tasks = types.SimpleNamespace(speaker_diarization="speaker-diarization")
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(
            sys.modules,
            {
                "modelscope": fake_modelscope,
                "modelscope.pipelines": fake_pipelines,
                "modelscope.utils": fake_utils,
                "modelscope.utils.constant": fake_constant,
            },
        ), mock.patch.object(sys, "argv", ["diarize_funasr.py", "--audio", "fake.wav", "--max-speakers", "6"]), mock.patch.object(
            diarize_funasr, "probe_media_seconds", lambda path: 60.0
        ):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = diarize_funasr.main()
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in stderr.getvalue().splitlines() if line.startswith("{")]
        self.assertTrue(lines)
        self.assertTrue(all(line["event"] == "diarization-progress" and "ok" not in line for line in lines))
        self.assertEqual(lines[-1]["percent"], 100)
        result = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertTrue(result["ok"])
        self.assertEqual(result["speakerCount"], 2)


if __name__ == "__main__":
    unittest.main()
