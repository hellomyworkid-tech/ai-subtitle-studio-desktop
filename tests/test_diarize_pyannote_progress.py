"""Progress of a pyannote run (diarize_pyannote.make_progress_hook).

pyannote ran for minutes on long videos while the app only showed
「说话人分离收尾中…」. Its pipeline reports progress through a hook:
hook(step_name, artifact, file=None, total=None, completed=None), called
repeatedly with completed/total during segmentation and embeddings and once
per finished step. The script turns that into diarization-progress lines on
stderr: one overall percent per whole-percent step, never going back.

torch / pyannote.audio / soundfile are faked through sys.modules, so these
tests run without the heavy dependencies.
"""

import importlib.util
import io
import json
import os
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "diarize_pyannote.py"
SPEC = importlib.util.spec_from_file_location("diarize_pyannote_progress_module", MODULE_PATH)
diarize_pyannote = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(diarize_pyannote)


def run_hook(calls):
    events = []
    hook = diarize_pyannote.make_progress_hook(events.append)
    for args, kwargs in calls:
        hook(*args, **kwargs)
    return events


# What pyannote 3.4.0's SpeakerDiarization.apply calls, in order.
PIPELINE_CALLS = (
    [(("segmentation", None), {"completed": 0, "total": 40})]
    + [(("segmentation", None), {"completed": c, "total": 40}) for c in range(32, 64, 32)]
    + [(("segmentation", "segmentations"), {})]
    + [(("speaker_counting", "count"), {})]
    + [(("embeddings", None), {"total": 200, "completed": 0})]
    + [(("embeddings", "batch"), {"total": 200, "completed": i}) for i in range(1, 201)]
    + [(("embeddings", "embeddings"), {})]
    + [(("discrete_diarization", "diarization"), {})]
)


class ProgressHookTests(unittest.TestCase):
    def test_a_whole_run_reports_rising_percentages_up_to_100(self):
        events = run_hook(PIPELINE_CALLS)
        percents = [event["percent"] for event in events]
        self.assertEqual(percents, sorted(percents), "never goes back")
        self.assertEqual(len(percents), len(set(percents)), "one line per percent")
        self.assertEqual(percents[0], 0)
        self.assertEqual(percents[-1], 100)
        self.assertLessEqual(len(events), 101)
        for event in events:
            self.assertEqual(event["event"], "diarization-progress")

    def test_each_line_names_its_stage_and_counts(self):
        events = run_hook(PIPELINE_CALLS)
        stages = [event["stage"] for event in events]
        self.assertEqual(stages[0], "segmentation")
        self.assertIn("embeddings", stages)
        self.assertEqual(stages[-1], "clustering")
        middle = next(event for event in events if event["stage"] == "embeddings" and 90 <= event.get("completed", 0) <= 110)
        self.assertEqual(middle["total"], 200)
        segmentation_end = max(event["percent"] for event in events if event["stage"] == "segmentation")
        self.assertLess(segmentation_end, middle["percent"])
        self.assertLess(middle["percent"], 100)

    def test_completed_past_total_is_clamped(self):
        # pyannote's inference reports completed=c+batch_size, past the total
        # on the last batch.
        events = run_hook([(("segmentation", None), {"completed": 96, "total": 40})])
        self.assertEqual(len(events), 1)
        self.assertLessEqual(events[0]["percent"], 100)
        self.assertEqual(events[0]["completed"], 40)

    def test_unknown_steps_report_nothing(self):
        self.assertEqual(run_hook([(("something_new", "x"), {})]), [])


class _FakeArray:
    @property
    def T(self):
        return self


class _FakeTurn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeDiarization:
    def itertracks(self, yield_label=True):
        yield _FakeTurn(0.0, 1.5), None, "SPEAKER_00"


class _HookCallingPipeline:
    def __init__(self):
        self.hooks = []

    def to(self, device):
        pass

    def __call__(self, inputs, **kwargs):
        hook = kwargs.get("hook")
        self.hooks.append(hook)
        for args, call_kwargs in PIPELINE_CALLS:
            hook(*args, **call_kwargs)
        return _FakeDiarization()


class MainReportsProgressTests(unittest.TestCase):
    def test_main_hands_the_pipeline_a_hook_and_progress_reaches_stderr(self):
        pipeline = _HookCallingPipeline()
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        fake_torch.device = lambda name: name
        fake_torch.from_numpy = lambda array: "waveform"
        fake_pyannote_audio = types.ModuleType("pyannote.audio")
        fake_pyannote_audio.Pipeline = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: pipeline)
        fake_soundfile = types.ModuleType("soundfile")
        fake_soundfile.read = lambda *args, **kwargs: (_FakeArray(), 16000)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "pyannote": types.ModuleType("pyannote"), "pyannote.audio": fake_pyannote_audio, "soundfile": fake_soundfile},
        ), mock.patch.object(sys, "argv", ["diarize_pyannote.py", "--audio", "fake.wav", "--device", "cpu"]), mock.patch.dict(
            os.environ, {"HF_TOKEN": "hf_test_token"}
        ):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = diarize_pyannote.main()
        self.assertEqual(code, 0)
        self.assertTrue(callable(pipeline.hooks[0]))
        lines = [json.loads(line) for line in stderr.getvalue().splitlines() if line.strip()]
        self.assertTrue(lines)
        self.assertTrue(all(line["event"] == "diarization-progress" for line in lines))
        self.assertTrue(all("ok" not in line for line in lines), "progress must never look like a result line")
        self.assertEqual(lines[-1]["percent"], 100)
        self.assertTrue(json.loads(stdout.getvalue().strip().splitlines()[-1])["ok"])


if __name__ == "__main__":
    unittest.main()
