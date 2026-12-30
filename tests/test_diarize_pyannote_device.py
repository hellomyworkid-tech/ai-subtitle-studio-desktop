"""Unit tests for diarize_pyannote.py's CUDA→CPU fallback (move_pipeline_to_device
and the main() wiring behind it): pipeline.to(cuda) can fail even when
torch.cuda.is_available() is true — RTX 50 (Blackwell, sm_120) cards with
cu121 wheels raise "no kernel image is available for execution on the device".
The run must warn machine-readably (asr-warning, no ok:false) and continue on
CPU, reporting deviceUsed:"cpu" in the final stdout JSON.

All torch/pyannote/soundfile imports are faked through sys.modules, so these
tests run without any of the heavy dependencies installed.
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
SPEC = importlib.util.spec_from_file_location("diarize_pyannote_module", MODULE_PATH)
diarize_pyannote = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(diarize_pyannote)

move_pipeline_to_device = diarize_pyannote.move_pipeline_to_device

NO_KERNEL_IMAGE = "CUDA error: no kernel image is available for execution on the device"


class FakeTorch:
    """Minimal stand-in for the torch module (only what the script touches)."""

    def __init__(self, cuda_available=True, mps_available=False):
        self.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
        self.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps_available))

    @staticmethod
    def device(name):
        return name


class FakePipeline:
    def __init__(self, fail_on=None):
        self.moves = []
        self.fail_on = fail_on

    def to(self, device):
        self.moves.append(device)
        if self.fail_on is not None and device == self.fail_on:
            raise RuntimeError(NO_KERNEL_IMAGE)


class MovePipelineToDeviceTests(unittest.TestCase):
    def test_cuda_move_succeeds(self):
        pipeline = FakePipeline()
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            used = move_pipeline_to_device(pipeline, FakeTorch(), "cuda")
        self.assertEqual(used, "cuda")
        self.assertEqual(pipeline.moves, ["cuda"])
        self.assertEqual(stderr.getvalue(), "")

    def test_cuda_move_failure_falls_back_to_cpu_with_machine_warning(self):
        pipeline = FakePipeline(fail_on="cuda")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            used = move_pipeline_to_device(pipeline, FakeTorch(), "cuda")
        self.assertEqual(used, "cpu")
        self.assertEqual(pipeline.moves, ["cuda", "cpu"])
        warning = json.loads(stderr.getvalue().strip())
        self.assertEqual(warning["event"], "asr-warning")
        self.assertEqual(warning["code"], "pyannote-cuda-fallback-cpu")
        # ok:false would read as a terminal process error to the caller.
        self.assertNotIn("ok", warning)
        self.assertIn("no kernel image", warning["message"])

    def test_cuda_unavailable_stays_on_cpu_silently(self):
        pipeline = FakePipeline()
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            used = move_pipeline_to_device(pipeline, FakeTorch(cuda_available=False), "cuda")
        self.assertEqual(used, "cpu")
        self.assertEqual(pipeline.moves, [])
        self.assertEqual(stderr.getvalue(), "")

    def test_cpu_request_never_touches_cuda(self):
        pipeline = FakePipeline()
        used = move_pipeline_to_device(pipeline, FakeTorch(), "cpu")
        self.assertEqual(used, "cpu")
        self.assertEqual(pipeline.moves, [])


class AppleGpuTests(unittest.TestCase):
    """Apple Silicon runs pyannote on its GPU through MPS."""

    def test_mps_move_succeeds(self):
        pipeline = FakePipeline()
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            used = move_pipeline_to_device(pipeline, FakeTorch(cuda_available=False, mps_available=True), "mps")
        self.assertEqual(used, "mps")
        self.assertEqual(pipeline.moves, ["mps"])
        self.assertEqual(stderr.getvalue(), "")

    def test_mps_move_failure_falls_back_to_cpu_with_machine_warning(self):
        pipeline = FakePipeline(fail_on="mps")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            used = move_pipeline_to_device(pipeline, FakeTorch(cuda_available=False, mps_available=True), "mps")
        self.assertEqual(used, "cpu")
        self.assertEqual(pipeline.moves, ["mps", "cpu"])
        warning = json.loads(stderr.getvalue().strip())
        self.assertEqual(warning["code"], "pyannote-mps-fallback-cpu")
        self.assertNotIn("ok", warning)

    def test_mps_unavailable_stays_on_cpu_silently(self):
        pipeline = FakePipeline()
        used = move_pipeline_to_device(pipeline, FakeTorch(cuda_available=False, mps_available=False), "mps")
        self.assertEqual(used, "cpu")
        self.assertEqual(pipeline.moves, [])

    def test_unsupported_mps_ops_fall_back_to_cpu_instead_of_failing(self):
        # Read by torch when it is imported, so the script sets it at module top.
        self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")

    def test_mps_success_reports_device_used_mps(self):
        code, stdout, stderr, pipeline = run_main_with_fakes(fail_on=None, device="mps")
        self.assertEqual(code, 0)
        self.assertEqual(pipeline.moves, ["mps"])
        self.assertEqual(json.loads(stdout.strip().splitlines()[-1])["deviceUsed"], "mps")

    def test_a_run_that_fails_on_mps_is_redone_on_cpu(self):
        code, stdout, stderr, pipeline = run_main_with_fakes(fail_on=None, device="mps", fail_run_on="mps")
        self.assertEqual(code, 0)
        self.assertEqual(pipeline.moves, ["mps", "cpu"])
        self.assertEqual(pipeline.runs, ["mps", "cpu"])
        result = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(result["ok"])
        self.assertEqual(result["deviceUsed"], "cpu")
        warning = json.loads(stderr.strip().splitlines()[-1])
        self.assertEqual(warning["code"], "pyannote-mps-fallback-cpu")
        self.assertIn("not implemented", warning["message"])


# --- main() end-to-end with faked torch / pyannote.audio / soundfile --------


class _FakeArray:
    """Stands in for the numpy array soundfile.read returns (only .T is used)."""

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


class _FakeMainPipeline(FakePipeline):
    def __init__(self, fail_on=None, fail_run_on=None, run_error=None):
        super().__init__(fail_on=fail_on)
        self.fail_run_on = fail_run_on
        self.run_error = run_error
        self.runs = []

    def __call__(self, inputs, **kwargs):
        device = self.moves[-1] if self.moves else "cpu"
        self.runs.append(device)
        if device == self.fail_run_on:
            raise (self.run_error or NotImplementedError("The operator 'aten::fake_op' is not implemented for the MPS device"))
        return _FakeDiarization()


def run_main_with_fakes(fail_on, device="cuda", fail_run_on=None, run_error=None):
    """Runs diarize_pyannote.main() with every heavy import faked; returns
    (exit_code, stdout, stderr, pipeline)."""
    pipeline = _FakeMainPipeline(fail_on=fail_on, fail_run_on=fail_run_on, run_error=run_error)
    pipeline.cuda_cache_cleared = 0
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: device == "cuda",
        empty_cache=lambda: setattr(pipeline, "cuda_cache_cleared", pipeline.cuda_cache_cleared + 1),
    )
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: device == "mps"))
    fake_torch.device = lambda name: name
    fake_torch.from_numpy = lambda array: "waveform"
    fake_pyannote = types.ModuleType("pyannote")
    fake_pyannote_audio = types.ModuleType("pyannote.audio")
    fake_pyannote_audio.Pipeline = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: pipeline)
    fake_soundfile = types.ModuleType("soundfile")
    fake_soundfile.read = lambda *args, **kwargs: (_FakeArray(), 16000)
    argv = ["diarize_pyannote.py", "--audio", "fake.wav", "--device", device]
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "pyannote": fake_pyannote,
            "pyannote.audio": fake_pyannote_audio,
            "soundfile": fake_soundfile,
        },
    ), mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}):
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = diarize_pyannote.main()
    return code, stdout.getvalue(), stderr.getvalue(), pipeline


class MainDeviceFallbackTests(unittest.TestCase):
    def test_cuda_failure_reports_device_used_cpu(self):
        code, stdout, stderr, pipeline = run_main_with_fakes(fail_on="cuda")
        self.assertEqual(code, 0)
        self.assertEqual(pipeline.moves, ["cuda", "cpu"])
        result = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(result["ok"])
        self.assertEqual(result["deviceUsed"], "cpu")
        self.assertEqual(result["speakerCount"], 1)
        warning = json.loads(stderr.strip().splitlines()[-1])
        self.assertEqual(warning["event"], "asr-warning")
        self.assertEqual(warning["code"], "pyannote-cuda-fallback-cpu")

    def test_app_metrics_report_mps_and_cpu_fallback(self):
        with mock.patch.dict(os.environ, {"SUBTITLE_MODEL_METRICS": "1"}):
            code, _, stderr, _ = run_main_with_fakes(fail_on=None, device="mps", fail_run_on="mps")
        self.assertEqual(code, 0)
        events = [json.loads(line) for line in stderr.splitlines()]
        devices = [e for e in events if e["event"] == "model-device"]
        self.assertEqual([e["device"] for e in devices], ["mps", "cpu"])
        self.assertTrue(devices[-1]["fallback"])

    def test_cuda_success_reports_device_used_cuda(self):
        code, stdout, stderr, pipeline = run_main_with_fakes(fail_on=None)
        self.assertEqual(code, 0)
        self.assertEqual(pipeline.moves, ["cuda"])
        result = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(result["ok"])
        self.assertEqual(result["deviceUsed"], "cuda")
        self.assertEqual(stderr, "")

    def test_a_run_that_fails_on_cuda_is_redone_on_cpu(self):
        code, stdout, stderr, pipeline = run_main_with_fakes(
            fail_on=None,
            device="cuda",
            fail_run_on="cuda",
            run_error=RuntimeError("CUDA out of memory"),
        )
        self.assertEqual(code, 0)
        self.assertEqual(pipeline.moves, ["cuda", "cpu"])
        self.assertEqual(pipeline.runs, ["cuda", "cpu"])
        self.assertEqual(pipeline.cuda_cache_cleared, 1)
        result = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(result["ok"])
        self.assertEqual(result["deviceUsed"], "cpu")
        warning = json.loads(stderr.strip().splitlines()[-1])
        self.assertEqual(warning["event"], "asr-warning")
        self.assertEqual(warning["code"], "pyannote-cuda-fallback-cpu")
        self.assertIn("CUDA out of memory", warning["message"])


if __name__ == "__main__":
    unittest.main()
