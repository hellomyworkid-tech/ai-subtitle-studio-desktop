"""Unit tests for download_pyannote_model.download_file.

Downloads land in a .tmp sibling first and are atomically renamed into place,
so an interrupted run never leaves a half-written file that the server's
cache check would mistake for a completed snapshot.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_pyannote_model.py"
SPEC = importlib.util.spec_from_file_location("download_pyannote_model_module", MODULE_PATH)
download_pyannote_model = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(download_pyannote_model)

download_file = download_pyannote_model.download_file


class FakeResponse:
    """Minimal urlopen stand-in: serves queued chunks, then raises (or EOFs)."""

    def __init__(self, chunks=(), error=None):
        self._chunks = list(chunks)
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size=-1):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error:
            raise self._error
        return b""


class DownloadFileTests(unittest.TestCase):
    def test_success_writes_via_tmp_then_renames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "snapshots", "abc", "pytorch_model.bin")
            with mock.patch.object(
                download_pyannote_model,
                "open_authorized",
                lambda *args, **kwargs: FakeResponse([b"hello ", b"world"]),
            ):
                download_file("https://endpoint", "repo/name", "pytorch_model.bin", dest, "token")
            with open(dest, "rb") as handle:
                self.assertEqual(handle.read(), b"hello world")
            self.assertFalse(os.path.exists(dest + ".tmp"))

    def test_interrupted_download_leaves_neither_dest_nor_tmp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "snapshots", "abc", "pytorch_model.bin")
            with mock.patch.object(
                download_pyannote_model,
                "open_authorized",
                lambda *args, **kwargs: FakeResponse([b"partial"], error=RuntimeError("connection reset")),
            ):
                with self.assertRaises(RuntimeError):
                    download_file("https://endpoint", "repo/name", "pytorch_model.bin", dest, "token")
            self.assertFalse(os.path.exists(dest))
            self.assertFalse(os.path.exists(dest + ".tmp"))


if __name__ == "__main__":
    unittest.main()
