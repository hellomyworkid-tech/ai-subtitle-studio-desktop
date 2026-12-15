"""No real endpoints, user credentials or model caches are used here."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import unittest
import urllib.request
from unittest import mock


def script(name):
    source = pathlib.Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gated = script("download_pyannote_model")
whisper = script("download_whisper_model")


class DownloadPrivacy(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.cache = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.dict(os.environ, {
            "HF_TOKEN": "synthetic-value", "HF_ENDPOINT": "https://mirror.invalid"
        }, clear=True))
        stack.enter_context(mock.patch.object(socket, "socket", side_effect=AssertionError("No network")))
        self.output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.errors = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_downloader_only_authenticates_official_origin(self):
        seen = []

        def fake(req, **kwargs):
            seen.append(req)
            if "/api/models/" in req.full_url:
                return io.BytesIO(json.dumps({"sha": "a" * 40}).encode())
            return io.BytesIO(b"weights")

        with mock.patch.object(sys, "argv", ["test", "--cache", self.cache]), mock.patch.object(
            urllib.request.OpenerDirector, "open", side_effect=fake
        ):
            self.assertEqual(gated.main(), 0)
        self.assertEqual(len(seen), 8)
        for req in seen:
            self.assertEqual(req.host, "huggingface.co")
            self.assertEqual(req.get_header("Authorization"), "Bearer synthetic-value")
        self.assertNotIn("synthetic-value", self.output.getvalue() + self.errors.getvalue())

    def test_foreign_origins_and_insecure_redirects_are_rejected(self):
        for origin in ["http://huggingface.co", "https://huggingface.co.other.invalid",
                       "https://huggingface.co@mirror.invalid", "https://mirror.invalid"]:
            with self.assertRaises(ValueError):
                gated.open_authorized(origin + "/file", "dummy", 1)
        req = urllib.request.Request("https://huggingface.co/a")
        req.add_unredirected_header("Authorization", "Bearer dummy")
        def redirect(r, url):
            return gated.SecureRedirect().redirect_request(r, None, 302, "Found", {}, url)
        official = redirect(req, "https://huggingface.co/b")
        self.assertEqual(official.get_header("Authorization"), "Bearer dummy")
        signed = redirect(official, "https://storage.invalid/weights?sig=synthetic")
        self.assertIsNone(signed.get_header("Authorization"))
        self.assertIsNone(redirect(signed, "https://huggingface.co/c").get_header("Authorization"))
        with self.assertRaises(ValueError):
            redirect(req, "http://huggingface.co/c")

    def test_disallowed_revision_never_reaches_disk_or_error_log(self):
        with mock.patch.object(sys, "argv", ["test", "--cache", self.cache]), mock.patch.object(
            gated, "open_authorized", return_value=io.BytesIO(b'{"sha":"../synthetic-value"}')
        ):
            self.assertEqual(gated.main(), 47)
        self.assertEqual(list(pathlib.Path(self.cache).iterdir()), [])
        self.assertNotIn("synthetic-value", self.errors.getvalue())

    def test_whisper_fallback_probe_never_sends_authorization(self):
        os.environ.pop("HF_ENDPOINT")
        seen = []
        def fake(req, **kwargs):
            seen.append(req)
            if req.host == "huggingface.co":
                raise TimeoutError()
            response = io.BytesIO()
            response.status = 200
            return response
        with mock.patch.object(urllib.request, "urlopen", side_effect=fake):
            self.assertEqual(whisper.resolve_hf_endpoint("test/model"), "https://hf-mirror.com")
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(req.get_header("Authorization") is None for req in seen))

    def test_whisper_metadata_and_files_are_anonymous_and_verified(self):
        catalog = mock.Mock()
        files = whisper.REQUIRED_FILES
        catalog.HfApi.return_value.model_info.return_value.siblings = [
            mock.Mock(rfilename=name, size=3, lfs={"sha256": hashlib.sha256(b"abc").hexdigest()})
            for name in files
        ]
        seen = []
        def fake(req, **kwargs):
            seen.append(req)
            response = io.BytesIO(b"bad")
            response.status = 200
            response.headers = {}
            return response
        args = ["test", "--local-dir", self.cache, "--model", "tiny"]
        with mock.patch.dict(sys.modules, {"huggingface_hub": catalog}), mock.patch.object(
            sys, "argv", args
        ), mock.patch.object(urllib.request, "urlopen", side_effect=fake):
            self.assertEqual(whisper.main(), 47)
        catalog.HfApi.assert_called_once_with(endpoint="https://mirror.invalid", token=False)
        self.assertTrue(any(req.get_method() == "GET" for req in seen))
        self.assertTrue(all(req.get_header("Authorization") is None for req in seen))
        self.assertFalse(list(pathlib.Path(self.cache).glob("*.part")))
        self.assertIn("SHA-256", self.errors.getvalue())
