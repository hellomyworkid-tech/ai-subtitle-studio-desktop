"""No real endpoints, user credentials or model caches are used here."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import socket
import ssl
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
        test_env = {
            "HF_TOKEN": "synthetic-value", "HF_ENDPOINT": "https://mirror.invalid"
        }
        # Bundled OpenSSL needs SystemRoot on Windows when creating its first TLS context.
        if os.name == "nt" and "SystemRoot" in os.environ:
            test_env["SystemRoot"] = os.environ["SystemRoot"]
        stack.enter_context(mock.patch.dict(os.environ, test_env, clear=True))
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

    def run_partial_download(self, read):
        catalog = mock.Mock()
        catalog.HfApi.return_value.model_info.return_value.siblings = [
            mock.Mock(rfilename=name, size=6, lfs={"sha256": hashlib.sha256(b"abcdef").hexdigest()})
            for name in whisper.REQUIRED_FILES
        ]
        root = pathlib.Path(self.cache)
        for name in whisper.REQUIRED_FILES[1:]:
            (root / name).write_bytes(b"abcdef")
        (root / "model.bin.part").write_bytes(b"a")
        args = ["test", "--local-dir", self.cache, "--model", "base"]
        with mock.patch.dict(sys.modules, {"huggingface_hub": catalog}), mock.patch.object(
            sys, "argv", args
        ), mock.patch.object(whisper, "probe_repo_exists", return_value=True), mock.patch.object(
            urllib.request, "urlopen", side_effect=read
        ), mock.patch.object(whisper.time, "sleep"):
            return whisper.main()

    def test_partial_download_survives_more_than_three_short_responses(self):
        offsets = []
        def read(req, **kwargs):
            offsets.append(req.get_header("Range"))
            response = io.BytesIO(b"abcdef"[len(offsets):len(offsets) + 1])
            response.status = 206
            start = len(offsets)
            response.headers = {"Content-Range": f"bytes {start}-{start}/6"}
            return response
        self.assertEqual(self.run_partial_download(read), 0)
        self.assertEqual(offsets, [f"bytes={n}-" for n in range(1, 6)])
        self.assertEqual((pathlib.Path(self.cache) / "model.bin").read_bytes(), b"abcdef")
        self.assertEqual(json.loads(self.output.getvalue())["retryCount"], 4)

    def test_recoverable_tls_disconnects_resume_and_do_not_flood_the_log(self):
        offsets = []
        class BrokenStream(io.BytesIO):
            def read(self, count):
                data = super().read(count)
                if not data:
                    raise ssl.SSLError(1, "record layer failure (synthetic-value)")
                return data

        def read(req, **kwargs):
            offset = int(req.get_header("Range")[6:-1])
            offsets.append(offset)
            response = BrokenStream(b"abcdef"[offset:offset+1]) if offset < 4 else io.BytesIO(b"ef")
            response.status = 206
            response.headers = {"Content-Range": f"bytes {offset}-5/6"}
            return response
        self.assertEqual(self.run_partial_download(read), 0)
        self.assertEqual(offsets, [1, 2, 3, 4])
        self.assertEqual((pathlib.Path(self.cache) / "model.bin").read_bytes(), b"abcdef")
        self.assertEqual(json.loads(self.output.getvalue())["retryCount"], 3)
        self.assertEqual(self.errors.getvalue().count("自动续传"), 1)
        self.assertIn("TLS", self.errors.getvalue())
        self.assertNotIn("synthetic-value", self.errors.getvalue())

    def test_mismatched_resume_offset_is_not_appended(self):
        response = io.BytesIO(b"abcde")
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-4/6"}
        self.assertEqual(self.run_partial_download(lambda *a, **kw: response), 46)
        self.assertIn("续传位置", self.errors.getvalue())
        self.assertEqual((pathlib.Path(self.cache) / "model.bin.part").read_bytes(), b"a")

    def test_certificate_failure_is_not_retried_as_a_transient_outage(self):
        read = mock.Mock(side_effect=urllib.error.URLError(ssl.SSLCertVerificationError("synthetic-value")))
        self.assertEqual(self.run_partial_download(read), 46)
        self.assertEqual(read.call_count, 1)
        self.assertIn("证书验证失败", self.errors.getvalue())
        self.assertNotIn("synthetic-value", self.errors.getvalue())

    def test_config_files_are_checked_against_their_git_blob_ids(self):
        file = pathlib.Path(self.cache) / "config.json"
        info = mock.Mock(lfs=None, blob_id=hashlib.sha1(b"blob 3\0abc").hexdigest())
        file.write_bytes(b"abc")
        self.assertTrue(whisper.matches_file_hash(file, info))
        file.write_bytes(b"bad")
        self.assertFalse(whisper.matches_file_hash(file, info))

    def test_consecutive_disconnects_stop_and_keep_the_partial_file(self):
        read = mock.Mock(side_effect=ConnectionResetError())
        self.assertEqual(self.run_partial_download(read), 46)
        self.assertEqual(read.call_count, 3)
        self.assertEqual((pathlib.Path(self.cache) / "model.bin.part").read_bytes(), b"a")
        self.assertIn("重试", self.errors.getvalue())
