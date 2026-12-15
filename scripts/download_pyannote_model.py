#!/usr/bin/env python3
"""Predownload pyannote diarization models into the HF hub cache (stdlib only).

Only the official HTTPS origin receives the token. A redirect to signed
storage is followed without credentials. Inference runs offline.

Layout written (identical to huggingface_hub's, so PYANNOTE_CACHE pointed at
the hub cache picks it up, and HF_HUB_OFFLINE=1 works afterwards):
  <cache>/models--pyannote--<repo>/snapshots/<sha>/<file>
  <cache>/models--pyannote--<repo>/refs/main

Environment:
  HF_TOKEN    - Hugging Face read token of a user who accepted the gated model
                terms. Sent as a Bearer header only; never printed or persisted.
  HF_ENDPOINT is deliberately ignored for gated model downloads.

Contract with server.js (same as diarize_pyannote.py):
  - final stdout line: {"ok": true, "cached": [{"repo": ..., "sha": ...}, ...]}
  - errors: {"ok": false, "error": "..."} on stderr
  - exit codes: 0 ok; 41 gated-model access denied; 47 download failure; 2 usage
"""

import argparse
import json
import os
import re
import urllib.parse
import sys
import urllib.error
import urllib.request

REPOS = [
    ("pyannote/speaker-diarization-3.1", ["config.yaml"]),
    ("pyannote/segmentation-3.0", ["config.yaml", "pytorch_model.bin"]),
    ("pyannote/wespeaker-voxceleb-resnet34-LM", ["config.yaml", "pytorch_model.bin"]),
]

DEFAULT_ENDPOINT = "https://huggingface.co"


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" or not target.hostname or target.username is not None:
            raise ValueError("Unsupported model redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
            auth = req.get_header("Authorization")
            if auth and target.netloc == "huggingface.co":
                redirected.add_unredirected_header("Authorization", auth)
        return redirected


def emit_error(message: str, code: int) -> int:
    print(json.dumps({"ok": False, "error": message}, ensure_ascii=False), file=sys.stderr, flush=True)
    return code


def open_authorized(url: str, token: str, timeout: int):
    if not url.startswith(DEFAULT_ENDPOINT + "/"):
        raise ValueError("Only the official Hugging Face endpoint accepts credentials")
    request = urllib.request.Request(url)
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.build_opener(SecureRedirect()).open(request, timeout=timeout)


def resolve_sha(endpoint: str, repo: str, token: str) -> str:
    with open_authorized(f"{endpoint}/api/models/{repo}", token, timeout=15) as response:
        sha = json.load(response)["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Invalid model revision")
        return sha


def download_file(endpoint: str, repo: str, filename: str, dest: str, token: str, revision: str = "main") -> None:
    """Download to a .tmp sibling first, then atomically rename into place.

    A killed/interrupted run must never leave a half-written file behind that
    the server's cache check would mistake for a completed download.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp_dest = dest + ".tmp"
    try:
        with open_authorized(f"{endpoint}/{repo}/resolve/{revision}/{filename}", token, timeout=60) as response, open(tmp_dest, "wb") as handle:
            size = response.headers.get("Content-Length") if hasattr(response, "headers") else None
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
            if not handle.tell() or (size is not None and handle.tell() != int(size)):
                raise IOError("Incomplete model download")
        os.replace(tmp_dest, dest)
    except BaseException:
        try:
            os.unlink(tmp_dest)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Predownload pyannote models into the HF hub cache.")
    parser.add_argument("--cache", required=True, help="HF hub cache directory (HF_HUB_CACHE semantics).")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, choices=[DEFAULT_ENDPOINT])
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return emit_error("HF_TOKEN is not set. Accept the gated model terms on huggingface.co first.", 41)

    cached = []
    try:
        for repo, files in REPOS:
            sha = resolve_sha(args.endpoint, repo, token)
            snapshot_dir = os.path.join(args.cache, "models--" + repo.replace("/", "--"), "snapshots", sha)
            for filename in files:
                print(f"downloading {repo} {filename}", flush=True)
                download_file(args.endpoint, repo, filename, os.path.join(snapshot_dir, filename), token, sha)
            refs_dir = os.path.join(args.cache, "models--" + repo.replace("/", "--"), "refs")
            os.makedirs(refs_dir, exist_ok=True)
            with open(os.path.join(refs_dir, "main"), "w", encoding="utf-8") as handle:
                handle.write(sha)
            cached.append({"repo": repo, "sha": sha})
            print(f"cached {repo} {sha[:10]}", flush=True)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return emit_error(
                f"Access denied to gated model (HTTP {exc.code}): accept the terms on its huggingface.co page first.",
                41,
            )
        return emit_error(f"Model download failed (HTTP {exc.code})", 47)
    except Exception as exc:
        return emit_error(f"Model download failed: {type(exc).__name__}", 47)

    print(json.dumps({"ok": True, "cached": cached}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
