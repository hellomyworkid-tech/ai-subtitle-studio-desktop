import argparse
import errno
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


REQUIRED_FILES = ["model.bin", "config.json", "tokenizer.json"]
OPTIONAL_FILES = ["vocabulary.txt", "vocabulary.json", "vocab.json", "preprocessor_config.json", "generation_config.json"]
# MLX weights for the Apple Silicon backend (mlx-community/whisper-<name>-mlx).
MLX_REQUIRED_FILES = ["config.json", "weights.npz"]
# A TLS read can fail after consuming part of its buffer. Commit smaller
# blocks so a reconnect loses less than 64 KiB, even on a slow link.
CHUNK_SIZE = 64 * 1024
REQUEST_TIMEOUT = 45
MAX_METADATA_RETRIES = 4
MAX_STALLED_ATTEMPTS = 3

# Model name -> Hugging Face repo. Mirrors faster-whisper's own _MODELS table
# (faster_whisper.utils) so names like "turbo" resolve to repos that actually
# exist instead of blindly prefixing "Systran/faster-whisper-".
MODEL_REPO_MAP = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "tiny": "Systran/faster-whisper-tiny",
    "base.en": "Systran/faster-whisper-base.en",
    "base": "Systran/faster-whisper-base",
    "small.en": "Systran/faster-whisper-small.en",
    "small": "Systran/faster-whisper-small",
    "medium.en": "Systran/faster-whisper-medium.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def resolve_repo_id(model: str, model_format: str = "ct2") -> str:
    if "/" in model:
        return model
    if model_format == "mlx":
        return f"mlx-community/whisper-{model}-mlx"
    return MODEL_REPO_MAP.get(model, f"Systran/faster-whisper-{model}")


def model_files_for_format(model_format: str) -> tuple[list[str], list[str]]:
    """(required, optional) repository files for a model format."""
    if model_format == "mlx":
        return MLX_REQUIRED_FILES, []
    return REQUIRED_FILES, OPTIONAL_FILES


HF_ENDPOINT_CANDIDATES = ("https://huggingface.co", "https://hf-mirror.com")


def candidate_hf_endpoints() -> list[str]:
    endpoints = []
    env_endpoint = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if env_endpoint:
        parsed = urllib.parse.urlsplit(env_endpoint)
        if parsed.scheme == "https" and parsed.hostname and parsed.username is None and not parsed.query and not parsed.fragment:
            endpoints.append(env_endpoint)
    for endpoint in HF_ENDPOINT_CANDIDATES:
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


def probe_repo_exists(repo_id: str, endpoint: str, timeout: float = REQUEST_TIMEOUT) -> bool | None:
    """HEAD-probe the repo API; None means 'unknown' (network error)."""
    url = f"{endpoint}/api/models/{repo_id}"
    headers = {"User-Agent": "AI-Subtitle-Studio/0.1"}
    try:
        request = urllib.request.Request(url, headers=headers, method="HEAD")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= getattr(response, "status", 200) < 400
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        return None
    except Exception:
        return None


def resolve_hf_endpoint(repo_id: str) -> str:
    """Pick the first endpoint that answers the repo API (direct HF, then mirror)."""
    for endpoint in candidate_hf_endpoints():
        if probe_repo_exists(repo_id, endpoint, timeout=10) is not None:
            return endpoint
    return candidate_hf_endpoints()[0]


def matches_file_hash(file, sibling):
    lfs = getattr(sibling, "lfs", None)
    digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    if digest:
        hasher = hashlib.sha256()
    else:
        # Non-LFS files use a Git blob ID, not the CDN response ETag.
        digest = getattr(sibling, "blob_id", None)
        if lfs or not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", digest):
            return True  # Some mirrors only provide the file size.
        hasher = hashlib.sha1(f"blob {file.stat().st_size}\0".encode("ascii"), usedforsecurity=False)
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == digest.lower()


def download_issue(exc):
    """Return a safe diagnostic and whether reconnecting can help."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"下载站返回 HTTP {exc.code}", exc.code in (408, 429) or 500 <= exc.code < 600
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(cause, ssl.SSLCertVerificationError):
        return "下载站证书验证失败，请检查系统时间和网络证书", False
    if isinstance(cause, ssl.SSLError):
        return "TLS 数据传输中断", True
    if isinstance(cause, TimeoutError):
        return "连接超时", True
    if isinstance(cause, PermissionError):
        return "没有写入权限，请检查模型目录", False
    if getattr(cause, "errno", None) == errno.ENOSPC:
        return "磁盘空间不足，请清理后重试", False
    if isinstance(cause, (http.client.IncompleteRead, EOFError)):
        return "下载站提前结束了传输", True
    return "下载连接中断", True


def valid_range(response, offset, size):
    # Never append a different range, even if the server returns HTTP 206.
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if not match:
        return False
    start, end, total = map(int, match.groups())
    return start == offset and start <= end < total and total == size


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a faster-whisper model with deterministic progress.")
    parser.add_argument("--model", required=True, help="faster-whisper model name.")
    parser.add_argument("--local-dir", required=True, help="Destination directory for the local model files.")
    parser.add_argument("--device", default="auto", help="Kept for API compatibility.")
    parser.add_argument("--compute-type", default="auto", help="Kept for API compatibility.")
    parser.add_argument(
        "--format",
        choices=["ct2", "mlx"],
        default="ct2",
        help="ct2 = faster-whisper (CTranslate2) weights, mlx = Apple Silicon MLX weights.",
    )
    args = parser.parse_args()

    # All supported Whisper repositories are public. Do not implicitly use
    # an HF login, even when falling back to an anonymous mirror.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "huggingface-hub is not installed. Run: uv pip install huggingface-hub",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 42

    repo_id = resolve_repo_id(args.model, args.format)
    required_files, optional_files = model_files_for_format(args.format)
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    endpoint = resolve_hf_endpoint(repo_id)
    print(f"HF endpoint: {endpoint}", file=sys.stderr, flush=True)
    repo_probe = probe_repo_exists(repo_id, endpoint)
    if repo_probe is False:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Model repository does not exist on Hugging Face: {repo_id}. Check the model name '{args.model}'.",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 43

    api = HfApi(endpoint=endpoint, token=False)
    metadata_error = None
    for attempt in range(1, MAX_METADATA_RETRIES + 1):
        try:
            info = api.model_info(repo_id, files_metadata=True)
            metadata_error = None
            break
        except Exception as exc:
            metadata_error = exc
            if attempt < MAX_METADATA_RETRIES and is_retryable_network_error(exc):
                print(
                    f"Metadata retry {attempt}/{MAX_METADATA_RETRIES} for {repo_id}: {type(exc).__name__}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(min(20, 3 * attempt))
                continue
            print(json.dumps({"ok": False, "error": f"Failed to read model metadata: {type(exc).__name__}"}, ensure_ascii=False), file=sys.stderr, flush=True)
            return 43

    if metadata_error is not None:
        print(json.dumps({"ok": False, "error": f"Failed to read model metadata: {type(metadata_error).__name__}"}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 43

    siblings = {item.rfilename: item for item in info.siblings}
    files = []
    for name in required_files:
        if name not in siblings:
            print(json.dumps({"ok": False, "error": f"Model file is missing from repository: {name}"}, ensure_ascii=False), file=sys.stderr)
            return 44
        files.append(name)
    files.extend([name for name in optional_files if name in siblings and name not in files])

    sizes = {name: int(getattr(siblings[name], "size", 0) or 0) for name in files}
    total_size = sum(sizes.values())
    if any(size <= 0 for size in sizes.values()):
        print(json.dumps({"ok": False, "error": "Could not determine model file sizes."}, ensure_ascii=False), file=sys.stderr)
        return 45

    complete = {name for name in files
                if existing_size(local_dir / name, sizes[name]) and matches_file_hash(local_dir / name, siblings[name])}
    completed_bytes = sum(sizes[name] for name in complete)
    retry_count = 0
    started_at = time.monotonic()
    last_report_at = 0.0
    last_report_bytes = completed_bytes
    etags = {}

    for index, name in enumerate(files, start=1):
        expected_size = sizes[name]
        target = local_dir / name
        if name in complete:
            report_progress(args.model, name, index, len(files), completed_bytes, total_size, expected_size, expected_size, 0)
            continue

        part = local_dir / f"{name}.part"
        offset = part.stat().st_size if part.exists() else 0
        if offset > expected_size:
            part.unlink()
            offset = 0

        # A flaky connection can still make steady progress on a large model.
        # Count consecutive failures without new bytes, not successful resumes.
        high_water = offset
        stalled = 0
        last_retry_notice = None
        etag = None
        while True:
            offset = part.stat().st_size if part.exists() else 0
            if offset == expected_size and part.exists():
                break

            url = f"{endpoint}/{repo_id}/resolve/main/{name}"
            headers = {"User-Agent": "AI-Subtitle-Studio/0.1", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"

            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                    if response.status == 206:
                        if not valid_range(response, offset, expected_size):
                            print(json.dumps({"ok": False, "error": f"{name} 续传位置与下载站返回的范围不符，已保留下载进度，请稍后重试。"}, ensure_ascii=False), file=sys.stderr)
                            return 46
                    elif offset:
                        # A server ignoring Range returned the entire file.
                        offset = 0
                    file_bytes = offset
                    etag = response.headers.get("ETag")
                    with part.open("ab" if offset else "wb") as output:
                        while True:
                            chunk = response.read(CHUNK_SIZE)
                            if not chunk:
                                break
                            output.write(chunk)
                            file_bytes += len(chunk)
                            if file_bytes > expected_size:
                                break
                            current_total = completed_bytes + file_bytes
                            now = time.monotonic()
                            elapsed = max(0.001, now - last_report_at) if last_report_at else max(0.001, now - started_at)
                            speed = (current_total - last_report_bytes) / elapsed
                            if now - last_report_at >= 0.5 and file_bytes < expected_size:
                                report_progress(args.model, name, index, len(files), current_total, total_size, file_bytes, expected_size, speed)
                                last_report_at = now
                                last_report_bytes = current_total
                if file_bytes < expected_size:
                    raise EOFError("Incomplete response")
                break
            except (urllib.error.URLError, OSError, http.client.IncompleteRead, EOFError) as exc:
                saved = part.stat().st_size if part.exists() else 0
                reason, retryable = download_issue(exc)
                if not retryable:
                    print(json.dumps({"ok": False, "error": f"{name} {reason}。"}, ensure_ascii=False), file=sys.stderr)
                    return 46
                stalled = 0 if saved > high_water else stalled + 1
                high_water = max(high_water, saved)
                if stalled >= MAX_STALLED_ATTEMPTS:
                    error = f"{name} {reason}，连续 {stalled} 次未收到新数据，已保留进度。请检查网络后点击重试。"
                    print(json.dumps({"ok": False, "error": error}, ensure_ascii=False), file=sys.stderr)
                    return 46
                retry_count += 1
                now = time.monotonic()
                if last_retry_notice is None or stalled or now - last_retry_notice >= 30:
                    position = f"从 {saved / 1048576:.1f} MB 处自动续传" if saved else "自动重试"
                    print(f"{name} {reason}，正在{position}。", file=sys.stderr, flush=True)
                    last_retry_notice = now
                # Resume promptly after a productive transfer. Back off only
                # when the download is making no progress.
                time.sleep(2 ** stalled if stalled else 0.5)

        if part.stat().st_size != expected_size:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"Downloaded size mismatch for {name}: {part.stat().st_size} / {expected_size}",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 47
        if not matches_file_hash(part, siblings[name]):
            part.unlink(missing_ok=True)
            algorithm = "SHA-256" if getattr(siblings[name], "lfs", None) else "Git"
            print(json.dumps({"ok": False, "error": f"{name} {algorithm} 校验失败，请重新下载。"}, ensure_ascii=False), file=sys.stderr)
            return 47
        part.replace(target)
        if etag:
            etags[name] = etag
        completed_bytes += expected_size
        report_progress(args.model, name, index, len(files), completed_bytes, total_size, expected_size, expected_size, 0)

    manifest = {
        "ok": True,
        "model": args.model,
        "format": args.format,
        "repoId": repo_id,
        "files": files,
        "totalBytes": total_size,
        "etags": etags,
    }
    (local_dir / "download-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "model": args.model, "localDir": str(local_dir),
                      "totalBytes": total_size, "retryCount": retry_count}, ensure_ascii=False))
    return 0


def existing_size(path: Path, expected_size: int) -> int:
    return path.stat().st_size if path.exists() and path.stat().st_size == expected_size else 0


def is_retryable_network_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in [
            "unexpected_eof",
            "eof occurred",
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
            "temporarily unavailable",
            "remote end closed",
            "ssl",
            "503",
            "502",
            "504",
        ]
    )


def report_progress(model: str, file_name: str, file_index: int, file_count: int, bytes_done: int, total_bytes: int, file_bytes: int, file_total_bytes: int, speed: float) -> None:
    print(
        json.dumps(
            {
                "event": "download-progress",
                "model": model,
                "file": file_name,
                "fileIndex": file_index,
                "fileCount": file_count,
                "bytes": bytes_done,
                "totalBytes": total_bytes,
                "fileBytes": file_bytes,
                "fileTotalBytes": file_total_bytes,
                "speed": max(0, speed),
            },
            ensure_ascii=False,
        ),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    exit_code = main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(exit_code)
