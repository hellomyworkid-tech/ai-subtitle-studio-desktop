import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path


MEDIA_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".flv", ".ts", ".m2ts"}


def has_ffmpeg(ffmpeg_location: str = "") -> bool:
    """Without ffmpeg, yt-dlp cannot merge separate video+audio streams."""
    if ffmpeg_location:
        return True
    return shutil.which("ffmpeg") is not None


def main() -> int:
    parser = argparse.ArgumentParser(description="Download an online video with yt-dlp.")
    parser.add_argument("--url", required=True, help="Online video URL.")
    parser.add_argument("--output-dir", required=True, help="Directory where the video will be saved.")
    parser.add_argument("--ffmpeg-location", default="", help="Optional FFmpeg executable or directory.")
    parser.add_argument("--quality", default="best", choices=["best", "1080", "720", "small"], help="Download quality preset.")
    parser.add_argument("--proxy", default="", help="Optional proxy URL.")
    parser.add_argument("--cookies", default="", help="Optional cookies.txt file.")
    args = parser.parse_args()

    try:
        import yt_dlp
    except ImportError:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "yt-dlp is not installed. Run: uv pip install yt-dlp",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 42

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cookies_path = Path(args.cookies).expanduser().resolve() if args.cookies else None
    if cookies_path and not cookies_path.is_file():
        print(json.dumps({"ok": False, "error": "Cookies file does not exist."}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 45
    started_at = time.time()
    last_report = {"bytes": 0, "at": time.monotonic()}
    last_progress_report = {"percent": -1, "at": 0.0, "status": ""}
    final_path_hints = []

    def progress_hook(payload):
        status = payload.get("status") or ""
        if status == "downloading":
            downloaded = int(payload.get("downloaded_bytes") or 0)
            total = int(payload.get("total_bytes") or payload.get("total_bytes_estimate") or 0)
            speed = float(payload.get("speed") or 0)
            now = time.monotonic()
            if not speed:
                elapsed = max(0.001, now - last_report["at"])
                speed = max(0, (downloaded - last_report["bytes"]) / elapsed)
            percent = min(99, round(downloaded / total * 100)) if total else 0
            should_report = (
                status != last_progress_report["status"]
                or abs(percent - last_progress_report["percent"]) >= 1
                or now - last_progress_report["at"] >= 1.0
            )
            if not should_report:
                return
            last_progress_report["status"] = status
            last_progress_report["percent"] = percent
            last_progress_report["at"] = now
            last_report["bytes"] = downloaded
            last_report["at"] = now
            report_progress(
                status="downloading",
                percent=percent,
                downloaded_bytes=downloaded,
                total_bytes=total,
                speed=speed,
                eta=payload.get("eta"),
                filename=payload.get("filename") or "",
                detail="downloading",
            )
        elif status == "finished":
            remember_path_hints(final_path_hints, payload.get("filename"))
            report_progress(
                status="processing",
                percent=96,
                downloaded_bytes=0,
                total_bytes=0,
                speed=0,
                eta=None,
                filename=payload.get("filename") or "",
                detail="download finished, processing media",
            )

    def postprocessor_hook(payload):
        postprocessor = payload.get("postprocessor") or "postprocessor"
        status = payload.get("status") or ""
        remember_path_hints(final_path_hints, payload)
        remember_path_hints(final_path_hints, payload.get("info_dict"))
        if status == "started":
            report_progress(
                status="processing",
                percent=97,
                downloaded_bytes=0,
                total_bytes=0,
                speed=0,
                eta=None,
                filename="",
                detail=f"running {postprocessor}",
            )
        elif status == "finished":
            report_progress(
                status="processing",
                percent=98,
                downloaded_bytes=0,
                total_bytes=0,
                speed=0,
                eta=None,
                filename="",
                detail=f"finished {postprocessor}",
            )

    ffmpeg_available = has_ffmpeg(args.ffmpeg_location)
    ydl_options = {
        "format": get_format_selector(args.quality, ffmpeg_available),
        "outtmpl": str(output_dir / "%(title).220B [%(id)s].%(ext)s"),
        "noplaylist": True,
        "playlistend": 1,
        "playlist_items": "1",
        "continuedl": True,
        "overwrites": False,
        "retries": 8,
        "fragment_retries": 8,
        "file_access_retries": 5,
        "extractor_retries": 4,
        "socket_timeout": 45,
        "concurrent_fragment_downloads": 3,
        "windowsfilenames": True,
        "quiet": True,
        "noprogress": True,
        "no_warnings": False,
        "progress_hooks": [progress_hook],
        "postprocessor_hooks": [postprocessor_hook],
    }
    if args.ffmpeg_location:
        ydl_options["ffmpeg_location"] = args.ffmpeg_location
    if args.proxy:
        ydl_options["proxy"] = args.proxy
    if cookies_path:
        ydl_options["cookiefile"] = str(cookies_path)

    try:
        with yt_dlp.YoutubeDL(ydl_options) as ydl:
            info = ydl.extract_info(args.url, download=True)
        if info and info.get("_type") == "playlist" and info.get("entries"):
            info = next((entry for entry in info["entries"] if entry), info)
        video_id = str((info or {}).get("id") or "").strip()
        file_path = resolve_downloaded_file(output_dir, info, final_path_hints, video_id, started_at)
        if not file_path:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "yt-dlp completed but the downloaded video file could not be found.",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
                flush=True,
            )
            return 43
        print(
            json.dumps(
                {
                    "ok": True,
                    "title": (info or {}).get("title") or file_path.stem,
                    "id": video_id,
                    "filePath": str(file_path),
                    "fileName": file_path.name,
                    "size": file_path.stat().st_size,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"yt-dlp download failed: {exc}"}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 44


def remember_path_hints(target: list, value) -> None:
    if not value:
        return
    if isinstance(value, (str, Path)):
        target.append(str(value))
        return
    if isinstance(value, dict):
        for key in ("filepath", "filename", "_filename", "requested_filename"):
            if value.get(key):
                target.append(str(value[key]))
        for item in value.get("requested_downloads") or []:
            remember_path_hints(target, item)
        for item in value.get("entries") or []:
            remember_path_hints(target, item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            remember_path_hints(target, item)


def get_format_selector(quality: str, ffmpeg_available: bool = True) -> str:
    if not ffmpeg_available:
        # bv*+ba requires an ffmpeg merge; without it the download would fail
        # outright, so fall back to the best pre-merged single file.
        return "b[ext=mp4]/b"
    selectors = {
        "best": "bv*[vcodec!=none][ext=mp4]+ba[ext=m4a]/b[vcodec!=none][ext=mp4]/bv*[vcodec!=none]+ba/b[vcodec!=none]",
        "1080": "bv*[vcodec!=none][height<=1080][ext=mp4]+ba[ext=m4a]/b[vcodec!=none][height<=1080][ext=mp4]/bv*[vcodec!=none][height<=1080]+ba/b[vcodec!=none][height<=1080]/bv*[vcodec!=none]+ba/b[vcodec!=none]",
        "720": "bv*[vcodec!=none][height<=720][ext=mp4]+ba[ext=m4a]/b[vcodec!=none][height<=720][ext=mp4]/bv*[vcodec!=none][height<=720]+ba/b[vcodec!=none][height<=720]/bv*[vcodec!=none]+ba/b[vcodec!=none]",
        "small": "bv*[vcodec!=none][height<=480][ext=mp4]+ba[ext=m4a]/b[vcodec!=none][height<=480][ext=mp4]/bv*[vcodec!=none][height<=480]+ba/b[vcodec!=none][height<=480]/bv*[vcodec!=none]+ba/b[vcodec!=none]",
    }
    return selectors.get(quality, selectors["best"])


def resolve_downloaded_file(output_dir: Path, info, path_hints: list, video_id: str, started_at: float) -> Path | None:
    hints = []
    remember_path_hints(hints, info)
    hints.extend(path_hints)

    seen = set()
    for hint in hints:
        path = normalize_hint_path(output_dir, hint)
        if not path:
            continue
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        resolved = resolve_existing_media_path(path)
        if resolved:
            return resolved

    return find_downloaded_file(output_dir, video_id, started_at)


def normalize_hint_path(output_dir: Path, hint: str) -> Path | None:
    raw = str(hint or "").strip()
    if not raw:
        return None
    try:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = output_dir / path
        return path.resolve()
    except OSError:
        return None


def resolve_existing_media_path(path: Path) -> Path | None:
    candidates = [path]
    stems = [path.stem]
    cleaned_stem = re.sub(r"\.f[0-9A-Za-z_-]+$", "", path.stem)
    if cleaned_stem and cleaned_stem != path.stem:
        stems.append(cleaned_stem)
    if path.suffix:
        candidates.extend(path.with_suffix(ext) for ext in MEDIA_EXTENSIONS)
        candidates.extend(path.with_name(f"{stem}{ext}") for stem in stems for ext in MEDIA_EXTENSIONS)
    else:
        candidates.extend(Path(f"{path}{ext}") for ext in MEDIA_EXTENSIONS)

    for candidate in candidates:
        if is_existing_media_file(candidate):
            return candidate
    return None


def find_downloaded_file(output_dir: Path, video_id: str, started_at: float) -> Path | None:
    candidates = []
    for path in output_dir.glob("*"):
        if not is_existing_media_file(path):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        id_matches = bool(video_id and f"[{video_id}]" in path.name)
        fresh = stat.st_mtime >= started_at - 5
        if id_matches or fresh:
            candidates.append((id_matches, stat.st_mtime, stat.st_size, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def is_existing_media_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
            return False
    except OSError:
        return False
    return not (path.name.endswith(".part") or path.name.endswith(".ytdl"))


def report_progress(status: str, percent: int, downloaded_bytes: int, total_bytes: int, speed: float, eta, filename: str, detail: str) -> None:
    print(
        json.dumps(
            {
                "event": "online-video-progress",
                "status": status,
                "percent": max(0, min(99, int(percent or 0))),
                "downloadedBytes": max(0, int(downloaded_bytes or 0)),
                "totalBytes": max(0, int(total_bytes or 0)),
                "speed": max(0, float(speed or 0)),
                "eta": eta,
                "filename": filename,
                "detail": detail,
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
