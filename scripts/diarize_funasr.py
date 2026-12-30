#!/usr/bin/env python3
"""Speaker diarization via FunASR cam++ (modelscope, no token required).

Dependencies (installed into the FunASR venv by server.js on demand):
  - modelscope[audio]  (pipeline + cam++ diarization model)
  - torch, torchaudio  (CPU builds are enough; ~30s for a 10-minute audio)

Contract with server.js:
  - final stdout line: {"ok": true, "turns": [{"speaker": 0, "start": 1.23, "end": 4.56}, ...]}
    (seconds, speaker ids normalized to 0..n-1 by first appearance)
  - errors: {"ok": false, "error": "..."} on stderr
  - exit codes: 0 ok; 42 dependency missing; 47 runtime failure; 2 usage error
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def emit_error(message: str, code: int) -> int:
    print(json.dumps({"ok": False, "error": message}, ensure_ascii=False), file=sys.stderr, flush=True)
    return code


def report_progress(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=True), file=sys.stderr, flush=True)


# CPU progress weights exclude model loading. VAD runs in a single call.
PROGRESS_STAGE_SPANS = {
    "vad": (0, 38),
    "embeddings": (38, 78),
}
CLUSTERED_PERCENT = 79


class ProgressReporter:
    """diarization-progress lines (same contract as diarize_pyannote.py): an
    overall percent at every whole percent, never going back within a run."""

    def __init__(self, emit):
        self.emit = emit
        self.reset()

    def reset(self):
        self.percent = -1
        self.completed = 0
        self.total = 0

    def report(self, stage, fraction=0.0, done=False):
        if stage == "clustering":
            # Clustered (merging the labels into turns follows), or done.
            percent, counts = (100 if done else CLUSTERED_PERCENT), {}
        else:
            start, end = PROGRESS_STAGE_SPANS[stage]
            percent = int(start + (end - start) * max(0.0, min(1.0, fraction)))
            counts = {"completed": self.completed, "total": self.total} if stage == "embeddings" and self.total else {}
        if percent <= self.percent:
            return
        self.percent = percent
        self.emit({"event": "diarization-progress", "stage": stage, "percent": percent, **counts})


def attach_progress(diarization, emit=report_progress) -> ProgressReporter:
    """Report the progress of modelscope's speaker-diarization pipeline, which
    has no hook of its own. Its __call__ runs VAD (preprocess), cuts the
    speech into chunks (chunk), embeds every chunk with one sv_pipeline call
    (forward), clusters (clustering) and merges the labels into turns
    (postprocess); those are wrapped on this instance, each still doing its
    own work. A pipeline without them is left alone. Call reset() on the
    returned reporter before running it again."""
    reporter = ProgressReporter(emit)
    steps = ("preprocess", "chunk", "clustering", "sv_pipeline")
    if not all(callable(getattr(diarization, name, None)) for name in steps):
        return reporter
    preprocess, chunk, clustering, embed = (getattr(diarization, name) for name in steps)
    postprocess = getattr(diarization, "postprocess", None)

    def wrapped_preprocess(*args, **kwargs):
        reporter.report("vad", 0.0)
        result = preprocess(*args, **kwargs)
        reporter.report("vad", 1.0)
        return result

    def wrapped_chunk(*args, **kwargs):
        segments = chunk(*args, **kwargs)
        reporter.completed, reporter.total = 0, len(segments)
        reporter.report("embeddings", 0.0)
        return segments

    def wrapped_embed(*args, **kwargs):
        result = embed(*args, **kwargs)
        if reporter.total:
            reporter.completed = min(reporter.completed + 1, reporter.total)
            reporter.report("embeddings", reporter.completed / reporter.total)
        return result

    def wrapped_clustering(*args, **kwargs):
        result = clustering(*args, **kwargs)
        reporter.report("clustering", done=not callable(postprocess))
        return result

    def wrapped_postprocess(*args, **kwargs):
        result = postprocess(*args, **kwargs)
        reporter.report("clustering", done=True)
        return result

    diarization.preprocess = wrapped_preprocess
    diarization.chunk = wrapped_chunk
    diarization.sv_pipeline = wrapped_embed
    diarization.clustering = wrapped_clustering
    if callable(postprocess):
        diarization.postprocess = wrapped_postprocess
    return reporter


def normalize_turns(raw, audio_seconds: float = 0.0) -> list[dict]:
    """Normalize diarization output to [{speaker,start,end}] seconds.

    Tolerates: lists/tuples/np arrays of [start, end, spk], dicts with
    text/start/end fields, and "spk 1.2 3.4" strings. Times may be s or ms.

    The s/ms unit is decided ONCE for the whole batch: the old per-turn
    "end > 1000" heuristic misread a millisecond batch's first-second turn
    ([200, 800]ms) as 200-800 SECONDS. With the media duration known, a
    furthest turn end beyond 1.5x that duration can only be milliseconds;
    without it, fall back to the >1000s ceiling on the furthest end.
    """
    if hasattr(raw, "tolist"):
        raw = raw.tolist()

    parsed = []
    for item in raw or []:
        if hasattr(item, "tolist"):
            item = item.tolist()
        if isinstance(item, dict):
            start = item.get("start", item.get("start_ms", 0))
            end = item.get("end", item.get("end_ms", 0))
            name = str(item.get("text", item.get("speaker", "spk0"))).strip()
        elif isinstance(item, str):
            parts = item.split()
            if len(parts) < 3:
                continue
            name, start, end = " ".join(parts[:-2]), parts[-2], parts[-1]
        else:
            try:
                start, end, name = item[0], item[1], item[2]
            except (TypeError, IndexError, KeyError):
                continue
            name = str(name).strip()
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            continue
        parsed.append((name, start, end))

    max_end = max((end for _, _, end in parsed), default=0.0)
    if audio_seconds and audio_seconds > 0:
        unit_is_ms = max_end > audio_seconds * 1.5
    else:
        unit_is_ms = max_end > 1000

    turns = []
    for name, start, end in parsed:
        if unit_is_ms:  # milliseconds -> seconds, whole batch alike
            start, end = start / 1000.0, end / 1000.0
        if end <= start:
            continue
        turns.append({"speaker_raw": name or "spk0", "start": start, "end": end})

    speaker_ids = {}
    for turn in turns:
        name = turn.pop("speaker_raw")
        if name not in speaker_ids:
            speaker_ids[name] = len(speaker_ids)
        turn["speaker"] = speaker_ids[name]
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def extract_turns(result, audio_seconds: float = 0.0) -> list[dict]:
    if isinstance(result, dict):
        raw = result.get("text_list") or result.get("text") or []
    else:
        raw = result
    return normalize_turns(raw, audio_seconds)


def probe_media_seconds(audio_path: str) -> float:
    """Container duration via torchaudio or stdlib wave; 0 when it cannot be probed."""
    try:
        import torchaudio

        info = torchaudio.info(audio_path)
        if info.sample_rate:
            return info.num_frames / float(info.sample_rate)
    except Exception:
        pass
    try:
        import wave

        with wave.open(audio_path, "rb") as wav:
            rate = wav.getframerate()
            if rate:
                return wav.getnframes() / float(rate)
    except Exception:
        pass
    return 0.0


def probe_audio_seconds(audio_path: str, turns: list[dict]) -> float:
    """Audio duration for the auto-mode collapse check; falls back to the
    furthest turn end when torchaudio cannot probe the container."""
    probed = probe_media_seconds(audio_path)
    if probed > 0:
        return probed
    return max((turn["end"] for turn in turns), default=0.0)


def load_local_pipeline(pipeline, task, directories, device):
    """Resolve the three nested pipelines locally, without editing shared caches."""
    root, speaker, locator, vad = map(Path, directories)
    config = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    config["model"].update(speaker_model=str(speaker.resolve()),
                           change_locator=str(locator.resolve()), vad_model=str(vad.resolve()))
    # ModelScope constructs its cluster backend from configuration.json.
    # The lazy VAD and change locator keep absolute paths to the original weights.
    with tempfile.TemporaryDirectory(prefix="camplus-") as temp_dir:
        target = Path(temp_dir)
        (target / "configuration.json").write_text(json.dumps(config), encoding="utf-8")
        (target / "config.yaml").write_bytes((root / "config.yaml").read_bytes())
        return pipeline(task, model=temp_dir, device=device)


def main() -> int:
    parser = argparse.ArgumentParser(description="Speaker diarization with FunASR cam++.")
    parser.add_argument("--audio", required=True, help="Input audio file path.")
    parser.add_argument("--out", default=None, help="Optional JSON output path for turns.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    parser.add_argument("--model", default="iic/speech_campplus_speaker-diarization_common")
    parser.add_argument("--local-models", nargs=4, metavar=("CLUSTER", "SPEAKER", "CHANGE", "VAD"))
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=6,
        help="Oracle speaker count passed to the clusterer (default 6; 0 = fully automatic).",
    )
    args = parser.parse_args()

    try:
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
    except ImportError as exc:
        return emit_error(f"modelscope is not available in this Python environment: {exc}", 42)

    try:
        if args.local_models:
            diarization = load_local_pipeline(pipeline, Tasks.speaker_diarization, args.local_models, args.device)
        else:
            diarization = pipeline(Tasks.speaker_diarization, model=args.model, device=args.device)
    except Exception as exc:
        return emit_error(f"Failed to load diarization model: {exc}", 42)
    if os.environ.get("SUBTITLE_MODEL_METRICS") == "1":
        report_progress({"event": "model-device", "device": args.device})
    progress = attach_progress(diarization)

    try:
        result = diarization(args.audio, oracle_num=args.max_speakers) if args.max_speakers else diarization(args.audio)
    except Exception as exc:
        return emit_error(f"Diarization failed: {exc}", 47)

    # Probed up front so the s/ms unit decision in extract_turns can compare
    # the furthest turn end against the real media duration.
    audio_seconds = probe_media_seconds(args.audio)
    turns = extract_turns(result, audio_seconds)

    # Fully automatic clustering collapses to a single speaker on long audio.
    # When that happens past the 3-minute mark, retry once with an oracle
    # count: over-splitting speakers is a usable failure mode, one lumped
    # speaker is not.
    if not args.max_speakers and len({turn["speaker"] for turn in turns}) <= 1:
        audio_seconds = probe_audio_seconds(args.audio, turns)
        if audio_seconds > 180:
            print(
                f"diarize_funasr: auto mode found a single speaker on {audio_seconds:.0f}s of audio; "
                "retrying with oracle_num=6",
                file=sys.stderr,
                flush=True,
            )
            try:
                progress.reset()
                retry = diarization(args.audio, oracle_num=6)
            except Exception as exc:
                return emit_error(f"Diarization failed: {exc}", 47)
            retry_turns = extract_turns(retry, audio_seconds)
            if retry_turns:
                turns = retry_turns

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"turns": turns}, handle, ensure_ascii=False)
    print(json.dumps({"ok": True, "turns": turns, "speakerCount": len({t["speaker"] for t in turns})}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
