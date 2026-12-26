#!/usr/bin/env python3
"""Speaker diarization via pyannote.audio (gated HF models, pipeline default 3.1).

Pinned dependency combo (Windows-safe, installed by server.js ensurePyannoteDependencies
into its own Python 3.12 venv — do NOT upgrade casually):
  torch==2.5.1 + torchaudio==2.5.1 (cpu or cu121 wheels; torchaudio 2.11 lost APIs
  pyannote 3.x needs), pyannote.audio==3.4.0 (the 4.x line drags in speechbrain/k2
  which break on Windows), huggingface_hub==0.25.2 (newer releases reject the
  use_auth_token path pyannote 3.4.0 relies on), soundfile.
  Exception: on Blackwell GPUs (RTX 50, sm_120) the cu121 build has no kernels
  for the arch, so server.js installs torch/torchaudio==2.7.1 from the cu128
  index instead (see PYANNOTE_TORCH_PACKAGES in server.js); a failed CUDA move
  falls back to CPU at runtime (move_pipeline_to_device).

Environment:
  PYANNOTE_CACHE - pyannote model cache directory. Point it at the HF hub cache
               (~/.cache/huggingface/hub): the sha refs+snapshots layout our
               predownload writes is the same one huggingface_hub uses.
  Model loading is offline only. Obtain gated files with download_pyannote_model.py.

Contract with server.js (same as diarize_funasr.py):
  - final stdout line: {"ok": true, "turns": [{"speaker": 0, "start": s, "end": e}, ...],
                        "deviceUsed": "cuda"|"cpu"}
  - non-fatal warnings: {"event": "asr-warning", "code": ..., "message": ...} on stderr
    (same machine-line contract as transcribe.py — must NOT carry ok:false, which
    the caller treats as a terminal process error)
  - errors: {"ok": false, "error": "..."} on stderr
  - exit codes: 0 ok; 41 gated-model access denied; 42 dependency missing; 47 runtime failure; 2 usage
"""

import argparse
import json
import os
import sys

# torch >= 2.6 flips torch.load to weights_only=True, which refuses pyannote's
# checkpoints. This env var is torch's official opt-out, read inside every
# torch.load() call — unlike monkeypatching torch.load it cannot be bypassed by
# callers that pass weights_only=None explicitly (lightning_fabric's
# cloud_io._load does exactly that) or that bound the original function early.
# Set at module top, before torch is ever imported in this process.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# On Apple Silicon an operator the MPS backend lacks runs on the CPU instead
# of failing the run. Also read when torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def emit_error(message: str, code: int) -> int:
    print(json.dumps({"ok": False, "error": message}, ensure_ascii=False), file=sys.stderr, flush=True)
    return code


def report_warning(code: str, message: str) -> None:
    """Non-fatal machine-readable warning (must NOT carry ok:false — the caller
    treats any ok:false JSON line as a terminal process error). Same contract as
    transcribe.py's asr-warning line."""
    payload = {"event": "asr-warning", "code": code, "message": message}
    print(json.dumps(payload, ensure_ascii=True), file=sys.stderr, flush=True)


def report_progress(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=True), file=sys.stderr, flush=True)


# The share of a run each pyannote step takes, as overall-percent spans.
# Embedding batches dominate runtime on the GPU.
PROGRESS_STAGE_SPANS = {
    "segmentation": (0, 10),
    "embeddings": (12, 99),
}
# Clustering runs after the embeddings and reports only when it is done.
PROGRESS_DONE_STEP = "discrete_diarization"


def make_progress_hook(emit=report_progress):
    """pyannote's progress hook: hook(step_name, artifact, file=None,
    total=None, completed=None), called with completed/total while
    segmentation and embeddings run and once when a step finishes. Emits a
    diarization-progress line (overall percent, the step, its counts) at
    every whole percent, never going back."""
    state = {"percent": -1}

    def hook(step_name, step_artifact=None, file=None, total=None, completed=None):
        if step_name == PROGRESS_DONE_STEP:
            stage, percent, counts = "clustering", 100, {}
        elif step_name in PROGRESS_STAGE_SPANS:
            start, end = PROGRESS_STAGE_SPANS[step_name]
            if total and completed is not None:
                completed = max(0, min(int(completed), int(total)))
                fraction = completed / total
                counts = {"completed": completed, "total": int(total)}
            else:
                # The step's final call carries its artifact and no counts.
                fraction = 1.0 if step_artifact is not None else 0.0
                counts = {}
            stage, percent = step_name, int(start + (end - start) * fraction)
        else:
            return
        if percent <= state["percent"]:
            return
        state["percent"] = percent
        emit({"event": "diarization-progress", "stage": stage, "percent": percent, **counts})

    return hook


def move_pipeline_to_device(pipeline, torch, device: str) -> str:
    """Move the pipeline to the requested device; returns the device actually in
    use ("cuda"/"mps"/"cpu").

    A CUDA move can fail even when torch.cuda.is_available() is true — e.g. an
    RTX 50 (Blackwell, sm_120) card with cu121 wheels has no kernels for the
    arch ("no kernel image is available for execution on the device"). In that
    case warn (machine-readable, stderr) and fall back to CPU, which is slow
    but known to work, instead of failing the whole diarization run. "mps" is
    the Metal backend for Apple Silicon GPUs.
    """
    if device == "cuda":
        available = torch.cuda.is_available()
    elif device == "mps":
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        available = bool(mps and mps.is_available())
    else:
        available = False
    if not available:
        return "cpu"
    try:
        pipeline.to(torch.device(device))
        return device
    except Exception as exc:
        report_warning(
            f"pyannote-{device}-fallback-cpu",
            f"Moving the pyannote pipeline to {device.upper()} failed ({exc}); falling back to CPU.",
        )
        pipeline.to(torch.device("cpu"))
        return "cpu"


def filter_fragment_turns(turns, min_duration=0.3, max_gap=0.3):
    """Merge or drop pyannote's sub-`min_duration` speaker-turn fragments.

    pyannote emits ~10-20% micro turns (<0.3s) that are really split pieces of
    a neighbouring turn of the same speaker. A fragment is merged into an
    adjacent same-speaker turn when the gap to it is below `max_gap`
    (preferring the previous kept turn, otherwise extending the next one); a
    fragment with no such neighbour is dropped. Turns at or above
    `min_duration` pass through untouched. Pure: the input list is not
    modified, and the result stays time-sorted and non-overlapping.
    """
    items = [dict(turn) for turn in turns]
    kept = []
    for index, turn in enumerate(items):
        if turn["end"] - turn["start"] >= min_duration:
            kept.append(turn)
            continue
        if kept and kept[-1]["speaker"] == turn["speaker"] and turn["start"] - kept[-1]["end"] < max_gap:
            kept[-1]["end"] = max(kept[-1]["end"], turn["end"])
            continue
        following = items[index + 1] if index + 1 < len(items) else None
        if following and following["speaker"] == turn["speaker"] and following["start"] - turn["end"] < max_gap:
            # Extend the next turn backwards over the fragment, clamped so the
            # result cannot overlap the last kept turn. Only ever earlier: when
            # that turn is another speaker's overlapping one (pyannote reports
            # overlapped speech), the clamp must not push the start past the
            # turn's own end.
            following["start"] = min(following["start"], max(turn["start"], kept[-1]["end"] if kept else turn["start"]))
            continue
        # Isolated micro turn: drop it.
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="Speaker diarization with pyannote.audio.")
    parser.add_argument("--audio", required=True, help="Input audio file path.")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps (Apple Silicon GPU).")
    parser.add_argument("--model", default="pyannote/speaker-diarization-3.1")
    parser.add_argument("--max-speakers", type=int, default=0, help="Optional speaker count cap (0 = auto).")
    args = parser.parse_args()

    # Never let the inference SDK retry a gated fetch with implicit credentials.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT"):
        os.environ.pop(key, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        return emit_error(f"pyannote.audio is not available in this Python environment: {exc}", 42)

    # torch >= 2.6 flips torch.load to weights_only=True, which refuses older
    # checkpoints. The pyannote checkpoints contain a growing list of globals
    # (TorchVersion, then pyannote.audio.core.task.Specifications, ...), so
    # allowlisting classes one by one is a losing game. These are official
    # pyannote checkpoints downloaded over the model hub with pinned SHAs —
    # trusted source — so restore the pre-2.6 behaviour for this process.
    # The env var above is the primary switch; this wrapper is belt-and-braces.
    # NOTE: callers like lightning_fabric's cloud_io._load pass
    # weights_only=None *explicitly*, so setdefault() is NOT enough — None must
    # be overwritten too.
    if hasattr(torch, "load"):
        _torch_load = torch.load

        def _trusted_load(*load_args, **load_kwargs):
            if load_kwargs.get("weights_only") is None:
                load_kwargs["weights_only"] = False
            return _torch_load(*load_args, **load_kwargs)

        torch.load = _trusted_load

    try:
        pipeline = Pipeline.from_pretrained(args.model)
    except Exception as exc:
        message = str(exc).lower()
        if "401" in message or "403" in message or "gated" in message or "unauthorized" in message:
            return emit_error(f"Access denied to gated model {args.model}: accept the terms on its huggingface.co page first. ({exc})", 41)
        return emit_error(f"Failed to load pipeline: {exc}", 42)

    device_used = move_pipeline_to_device(pipeline, torch, args.device)
    if os.environ.get("SUBTITLE_MODEL_METRICS") == "1":
        report_progress({"event": "model-device", "device": device_used, "fallback": device_used != args.device})

    # Load the waveform in memory instead of letting pyannote decode the file:
    # torchcodec (its default decoder) needs system FFmpeg shared libs, which
    # are not guaranteed on user machines. soundfile covers WAV natively.
    try:
        import soundfile as sf

        data, sample_rate = sf.read(args.audio, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T)  # (channel, time)
    except Exception as exc:
        return emit_error(f"Failed to read audio: {exc}", 47)

    kwargs = {}
    if args.max_speakers and args.max_speakers > 0:
        kwargs["num_speakers"] = args.max_speakers
    try:
        diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=make_progress_hook(), **kwargs)
    except Exception as exc:
        if device_used not in ("mps", "cuda"):
            return emit_error(f"Diarization failed: {exc}", 47)
        # A GPU-only runtime failure (e.g. CUDA OOM / missing kernel image on
        # Windows, or an MPS op fallback miss on Apple Silicon): the CPU is slow
        # but known to work.
        gpu_label = "the Apple GPU" if device_used == "mps" else "CUDA"
        report_warning(f"pyannote-{device_used}-fallback-cpu", f"pyannote failed on {gpu_label} ({exc}); running it on the CPU.")
        if device_used == "cuda":
            try:
                if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
            except Exception:
                pass
        pipeline.to(torch.device("cpu"))
        device_used = "cpu"
        if os.environ.get("SUBTITLE_MODEL_METRICS") == "1":
            report_progress({"event": "model-device", "device": device_used, "fallback": True})
        try:
            diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=make_progress_hook(), **kwargs)
        except Exception as cpu_exc:
            return emit_error(f"Diarization failed: {cpu_exc}", 47)

    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append({"speaker_raw": str(speaker), "start": float(turn.start), "end": float(turn.end)})
    turns.sort(key=lambda t: (t["start"], t["end"]))
    speaker_ids = {}
    for turn in turns:
        name = turn.pop("speaker_raw")
        if name not in speaker_ids:
            speaker_ids[name] = len(speaker_ids)
        turn["speaker"] = speaker_ids[name]

    # Drop/merge pyannote's micro turns (<0.3s, see filter_fragment_turns) on
    # the normalized list only — the pipeline output above stays untouched.
    turns = filter_fragment_turns(turns)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"turns": turns}, handle, ensure_ascii=False)
    print(json.dumps({"ok": True, "turns": turns, "speakerCount": len({turn["speaker"] for turn in turns}), "deviceUsed": device_used}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
