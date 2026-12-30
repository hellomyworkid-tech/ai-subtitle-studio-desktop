"""FunASR Paraformer (Chinese) ASR adapter.

Runs Paraformer-large(zh) + FSMN-VAD + CT-Punc and writes subtitles in the
exact format the app's pipeline expects from a sentence-mode engine:
- an SRT file (--out), LF line endings like transcribe.py
- a sidecar JSON (--json-out) with schema ai-subtitle-studio.transcript.v1,
  sentenceMode=true, so the downstream correction/translation pipeline treats
  it just like the faster-whisper-xxl --sentence output (no LLM re-split).

Chinese-only by design: Paraformer's accuracy edge is on Mandarin, and it
collapses on code-switched English, so the server only routes zh audio here.

Exit codes (aligned with transcribe.py):
  0   success
  2   CLI usage error (argparse)
  42  dependency missing or model load failure (funasr not installed, or
      AutoModel initialization failed — usually a model download/dependency
      problem; transcribe.py reserves 42 for missing pip packages)
  43  no speech recognized (empty text) — same meaning as transcribe.py's 43
  44  transcription runtime failure (model.generate raised)
  46  no usable subtitle cues produced
  47  audio duration unavailable (not a readable WAV, and ffprobe missing or
      failed) — refused to fabricate a subtitle timeline
"""

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

# Quiet FunASR/modelscope/jieba chatter and tqdm bars so the task log stays
# readable (their ANSI progress bars otherwise render as garbage).
logging.getLogger().setLevel(logging.ERROR)
os.environ.setdefault("MODELSCOPE_LOG_LEVEL", "40")
os.environ.setdefault("TQDM_DISABLE", "1")


def configure_stream_encoding():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def log(message):
    print(message, file=sys.stderr, flush=True)


def format_srt_time(ms):
    ms = max(0, int(round(ms)))
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


PUNCT = set("，。！？、；：,.!?;:… ")
SENT_END = set("。！？?!…")
SOFT_CUT = set("，、,；;：:")

MIN_CUE_MS = 200
DIALOGUE_PAUSE_MS = 350


def wav_duration_ms(path):
    try:
        with wave.open(path, "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate() or 16000
            return int((frames / float(rate)) * 1000)
    except Exception:
        return 0


def find_ffprobe():
    """Locate ffprobe: FFMPEG_PATH env (ffmpeg binary path or its directory)
    first, then PATH, then next to a PATH-resolved ffmpeg."""
    names = ("ffprobe.exe", "ffprobe") if os.name == "nt" else ("ffprobe",)
    candidate = os.environ.get("FFMPEG_PATH", "").strip()
    if candidate:
        base = Path(candidate)
        directory = base if base.is_dir() else base.parent
        for name in names:
            probe = directory / name
            if probe.is_file():
                return str(probe)
    probe = shutil.which("ffprobe")
    if probe:
        return probe
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        for name in names:
            probe = Path(ffmpeg).parent / name
            if probe.is_file():
                return str(probe)
    return None


def ffprobe_duration_ms(path):
    """Container duration via ffprobe; None when the binary or probe fails."""
    probe = find_ffprobe()
    if not probe:
        return None
    try:
        completed = subprocess.run(
            [probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    try:
        seconds = float(str(completed.stdout).strip())
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return int(seconds * 1000)


def audio_duration_ms(path):
    """Duration in ms: WAV header fast path, ffprobe for other containers.

    None means "unknown": the caller must fail loudly instead of letting cues
    pretend 200ms per character (the old total_ms=0 fallback).
    """
    duration = wav_duration_ms(path)
    if duration > 0:
        return duration
    return ffprobe_duration_ms(path)


# paraformer-zh timestamps: one per Chinese character or digit, and ONE per
# English word — funasr's sentence_postprocess merges a word's BPE pieces
# (abbr_dispose likewise joins spelled-out letters). Punctuation from the
# punctuation model and any other symbol (“”《》—～%) carry none. Consuming
# one per character drifted every cue after the first English word.
TIMED_PIECE_RE = re.compile(r"[A-Za-z\u00c0-\u024f]+(?:'[A-Za-z\u00c0-\u024f]+)*|.", re.S)


def timed_pieces(text):
    """(piece, has_timestamp) pairs that re-join to text, in order."""
    for match in TIMED_PIECE_RE.finditer(text):
        piece = match.group(0)
        if len(piece) > 1 or piece.isalpha() and piece.isascii():
            yield piece, True
        else:
            yield piece, "\u4e00" <= piece <= "\u9fff" or "0" <= piece <= "9"


def non_punct_len(chars):
    return sum(1 for ch in chars if ch not in PUNCT)


def build_cues(text, timestamp, max_chars, total_ms, dialogue=False):
    """Split punctuated text into subtitle cues using per-token timestamps.

    Each Chinese character, digit or English word consumes one timestamp
    entry (timed_pieces). Cut at sentence-final punctuation always, at a soft punctuation
    once past the length target, and hard-cut past 1.5x as a backstop.
    Returned cues are monotonic: every cue starts at/after the previous cue's
    end and runs for at least MIN_CUE_MS.
    """
    cues = []
    cur_chars = []
    cur_start = None
    cur_end = None
    ts_index = 0
    ts_count = len(timestamp)

    def flush():
        nonlocal cur_chars, cur_start, cur_end
        cleaned = "".join(cur_chars).strip().strip("，、,；; ").strip()
        if cleaned and cur_start is not None and cur_end is not None:
            cues.append([cur_start, cur_end, cleaned])
        cur_chars = []
        cur_start = None
        cur_end = None

    for piece, timed in timed_pieces(text):
        if timed:
            if ts_index < ts_count:
                start_ms, end_ms = timestamp[ts_index][0], timestamp[ts_index][1]
                ts_index += 1
            else:
                start_ms = cur_end if cur_end is not None else 0
                end_ms = start_ms + MIN_CUE_MS
            # VAD can return multiple turns in a single punctuated result.
            # Preserve a real pause even if the punctuator omitted a stop.
            if dialogue and cur_end is not None and start_ms - cur_end >= DIALOGUE_PAUSE_MS:
                flush()
            if cur_start is None:
                cur_start = start_ms
            cur_end = end_ms
        cur_chars.extend(piece)
        ch = piece[-1]

        reached = non_punct_len(cur_chars)
        if ch in SENT_END:
            flush()
        elif ch in SOFT_CUT and reached >= max_chars:
            flush()
        elif reached >= int(max_chars * 1.4):
            # Hard backstop for long runs with no punctuation to cut at.
            flush()

    flush()

    # Fallback: no usable timestamps — spread by character proportion so the
    # cues at least have monotonic, plausible timing.
    if not timestamp and cues and total_ms > 0:
        total_chars = sum(non_punct_len(list(text_part)) for _, _, text_part in cues) or 1
        cursor = 0
        for cue in cues:
            share = non_punct_len(list(cue[2])) / total_chars
            cue[0] = int(cursor)
            cursor += share * total_ms
            cue[1] = int(cursor)
    return ensure_monotonic_cues(cues)


def ensure_monotonic_cues(cues):
    """Force non-overlapping, monotonically increasing cue timings.

    Multi-segment FunASR results can carry per-segment timestamps that restart
    near zero; clamp each cue to start no earlier than the previous cue's end
    and to last at least MIN_CUE_MS.
    """
    fixed = []
    previous_end = 0
    for start_ms, end_ms, cue_text in cues:
        start_ms = max(int(start_ms), fixed[-1][0] if fixed else 0)
        if fixed and start_ms < previous_end:
            start_ms = previous_end
        end_ms = max(int(end_ms), start_ms + MIN_CUE_MS)
        fixed.append([start_ms, end_ms, cue_text])
        previous_end = end_ms
    return fixed


def combine_funasr_result_items(result):
    """Concatenate text/timestamps from every FunASR result item.

    With VAD enabled FunASR may return one item per VAD segment; reading only
    result[0] silently drops the rest of the audio.
    """
    texts = []
    timestamp = []
    for item in result or []:
        item = item or {}
        piece = str(item.get("text", "")).strip()
        if piece:
            texts.append(piece)
        timestamp.extend(item.get("timestamp") or [])
    return "".join(texts).strip(), timestamp


def build_word_entries(text, timestamp):
    """Char-level word entries ([{text,start,end}], seconds) from timestamps."""
    words = []
    ts_index = 0
    ts_count = len(timestamp)
    for piece, timed in timed_pieces(text):
        if not timed:
            continue
        if ts_index >= ts_count:
            break
        start_ms, end_ms = timestamp[ts_index][0], timestamp[ts_index][1]
        ts_index += 1
        words.append({
            "text": piece,
            "start": round(start_ms / 1000.0, 3),
            "end": round(end_ms / 1000.0, 3),
        })
    return words


def build_sidecar_payload(segments, words):
    return {
        "schema": "ai-subtitle-studio.transcript.v1",
        "engine": "funasr-paraformer",
        "sentenceMode": True,
        "language": "zh",
        "segments": segments,
        "words": words,
    }


def build_segment_entries(cues):
    segments = []
    for index, (start_ms, end_ms, cue_text) in enumerate(cues, start=1):
        segments.append({
            "id": index,
            "start": round(start_ms / 1000.0, 3),
            "end": round(end_ms / 1000.0, 3),
            "sourceText": cue_text,
            "text": cue_text,
        })
    return segments


def render_srt(cues):
    """LF line endings, matching transcribe.py's SRT writer."""
    blocks = []
    for index, (start_ms, end_ms, cue_text) in enumerate(cues, start=1):
        blocks.append(f"{index}\n{format_srt_time(start_ms)} --> {format_srt_time(end_ms)}\n{cue_text}\n")
    return "\n".join(blocks)


def main():
    configure_stream_encoding()
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True, help="Output SRT path.")
    parser.add_argument("--json-out", required=True, help="Sidecar JSON path.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    parser.add_argument("--dialogue", action="store_true", help="Use shorter VAD endpoints for speaker separation.")
    parser.add_argument("--max-chars", type=int, default=20, help="Soft cue length (CJK chars).")
    parser.add_argument("--hotwords", default="", help="Space-separated bias terms.")
    args = parser.parse_args()

    # Resolve the real duration up front: cheap, and it fails fast instead of
    # loading multi-GB models only to discover the timeline cannot be timed.
    # A non-WAV input with no working ffprobe must not fall back to the old
    # "200ms per character" fabrication.
    total_ms = audio_duration_ms(args.audio)
    if total_ms is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Could not determine audio duration for {args.audio!r} "
                        "(not a readable WAV, and ffprobe is unavailable or failed); "
                        "refusing to fabricate a subtitle timeline."
                    ),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 47

    try:
        from funasr import AutoModel
    except ImportError:
        print(
            json.dumps({"ok": False, "error": "funasr is not installed."}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 42

    log("FunASR: loading Paraformer-zh + FSMN-VAD + CT-Punc")
    try:
        model = AutoModel(
            model="paraformer-zh",
            vad_model="fsmn-vad",
            **({"vad_kwargs": {"max_end_silence_time": DIALOGUE_PAUSE_MS}} if args.dialogue else {}),
            punc_model="ct-punc",
            device=args.device,
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
        )
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"FunASR model load failed: {error}"}, ensure_ascii=False), file=sys.stderr)
        return 42

    log("FunASR: model ready, transcribing")
    if os.environ.get("SUBTITLE_MODEL_METRICS") == "1":
        print(json.dumps({"event": "model-device", "device": args.device, "duration": total_ms / 1000}),
              file=sys.stderr, flush=True)
    generate_kwargs = {"input": args.audio, "batch_size_s": 300, "disable_pbar": True}
    if args.hotwords.strip():
        generate_kwargs["hotword"] = args.hotwords.strip()
    try:
        result = model.generate(**generate_kwargs)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"FunASR transcription failed: {error}"}, ensure_ascii=False), file=sys.stderr)
        return 44

    text, timestamp = combine_funasr_result_items(result)
    if not text:
        print(json.dumps({"ok": False, "error": "FunASR produced empty text."}, ensure_ascii=False), file=sys.stderr)
        return 43

    cues = build_cues(text, timestamp, args.max_chars, total_ms, dialogue=args.dialogue)
    if not cues:
        print(json.dumps({"ok": False, "error": "FunASR produced no cues."}, ensure_ascii=False), file=sys.stderr)
        return 46

    srt_text = render_srt(cues)
    segments = build_segment_entries(cues)

    Path(args.out).write_text(srt_text, encoding="utf-8")

    words = build_word_entries(text, timestamp)
    sidecar = build_sidecar_payload(segments, words)
    sidecar["duration"] = total_ms / 1000
    if args.dialogue:
        sidecar["dialoguePauseMs"] = DIALOGUE_PAUSE_MS
    with open(args.json_out, "w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, ensure_ascii=False)

    log(f"FunASR: recognition complete, {len(segments)} segments")
    print(json.dumps({"ok": True, "segmentCount": len(segments)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
