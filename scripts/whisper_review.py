"""Offline second listen to short language switches using an installed model."""
import json
import sys
import wave
from pathlib import Path


def review(model_dir, audio, windows, device):
    from faster_whisper import WhisperModel
    import numpy as np

    if not (Path(model_dir) / "model.bin").is_file():
        raise ValueError("local model missing")
    model = WhisperModel(model_dir, device=device, compute_type="int8_float16" if device=="cuda" else "int8", cpu_threads=6,
                         local_files_only=True)
    answers = []
    with wave.open(audio, "rb") as stream:
        rate = stream.getframerate()
        if (rate, stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected 16k mono PCM")
        for start, end in windows[:4]:
            samples = []
            if 0 < end - start <= 3.2:
                for pad in (0.12, 0.32):
                    a = max(0, round((start - pad) * rate))
                    b = min(stream.getnframes(), round((end + pad) * rate))
                    if b <= a:
                        continue
                    stream.setpos(a)
                    clip = np.frombuffer(stream.readframes(b - a), dtype="<i2").astype("float32") / 32768
                    segments, _ = model.transcribe(clip, language="zh", beam_size=3, temperature=0.0,
                                                   condition_on_previous_text=False)
                    samples.append("".join(s.text.strip() for s in segments if s.no_speech_prob < 0.65))
            answers.append(samples)
    return answers


if __name__ == "__main__":
    args = (sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
    device = "cuda" if sys.argv[4:] == ["cuda"] else "cpu"
    try:
        answers = review(*args, device)
    except RuntimeError:
        if device != "cuda":
            raise
        answers = None
    if answers is None:
        device = "cpu"
        answers = review(*args, device)
    print(json.dumps({"ok": True, "answers": answers, "device": device}))
