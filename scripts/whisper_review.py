"""Offline second listen to short language switches using an installed model."""
import json
import sys
import wave
from pathlib import Path


def review(model_dir, audio, windows, device):
    import numpy as np

    if device == "mlx":
        if not all((Path(model_dir) / name).is_file() for name in ("config.json", "weights.npz")):
            raise ValueError("local MLX model missing")
        import mlx_whisper

        print(json.dumps({"event": "model-device", "device": "mlx"}), file=sys.stderr, flush=True)

        def listen(clip):
            result = mlx_whisper.transcribe(clip, path_or_hf_repo=model_dir, language="zh",
                                            temperature=0.0, condition_on_previous_text=False, verbose=None)
            return "".join(s["text"].strip() for s in result["segments"] if s["no_speech_prob"] < 0.65)
    else:
        from faster_whisper import WhisperModel

        if not (Path(model_dir) / "model.bin").is_file():
            raise ValueError("local model missing")
        model = WhisperModel(model_dir, device=device, compute_type="int8_float16" if device == "cuda" else "int8",
                             cpu_threads=6, local_files_only=True)

        def listen(clip):
            segments, _ = model.transcribe(clip, language="zh", beam_size=3, temperature=0.0,
                                           condition_on_previous_text=False)
            return "".join(s.text.strip() for s in segments if s.no_speech_prob < 0.65)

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
                    samples.append(listen(clip))
            answers.append(samples)
    return answers


if __name__ == "__main__":
    args = (sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
    device = sys.argv[4] if sys.argv[4:] in (["cuda"], ["mlx"]) else "cpu"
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
