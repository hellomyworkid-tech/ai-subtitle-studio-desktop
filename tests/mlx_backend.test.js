// Built-in Whisper engine on Apple Silicon (MLX):
//   - backend choice: mlx on macOS arm64, faster-whisper elsewhere; the
//     ASR_BUILTIN_BACKEND env var overrides
//   - model layout per backend: data/models/mlx-whisper-<id> with config.json +
//     weights.npz vs faster-whisper-<id>; each backend only counts its own files
//   - transcribe/download arguments carry --backend mlx --segmentation sentence
//     / --format mlx, and the faster-whisper arguments stay exactly as before
//   - CPU diarization overlaps MLX (GPU) recognition
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-mlx-backend-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;
delete process.env.ASR_BUILTIN_BACKEND;
delete process.env.SUBTITLE_OVERLAP_DIARIZATION;

const {
  getBuiltinAsrBackend,
  getLocalWhisperModelDir,
  hasDownloadedWhisperModel,
  resolveWhisperModelForRuntime,
  buildBuiltinTranscribeArgs,
  buildWhisperDownloadArgs,
  canOverlapDiarizationWithAsr
} = require("../server.js");

const MODELS_DIR = path.join(APP_DATA_DIR, "models");

function withBackend(backend, fn) {
  const saved = process.env.ASR_BUILTIN_BACKEND;
  process.env.ASR_BUILTIN_BACKEND = backend;
  try {
    return fn();
  } finally {
    if (saved === undefined) {
      delete process.env.ASR_BUILTIN_BACKEND;
    } else {
      process.env.ASR_BUILTIN_BACKEND = saved;
    }
  }
}

// Sparse files: the completeness check reads sizes, not bytes.
function fakeModelDir(dirName, files) {
  const dir = path.join(MODELS_DIR, dirName);
  fs.mkdirSync(dir, { recursive: true });
  for (const [name, bytes] of Object.entries(files)) {
    const filePath = path.join(dir, name);
    fs.writeFileSync(filePath, "");
    fs.truncateSync(filePath, bytes);
  }
  return dir;
}

test("Apple Silicon runs the built-in engine on MLX; everything else on faster-whisper", () => {
  const expected = process.platform === "darwin" && process.arch === "arm64" ? "mlx" : "faster-whisper";
  assert.equal(getBuiltinAsrBackend(), expected);
  assert.equal(withBackend("faster-whisper", getBuiltinAsrBackend), "faster-whisper");
  assert.equal(withBackend("mlx", getBuiltinAsrBackend), "mlx");
  assert.equal(withBackend("bogus", getBuiltinAsrBackend), expected);
});

test("each backend has its own model dir and only counts its own weights", () => {
  withBackend("mlx", () => {
    assert.equal(getLocalWhisperModelDir("tiny"), path.join(MODELS_DIR, "mlx-whisper-tiny"));
    assert.equal(hasDownloadedWhisperModel("tiny"), false);
    // Not downloaded locally: mlx resolves the Hugging Face repo, never a bare
    // faster-whisper name.
    assert.equal(resolveWhisperModelForRuntime("tiny"), "mlx-community/whisper-tiny-mlx");
    // CTranslate2 weights do not satisfy the MLX engine.
    fakeModelDir("faster-whisper-tiny", { "model.bin": 75 * 1024 * 1024, "config.json": 10, "tokenizer.json": 10 });
    assert.equal(hasDownloadedWhisperModel("tiny"), false);
    const mlxDir = fakeModelDir("mlx-whisper-tiny", { "config.json": 268, "weights.npz": 71 * 1024 * 1024 });
    assert.equal(hasDownloadedWhisperModel("tiny"), true);
    assert.equal(resolveWhisperModelForRuntime("tiny"), mlxDir);
  });
  withBackend("faster-whisper", () => {
    assert.equal(getLocalWhisperModelDir("tiny"), path.join(MODELS_DIR, "faster-whisper-tiny"));
    assert.equal(hasDownloadedWhisperModel("tiny"), true);
    assert.equal(resolveWhisperModelForRuntime("tiny"), path.join(MODELS_DIR, "faster-whisper-tiny"));
    assert.equal(hasDownloadedWhisperModel("base"), false);
    assert.equal(resolveWhisperModelForRuntime("base"), "base");
  });
  // A truncated MLX download (weights below the model's minimum) is incomplete.
  withBackend("mlx", () => {
    fakeModelDir("mlx-whisper-base", { "config.json": 268, "weights.npz": 10 * 1024 * 1024 });
    assert.equal(hasDownloadedWhisperModel("base"), false);
  });
});

// The packaged app points the Python child's Hugging Face cache at
// data/.hf-cache, while the server also counts models in the other caches
// it knows (~/.cache/huggingface/hub, ...). A model found only there used to
// reach the child as a repo id, so mlx-whisper downloaded all 2.9 GB again,
// silently, under "Model loaded" (packaged app, 2026-10-31). The child must
// get the files the server counted.
test("a model found in another Hugging Face cache runs from those files, not a fresh download", (t) => {
  const savedHubCache = process.env.HF_HUB_CACHE;
  const savedLegacyCache = process.env.HUGGINGFACE_HUB_CACHE;
  t.after(() => {
    for (const [name, value] of [["HF_HUB_CACHE", savedHubCache], ["HUGGINGFACE_HUB_CACHE", savedLegacyCache]]) {
      if (value === undefined) {
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }
  });
  // The child's own cache: empty.
  process.env.HF_HUB_CACHE = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-child-hub-"));
  const otherCache = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-other-hub-"));
  process.env.HUGGINGFACE_HUB_CACHE = otherCache;
  const snapshot = (repoDir, files) => {
    const dir = path.join(otherCache, repoDir, "snapshots", "0123abcd");
    fs.mkdirSync(dir, { recursive: true });
    for (const [name, bytes] of Object.entries(files)) {
      fs.writeFileSync(path.join(dir, name), "");
      fs.truncateSync(path.join(dir, name), bytes);
    }
    return dir;
  };
  withBackend("mlx", () => {
    const dir = snapshot("models--mlx-community--whisper-small-mlx", { "config.json": 268, "weights.npz": 480 * 1024 * 1024 });
    assert.equal(hasDownloadedWhisperModel("small"), true);
    assert.equal(resolveWhisperModelForRuntime("small"), dir);
  });
  withBackend("faster-whisper", () => {
    const dir = snapshot("models--Systran--faster-whisper-small", { "model.bin": 480 * 1024 * 1024, "config.json": 10, "tokenizer.json": 10 });
    assert.equal(hasDownloadedWhisperModel("small"), true);
    assert.equal(resolveWhisperModelForRuntime("small"), dir);
  });
});

test("transcribe.py arguments: --backend mlx only for MLX, faster-whisper unchanged", () => {
  const asrConfig = {
    model: "large-v2",
    computeType: "auto",
    vadFilter: true,
    vadSilenceMs: 500,
    vadThreshold: 0.4,
    vadMethod: "silero_v4",
    wordTimestamps: true,
    denoiseMode: "off",
    language: "ja"
  };
  const base = { audioPath: "/a.wav", transcriptPath: "/t.srt", transcriptJsonPath: "/t.segments.json", asrConfig, promptTerms: "星見野" };
  const cpuArgs = buildBuiltinTranscribeArgs({ ...base, backend: "faster-whisper", device: "cpu", model: "/m/faster-whisper-large-v2" });
  assert.deepEqual(cpuArgs.slice(1), [
    "--audio", "/a.wav",
    "--out", "/t.srt",
    "--json-out", "/t.segments.json",
    "--model", "/m/faster-whisper-large-v2",
    "--device", "cpu",
    "--compute-type", "auto",
    "--vad-min-silence-duration-ms", "500",
    "--vad-threshold", "0.4",
    "--vad-method", "silero_v4",
    "--language", "ja",
    "--prompt-terms", "星見野"
  ]);
  assert.match(cpuArgs[0], /transcribe\.py$/);
  const mlxArgs = buildBuiltinTranscribeArgs({ ...base, backend: "mlx", device: "mlx", model: "/m/mlx-whisper-large-v2" });
  assert.deepEqual(mlxArgs.slice(mlxArgs.indexOf("--backend"), mlxArgs.indexOf("--backend") + 2), ["--backend", "mlx"]);
  // MLX transcripts take the sentence-mode pipeline (Whisper segments as cues).
  assert.deepEqual(mlxArgs.slice(mlxArgs.indexOf("--segmentation"), mlxArgs.indexOf("--segmentation") + 2), ["--segmentation", "sentence"]);
  assert.ok(!cpuArgs.includes("--segmentation"));
  // Speech decoded in VAD windows (<= 30 s, pauses <= 1 s): no looping failed decodes.
  assert.deepEqual(mlxArgs.slice(mlxArgs.indexOf("--vad-decode"), mlxArgs.indexOf("--vad-decode") + 2), ["--vad-decode", "windows"]);
  assert.ok(!cpuArgs.includes("--vad-decode"));
  assert.equal(mlxArgs[mlxArgs.indexOf("--model") + 1], "/m/mlx-whisper-large-v2");
  assert.ok(!cpuArgs.includes("--backend"));
});

test("model download arguments: --format mlx only for MLX", () => {
  const runtime = { device: "cpu", computeType: "auto" };
  const mlxArgs = withBackend("mlx", () => buildWhisperDownloadArgs("large-v2", runtime));
  assert.deepEqual(mlxArgs.slice(1), [
    "--model", "large-v2",
    "--local-dir", path.join(MODELS_DIR, "mlx-whisper-large-v2"),
    "--device", "cpu",
    "--compute-type", "auto",
    "--format", "mlx"
  ]);
  const cpuArgs = withBackend("faster-whisper", () => buildWhisperDownloadArgs("large-v2", runtime));
  assert.deepEqual(cpuArgs.slice(1), [
    "--model", "large-v2",
    "--local-dir", path.join(MODELS_DIR, "faster-whisper-large-v2"),
    "--device", "cpu",
    "--compute-type", "auto"
  ]);
});

test("CPU diarization runs alongside MLX recognition (the GPU does the ASR)", async () => {
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "funasr" }, "mlx"), true);
  assert.equal(
    await canOverlapDiarizationWithAsr({ diarizationEngine: "pyannote" }, "mlx", { resolveDiarizationDevice: () => "cpu" }),
    true
  );
});
