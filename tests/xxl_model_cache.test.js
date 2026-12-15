// Windows parity for 58ff206 (reuse models from any known Hugging Face cache):
// faster-whisper-XXL expects `<model_dir>/faster-whisper-<id>`. When a model
// exists only in a Hugging Face hub cache (~/.cache/huggingface/hub,
// data/.hf-cache/hub, ...), hasDownloadedWhisperModel() already reports it as
// downloaded, so findXxlModelDir() / resolveXxlAsr() must surface that cached
// snapshot to XXL instead of returning "" and silently dropping to the slower
// built-in Python engine.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-cache-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;
process.env.ASR_BUILTIN_BACKEND = "faster-whisper";

const server = require("../server.js");

function makeSparseFiles(dir, files) {
  fs.mkdirSync(dir, { recursive: true });
  for (const [name, bytes] of Object.entries(files)) {
    const filePath = path.join(dir, name);
    fs.writeFileSync(filePath, "");
    fs.truncateSync(filePath, bytes);
  }
  return dir;
}

const COMPLETE_SMALL_FILES = {
  "model.bin": 480 * 1024 * 1024,
  "config.json": 128,
  "tokenizer.json": 128
};

test("XXL reuses a complete Whisper model found only in a Hugging Face cache", (t) => {
  const savedHub = process.env.HF_HUB_CACHE;
  const savedLegacy = process.env.HUGGINGFACE_HUB_CACHE;
  const savedExe = process.env.FASTER_WHISPER_XXL_PATH;
  const otherCache = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-hf-hub-"));
  const emptyHub = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-empty-hub-"));
  const fakeExe = path.join(APP_DATA_DIR, "fake-xxl.exe");
  fs.writeFileSync(fakeExe, "");
  t.after(() => {
    for (const [key, val] of [
      ["HF_HUB_CACHE", savedHub],
      ["HUGGINGFACE_HUB_CACHE", savedLegacy],
      ["FASTER_WHISPER_XXL_PATH", savedExe]
    ]) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
    fs.rmSync(otherCache, { recursive: true, force: true });
    fs.rmSync(emptyHub, { recursive: true, force: true });
  });

  process.env.HF_HUB_CACHE = emptyHub;
  process.env.HUGGINGFACE_HUB_CACHE = otherCache;
  process.env.FASTER_WHISPER_XXL_PATH = fakeExe;

  const snapDir = makeSparseFiles(
    path.join(otherCache, "models--Systran--faster-whisper-small", "snapshots", "deadbeef"),
    COMPLETE_SMALL_FILES
  );

  assert.equal(server.hasDownloadedWhisperModel("small", "faster-whisper"), true);
  const resolvedDir = server.findXxlModelDir("small");
  assert.ok(resolvedDir, "findXxlModelDir should find the HF-cached snapshot");
  const linkedModelDir = path.join(resolvedDir, "faster-whisper-small");
  assert.equal(fs.realpathSync(linkedModelDir), fs.realpathSync(snapDir));
  assert.ok(fs.existsSync(path.join(linkedModelDir, "model.bin")));

  if (process.platform === "win32") {
    const xxl = server.resolveXxlAsr({ model: "small" });
    assert.ok(xxl, "resolveXxlAsr should resolve using the linked HF snapshot");
    assert.equal(xxl.modelDir, resolvedDir);
  }
});

test("an incomplete local data/models/faster-whisper-<id> does not shadow a complete HF snapshot", (t) => {
  const savedHub = process.env.HF_HUB_CACHE;
  const savedLegacy = process.env.HUGGINGFACE_HUB_CACHE;
  const otherCache = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-hf-shadow-"));
  t.after(() => {
    if (savedHub === undefined) delete process.env.HF_HUB_CACHE;
    else process.env.HF_HUB_CACHE = savedHub;
    if (savedLegacy === undefined) delete process.env.HUGGINGFACE_HUB_CACHE;
    else process.env.HUGGINGFACE_HUB_CACHE = savedLegacy;
    fs.rmSync(otherCache, { recursive: true, force: true });
    fs.rmSync(path.join(APP_DATA_DIR, "models", "faster-whisper-tiny"), { recursive: true, force: true });
  });

  process.env.HF_HUB_CACHE = otherCache;
  delete process.env.HUGGINGFACE_HUB_CACHE;

  // Truncated/empty dir in data/models
  fs.mkdirSync(path.join(APP_DATA_DIR, "models", "faster-whisper-tiny"), { recursive: true });
  // Complete snapshot in HF cache
  const snapDir = makeSparseFiles(
    path.join(otherCache, "models--Systran--faster-whisper-tiny", "snapshots", "cafebabe"),
    { "model.bin": 75 * 1024 * 1024, "config.json": 64, "tokenizer.json": 64 }
  );

  const resolvedDir = server.findXxlModelDir("tiny");
  assert.ok(resolvedDir, "should fall through to the complete HF snapshot");
  assert.equal(fs.realpathSync(path.join(resolvedDir, "faster-whisper-tiny")), fs.realpathSync(snapDir));
});

test("re-linking updates an existing junction/symlink when the HF snapshot changes without deleting target files", (t) => {
  const savedHub = process.env.HF_HUB_CACHE;
  const savedLegacy = process.env.HUGGINGFACE_HUB_CACHE;
  const cacheA = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-snap-a-"));
  const cacheB = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-snap-b-"));
  t.after(() => {
    if (savedHub === undefined) delete process.env.HF_HUB_CACHE;
    else process.env.HF_HUB_CACHE = savedHub;
    if (savedLegacy === undefined) delete process.env.HUGGINGFACE_HUB_CACHE;
    else process.env.HUGGINGFACE_HUB_CACHE = savedLegacy;
    fs.rmSync(cacheA, { recursive: true, force: true });
    fs.rmSync(cacheB, { recursive: true, force: true });
  });

  const snapA = makeSparseFiles(
    path.join(cacheA, "models--Systran--faster-whisper-base", "snapshots", "1111aaaa"),
    { "model.bin": 145 * 1024 * 1024, "config.json": 64, "tokenizer.json": 64 }
  );
  const snapB = makeSparseFiles(
    path.join(cacheB, "models--Systran--faster-whisper-base", "snapshots", "2222bbbb"),
    { "model.bin": 145 * 1024 * 1024, "config.json": 64, "tokenizer.json": 64 }
  );

  delete process.env.HUGGINGFACE_HUB_CACHE;
  process.env.HF_HUB_CACHE = cacheA;
  const dirA = server.findXxlModelDir("base");
  assert.equal(fs.realpathSync(path.join(dirA, "faster-whisper-base")), fs.realpathSync(snapA));

  process.env.HF_HUB_CACHE = cacheB;
  const dirB = server.findXxlModelDir("base");
  assert.equal(fs.realpathSync(path.join(dirB, "faster-whisper-base")), fs.realpathSync(snapB));
  // Replacing the link must never delete files inside the previous snapshot!
  assert.ok(fs.existsSync(path.join(snapA, "model.bin")));
});

test.after(() => {
  fs.rmSync(APP_DATA_DIR, { recursive: true, force: true });
});
