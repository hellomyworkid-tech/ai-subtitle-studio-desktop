// FunASR recognition and FunASR (cam++) diarization can start together
// (diarization overlapped with ASR). On first use both created the same
// .venv-funasr and pip-installed into it at once. They now share one
// in-flight setup.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-funasr-single-flight-test-"));

const { ensureFunAsrRuntime } = require("../server.js");

test("concurrent FunASR setups share one venv creation and install", async () => {
  const calls = [];
  const deps = {
    ensurePython: async (taskId) => {
      calls.push(`python:${taskId}`);
      await new Promise((resolve) => setTimeout(resolve, 30));
      return "/venv/bin/python";
    },
    ensureDeps: async (pythonPath) => {
      calls.push(`deps:${pythonPath}`);
      await new Promise((resolve) => setTimeout(resolve, 30));
    }
  };
  const [asr, diarization] = await Promise.all([ensureFunAsrRuntime("task", deps), ensureFunAsrRuntime("task", deps)]);
  assert.equal(asr, "/venv/bin/python");
  assert.equal(diarization, "/venv/bin/python");
  assert.deepEqual(calls, ["python:task", "deps:/venv/bin/python"]);
  // Settled: a later run checks again (cheap when the sentinel is fresh).
  await ensureFunAsrRuntime("later", deps);
  assert.equal(calls.length, 4);
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  assert.equal((source.match(/const pythonPath = await ensureFunAsrRuntime\(taskId\);/g) || []).length, 2);
});

test("a failed setup is not cached: the next call retries", async () => {
  let attempts = 0;
  const deps = {
    ensurePython: async () => {
      attempts += 1;
      if (attempts === 1) {
        throw new Error("network down");
      }
      return "/venv/bin/python";
    },
    ensureDeps: async () => {}
  };
  await assert.rejects(ensureFunAsrRuntime("task", deps), /network down/);
  assert.equal(await ensureFunAsrRuntime("task", deps), "/venv/bin/python");
});
