// Unit tests for the XXL CUDA→CPU automatic retry (new-GPU cuBLAS failures,
// e.g. RTX 50 series / Blackwell):
//   - isCudaRuntimeError: cuBLAS/cuDNN/CUDA/NOT_SUPPORTED match, other errors don't
//   - runXxlAsrWithCudaCpuFallback: a CUDA run dying with CUBLAS_STATUS_NOT_SUPPORTED
//     is retried once with `-d cpu` (asserted on the spawned args); a successful
//     retry resolves with cpuFallback=true so the caller does NOT fall through to
//     the built-in engine; a retry failure (or a non-CUDA error, or a CPU-device
//     run) propagates without an extra attempt
//   - static wiring: the two distinct fallback warning texts live in server.js,
//     the app.js warning banner offers a 重试 entry that re-runs transcribeAudio,
//     and the subtitle-workbench header no longer parks the count pill in the
//     fixed-width actions slot
// The child process is mocked via childProcess.spawn; everything else (SRT
// parsing, transcript writing) runs for real against temp dirs.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-cuda-retry-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  isCudaRuntimeError,
  runXxlAsrWithCudaCpuFallback
} = require("../server.js");

// ---------------------------------------------------------------------------
// isCudaRuntimeError

test("isCudaRuntimeError: CUDA-class failures match, unrelated errors do not", () => {
  for (const message of [
    "faster-whisper-xxl exited with code 1. RuntimeError: cuBLAS failed with status CUBLAS_STATUS_NOT_SUPPORTED",
    "CUDA error: no kernel image is available for execution on the device",
    "cudnnConvolutionForward failed",
    "CUBLAS_STATUS_NOT_SUPPORTED when calling cublasGemmEx"
  ]) {
    assert.equal(isCudaRuntimeError(new Error(message)), true, message);
  }
  for (const message of [
    "faster-whisper-xxl timed out.",
    "Task was cancelled.",
    "faster-whisper-xxl exited with code 1. Error: some random failure",
    ""
  ]) {
    assert.equal(isCudaRuntimeError(new Error(message)), false, message);
  }
});

// ---------------------------------------------------------------------------
// Mocked faster-whisper-xxl child process

function makeFakeXxlSpawn(behavior) {
  const calls = [];
  const originalSpawn = childProcess.spawn;
  childProcess.spawn = (command, args) => {
    calls.push([...args]);
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = () => {};
    const device = args[args.indexOf("-d") + 1];
    const outputDir = args[args.indexOf("-o") + 1];
    const audioPath = args.find((arg) => /\.wav$/i.test(String(arg)));
    process.nextTick(() => behavior({ child, device, outputDir, audioPath, call: calls.length }));
    return child;
  };
  return {
    calls,
    restore() {
      childProcess.spawn = originalSpawn;
    }
  };
}

function emitCudaFailure({ child }) {
  child.stderr.emit("data", "RuntimeError: cuBLAS failed with status CUBLAS_STATUS_NOT_SUPPORTED\n");
  child.emit("close", 1);
}

function emitSuccess({ child, outputDir, audioPath }) {
  const srtPath = path.join(outputDir, `${path.parse(audioPath).name}.srt`);
  fs.writeFileSync(srtPath, "1\r\n00:00:00,000 --> 00:00:02,000\r\n你好，世界。\r\n\r\n", "utf8");
  child.stdout.emit("data", `Subtitles are written to ${srtPath}\n`);
  child.emit("close", 0);
}

function makeRunArgs(taskId) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-cuda-retry-run-"));
  const audioPath = path.join(dir, "fake-audio.wav");
  fs.writeFileSync(audioPath, "fake");
  return {
    job: { id: `job-${taskId}`, audioPath },
    asrConfig: {
      model: "faster-whisper-large-v3",
      device: "cuda",
      computeType: "float16",
      language: "zh",
      vadFilter: false,
      vadThreshold: 0.5,
      vadMethod: "",
      wordTimestamps: false
    },
    xxl: { exePath: "C:\\fake\\faster-whisper-xxl.exe", modelDir: dir, modelId: "large-v3" },
    transcriptPath: path.join(dir, "out.srt"),
    transcriptJsonPath: path.join(dir, "out.segments.json"),
    taskId
  };
}

function readTaskLog(taskId) {
  const logPath = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  return fs.existsSync(logPath) ? fs.readFileSync(logPath, "utf8") : "";
}

test("cuda cuBLAS failure retries once on CPU and completes (no built-in fallback)", async () => {
  const taskId = "xxl-cuda-retry-ok";
  const spawn = makeFakeXxlSpawn(({ device, ...rest }) => {
    if (device === "cuda") {
      emitCudaFailure(rest);
    } else {
      emitSuccess(rest);
    }
  });
  try {
    const result = await runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId));
    assert.equal(result.cpuFallback, true);
    assert.equal(result.details.engine, "faster-whisper-xxl");
    assert.equal(spawn.calls.length, 2);
    assert.equal(spawn.calls[0][spawn.calls[0].indexOf("-d") + 1], "cuda");
    assert.equal(spawn.calls[1][spawn.calls[1].indexOf("-d") + 1], "cpu");
    const logText = readTaskLog(taskId);
    assert.ok(logText.includes("已切换 XXL CPU 模式重试"), "log should announce the CPU retry");
    assert.ok(logText.includes("CUBLAS_STATUS_NOT_SUPPORTED"), "log should keep the original CUDA error line");
  } finally {
    spawn.restore();
  }
});

test("when the CPU retry also fails the error propagates (caller falls back to built-in engine)", async () => {
  const taskId = "xxl-cuda-retry-both-fail";
  const spawn = makeFakeXxlSpawn(emitCudaFailure);
  try {
    await assert.rejects(runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId)), /exited with code 1/);
    assert.equal(spawn.calls.length, 2);
    assert.equal(spawn.calls[1][spawn.calls[1].indexOf("-d") + 1], "cpu");
  } finally {
    spawn.restore();
  }
});

test("a non-CUDA failure on the cuda device does NOT retry", async () => {
  const taskId = "xxl-cuda-no-retry";
  const spawn = makeFakeXxlSpawn(({ child }) => {
    child.stderr.emit("data", "Error: some random failure\n");
    child.emit("close", 1);
  });
  try {
    await assert.rejects(runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId)), /exited with code 1/);
    assert.equal(spawn.calls.length, 1);
  } finally {
    spawn.restore();
  }
});

test("a CUDA-class failure on a cpu-device run does NOT retry", async () => {
  const taskId = "xxl-cpu-no-retry";
  const spawn = makeFakeXxlSpawn(emitCudaFailure);
  try {
    const args = makeRunArgs(taskId);
    args.asrConfig.device = "cpu";
    await assert.rejects(runXxlAsrWithCudaCpuFallback(args), /exited with code 1/);
    assert.equal(spawn.calls.length, 1);
  } finally {
    spawn.restore();
  }
});

// ---------------------------------------------------------------------------
// Static wiring (no jsdom in this repo — assert the edited regions directly)

const SERVER_SOURCE = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
const HTML_SOURCE = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
const CSS_SOURCE = fs.readFileSync(path.join(__dirname, "..", "styles.css"), "utf8");

test("server: the CPU-fallback and built-in-fallback warnings stay distinguishable", () => {
  assert.ok(SERVER_SOURCE.includes("已自动改用 XXL CPU 模式完成识别（速度较慢）"));
  assert.ok(SERVER_SOURCE.includes("已自动改用内置引擎"));
  assert.ok(SERVER_SOURCE.includes("已切换 XXL CPU 模式重试"));
});

test("server: no VideoCaptioner fallback paths remain in the XXL resolvers", () => {
  const exeFinder = SERVER_SOURCE.match(/function findFasterWhisperXxlExe\(\) \{[\s\S]*?\n\}/)[0];
  const modelFinder = SERVER_SOURCE.match(/function findXxlModelDir\(modelId\) \{[\s\S]*?\n\}/)[0];
  assert.ok(!exeFinder.includes("VideoCaptioner"));
  assert.ok(!modelFinder.includes("VideoCaptioner"));
});

test("app: the ASR fallback warning offers a 重试 entry that re-runs transcribeAudio", () => {
  assert.ok(APP_SOURCE.includes('className = "task-warning-retry"'));
  assert.ok(APP_SOURCE.includes("transcribeAudio({ force: true })"));
  assert.match(APP_SOURCE, /showTaskWarning\(result\.warning \|\| "", \{\s*onRetry:/);
});

test("html/css: the subtitle count pill sits in the title row, not the actions slot", () => {
  assert.match(HTML_SOURCE, /<div class="subtitle-heading">\s*<h2 id="subtitleTitle">/);
  assert.match(
    HTML_SOURCE,
    /<div class="panel-actions">\s*<button class="secondary-button hidden" type="button" id="saveSubtitlesButton">/,
    "save button keeps the header actions slot to itself"
  );
  assert.ok(HTML_SOURCE.indexOf('id="subtitleCount"') < HTML_SOURCE.indexOf('id="saveSubtitlesButton"'));
  assert.ok(CSS_SOURCE.includes(".subtitle-heading"));
  assert.ok(CSS_SOURCE.includes(".subtitle-panel .panel-actions"));
  assert.ok(CSS_SOURCE.includes(".task-warning-retry"));
  // The fixed 104px pill width that truncated “733 条 · 52 条低置信” is gone.
  assert.ok(!CSS_SOURCE.includes("flex: 0 0 104px"));
});
