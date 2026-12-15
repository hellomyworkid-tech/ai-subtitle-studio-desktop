// Unit tests for the XXL compute-type resolution (Blackwell sm_120 has no
// int8 path — CUBLAS_STATUS_NOT_SUPPORTED) and the defensive float16 retry in
// the XXL CUDA fallback chain:
//   - resolveXxlComputeType: the full matrix — Blackwell+auto -> float16,
//     Blackwell+int8系 -> float16 (with correctedFrom for the log line),
//     Blackwell+float16/float32 -> as selected, non-Blackwell+auto -> ""
//     (no flag, byte-identical to before), non-Blackwell+int8 -> int8,
//     CPU target -> no Blackwell correction (int8 is the CPU fast path)
//   - isBlackwellGpu: nvidia-smi compute_cap >= 12.0 is Blackwell; any probe
//     failure reads as non-Blackwell (resolve then passes nothing)
//   - buildXxlAsrArgs: --compute_type flag follows the resolution
//   - runXxlAsrWithCudaCpuFallback: CUBLAS_STATUS_NOT_SUPPORTED -> float16
//     retry first (success: no CPU run); float16 failure -> CPU retry; CPU
//     failure -> propagates (caller falls back to the built-in engine); a
//     cancelled task aborts immediately with no retries; non-cuBLAS CUDA
//     errors and already-float16 runs skip the float16 retry
// The GPU architecture is injected via gpuInfo { blackwell } so nothing here
// depends on the host GPU; the real nvidia-smi probe is exercised separately
// through a freshly required module (fresh probe cache) with spawnSync mocked.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const { EventEmitter } = require("node:events");
const { Readable } = require("node:stream");
const fs = require("node:fs");
const os = require("node:os");
const path = require("path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-compute-type-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  isBlackwellGpu,
  isCublasNotSupportedError,
  resolveXxlComputeType,
  buildXxlAsrArgs,
  runXxlAsrWithCudaCpuFallback,
  handleCancelTask
} = require("../server.js");

// A fresh module instance has a fresh isBlackwellGpu probe cache, so each
// nvidia-smi persona below actually re-probes.
function freshServer() {
  delete require.cache[require.resolve("../server.js")];
  return require("../server.js");
}

// ---------------------------------------------------------------------------
// resolveXxlComputeType matrix (architecture injected, no probe)

test("resolveXxlComputeType: Blackwell CUDA target steers auto and int8-family to float16", () => {
  const blackwell = { blackwell: true };
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "auto" }, blackwell), { computeType: "float16" });
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "int8" }, blackwell), {
    computeType: "float16",
    correctedFrom: "int8"
  });
  for (const int8Variant of ["int8_float16", "int8_float32", "int8_bfloat16"]) {
    assert.deepEqual(
      resolveXxlComputeType({ device: "cuda", computeType: int8Variant }, blackwell),
      { computeType: "float16", correctedFrom: int8Variant },
      int8Variant
    );
  }
  // Explicit float selections are honored as-is (no correction, no log).
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "float16" }, blackwell), { computeType: "float16" });
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "float32" }, blackwell), { computeType: "float32" });
});

test("resolveXxlComputeType: non-Blackwell keeps the engine default for auto and honors int8", () => {
  const notBlackwell = { blackwell: false };
  // "" = pass no --compute_type flag, byte-identical to the pre-flag behavior.
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "auto" }, notBlackwell), { computeType: "" });
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "int8" }, notBlackwell), { computeType: "int8" });
  assert.deepEqual(resolveXxlComputeType({ device: "cuda", computeType: "float16" }, notBlackwell), { computeType: "float16" });
});

test("resolveXxlComputeType: CPU target never applies the Blackwell correction", () => {
  const blackwell = { blackwell: true };
  // int8 is the normal CPU fast path; auto stays flag-less as before.
  assert.deepEqual(resolveXxlComputeType({ device: "cpu", computeType: "int8" }, blackwell), { computeType: "int8" });
  assert.deepEqual(resolveXxlComputeType({ device: "cpu", computeType: "auto" }, blackwell), { computeType: "" });
});

// ---------------------------------------------------------------------------
// isBlackwellGpu (real probe path, spawnSync mocked)

test("isBlackwellGpu: a failed nvidia-smi probe is treated as non-Blackwell (no flag)", () => {
  const srv = freshServer();
  const originalSpawnSync = childProcess.spawnSync;
  childProcess.spawnSync = () => ({ error: new Error("spawn nvidia-smi ENOENT"), status: null, stdout: "", stderr: "" });
  try {
    assert.equal(srv.isBlackwellGpu(), false);
    // 探测失败一律视为非 Blackwell: auto passes nothing, behavior unchanged.
    assert.equal(srv.resolveXxlComputeType({ device: "cuda", computeType: "auto" }).computeType, "");
  } finally {
    childProcess.spawnSync = originalSpawnSync;
  }
});

test("isBlackwellGpu: compute capability >= 12.0 is Blackwell, below is not", () => {
  for (const [stdout, expected] of [
    ["12.0\n", true],
    ["12.8\n", true],
    ["8.9\n", false],
    ["7.5\n", false]
  ]) {
    const srv = freshServer();
    const originalSpawnSync = childProcess.spawnSync;
    childProcess.spawnSync = () => ({ status: 0, stdout, stderr: "" });
    try {
      assert.equal(srv.isBlackwellGpu(), expected, `compute_cap ${stdout.trim()}`);
    } finally {
      childProcess.spawnSync = originalSpawnSync;
    }
  }
});

test("isBlackwellGpu: the probe result is cached (nvidia-smi runs once)", () => {
  const srv = freshServer();
  const originalSpawnSync = childProcess.spawnSync;
  let probes = 0;
  childProcess.spawnSync = () => {
    probes += 1;
    return { status: 0, stdout: "12.0\n", stderr: "" };
  };
  try {
    assert.equal(srv.isBlackwellGpu(), true);
    assert.equal(srv.isBlackwellGpu(), true);
    assert.equal(probes, 1);
  } finally {
    childProcess.spawnSync = originalSpawnSync;
  }
});

// ---------------------------------------------------------------------------
// buildXxlAsrArgs flag passthrough

test("buildXxlAsrArgs: --compute_type follows the resolution (underscore style)", () => {
  const xxl = { exePath: "C:\\fake\\faster-whisper-xxl.exe", modelDir: "C:\\fake\\models", modelId: "large-v3" };
  const argsOf = (computeType, gpuInfo) =>
    buildXxlAsrArgs(xxl, { device: "cuda", language: "ja", computeType, vadFilter: false, vadThreshold: 0.4 }, "audio.wav", "out", gpuInfo);

  const blackwellAuto = argsOf("auto", { blackwell: true });
  assert.equal(blackwellAuto[blackwellAuto.indexOf("--compute_type") + 1], "float16");

  const blackwellInt8 = argsOf("int8", { blackwell: true });
  assert.equal(blackwellInt8[blackwellInt8.indexOf("--compute_type") + 1], "float16");
  assert.ok(!blackwellInt8.includes("int8"));

  const blackwellFloat32 = argsOf("float32", { blackwell: true });
  assert.equal(blackwellFloat32[blackwellFloat32.indexOf("--compute_type") + 1], "float32");

  const nonBlackwellAuto = argsOf("auto", { blackwell: false });
  assert.ok(!nonBlackwellAuto.includes("--compute_type"), "non-Blackwell auto must stay byte-identical (no flag)");

  const nonBlackwellInt8 = argsOf("int8", { blackwell: false });
  assert.equal(nonBlackwellInt8[nonBlackwellInt8.indexOf("--compute_type") + 1], "int8");
});

// ---------------------------------------------------------------------------
// Mocked faster-whisper-xxl child process (same approach as
// xxl_cuda_cpu_retry.test.js; SRT parsing and transcripts run for real)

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
    process.nextTick(() => behavior({ child, args, device, outputDir, audioPath, call: calls.length }));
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-compute-type-run-"));
  const audioPath = path.join(dir, "fake-audio.wav");
  fs.writeFileSync(audioPath, "fake");
  return {
    job: { id: `job-${taskId}`, audioPath },
    asrConfig: {
      model: "faster-whisper-large-v3",
      device: "cuda",
      computeType: "auto",
      language: "zh",
      vadFilter: false,
      vadThreshold: 0.5,
      vadMethod: "",
      wordTimestamps: false
    },
    xxl: { exePath: "C:\\fake\\faster-whisper-xxl.exe", modelDir: dir, modelId: "large-v3" },
    transcriptPath: path.join(dir, "out.srt"),
    transcriptJsonPath: path.join(dir, "out.segments.json"),
    taskId,
    gpuInfo: { blackwell: false }
  };
}

function readTaskLog(taskId) {
  const logPath = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  return fs.existsSync(logPath) ? fs.readFileSync(logPath, "utf8") : "";
}

function computeTypeFlagOf(call) {
  const index = call.indexOf("--compute_type");
  return index === -1 ? "" : call[index + 1];
}

// ---------------------------------------------------------------------------
// Blackwell correction end to end (args + log line)

test("Blackwell + int8: the run is corrected to --compute_type float16 and logs the correction", async () => {
  const taskId = "xxl-ct-blackwell-int8";
  const spawn = makeFakeXxlSpawn(emitSuccess);
  try {
    const args = makeRunArgs(taskId);
    args.asrConfig.computeType = "int8";
    args.gpuInfo = { blackwell: true };
    const result = await runXxlAsrWithCudaCpuFallback(args);
    assert.equal(result.cpuFallback, false);
    assert.equal(spawn.calls.length, 1);
    assert.equal(computeTypeFlagOf(spawn.calls[0]), "float16");
    assert.ok(!spawn.calls[0].includes("int8"));
    const logText = readTaskLog(taskId);
    assert.ok(logText.includes("Blackwell 不支持 int8，已改用 float16"), logText);
  } finally {
    spawn.restore();
  }
});

// ---------------------------------------------------------------------------
// Defensive chain order

test("cuBLAS failure: float16 retry runs first; its success skips the CPU retry", async () => {
  const taskId = "xxl-ct-f16-ok";
  const spawn = makeFakeXxlSpawn((context) => {
    if (context.args.includes("--compute_type")) {
      emitSuccess(context);
    } else {
      emitCudaFailure(context);
    }
  });
  try {
    const result = await runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId));
    assert.equal(result.cpuFallback, false);
    assert.equal(result.details.engine, "faster-whisper-xxl");
    assert.equal(spawn.calls.length, 2);
    // First run: auto on non-Blackwell passes no flag (unchanged behavior).
    assert.equal(spawn.calls[0][spawn.calls[0].indexOf("-d") + 1], "cuda");
    assert.equal(computeTypeFlagOf(spawn.calls[0]), "");
    // Retry: still CUDA, now with an explicit float16 compute type.
    assert.equal(spawn.calls[1][spawn.calls[1].indexOf("-d") + 1], "cuda");
    assert.equal(computeTypeFlagOf(spawn.calls[1]), "float16");
    const logText = readTaskLog(taskId);
    assert.ok(logText.includes("已改用 float16 计算精度重试"), logText);
    assert.ok(!logText.includes("已切换 XXL CPU 模式重试"), "CPU retry must not run");
  } finally {
    spawn.restore();
  }
});

test("cuBLAS failure: when the float16 retry also fails it falls through to the CPU retry", async () => {
  const taskId = "xxl-ct-f16-then-cpu";
  const spawn = makeFakeXxlSpawn((context) => {
    if (context.device === "cpu") {
      emitSuccess(context);
    } else {
      emitCudaFailure(context);
    }
  });
  try {
    const result = await runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId));
    assert.equal(result.cpuFallback, true);
    assert.equal(spawn.calls.length, 3);
    assert.equal(computeTypeFlagOf(spawn.calls[0]), "");
    assert.equal(computeTypeFlagOf(spawn.calls[1]), "float16");
    assert.equal(spawn.calls[2][spawn.calls[2].indexOf("-d") + 1], "cpu");
    // The last-resort CPU retry passes no --compute_type flag, byte-identical
    // to the pre-compute_type fallback behavior.
    assert.equal(computeTypeFlagOf(spawn.calls[2]), "");
    const logText = readTaskLog(taskId);
    assert.ok(logText.includes("已改用 float16 计算精度重试"), logText);
    assert.ok(logText.includes("已切换 XXL CPU 模式重试"), logText);
  } finally {
    spawn.restore();
  }
});

test("cuBLAS failure: when the CPU retry also fails the error propagates (built-in engine fallback)", async () => {
  const taskId = "xxl-ct-all-fail";
  const spawn = makeFakeXxlSpawn(emitCudaFailure);
  try {
    await assert.rejects(runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId)), /exited with code 1/);
    assert.equal(spawn.calls.length, 3);
    assert.equal(computeTypeFlagOf(spawn.calls[1]), "float16");
    assert.equal(spawn.calls[2][spawn.calls[2].indexOf("-d") + 1], "cpu");
  } finally {
    spawn.restore();
  }
});

test("cancelled task: aborts immediately, no float16 retry and no CPU retry", async () => {
  const taskId = "xxl-ct-cancel";
  const req = Readable.from([Buffer.from(JSON.stringify({ taskId }))]);
  const res = { writeHead() {}, end() {} };
  await handleCancelTask(req, res);
  const spawn = makeFakeXxlSpawn(emitCudaFailure);
  try {
    await assert.rejects(runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId)), /cancelled/i);
    assert.equal(spawn.calls.length, 1);
  } finally {
    spawn.restore();
  }
});

test("a non-cuBLAS CUDA failure skips the float16 retry and goes straight to CPU", async () => {
  const taskId = "xxl-ct-cudnn";
  const spawn = makeFakeXxlSpawn((context) => {
    if (context.device === "cpu") {
      emitSuccess(context);
    } else {
      context.child.stderr.emit("data", "RuntimeError: cudnnConvolutionForward failed\n");
      context.child.emit("close", 1);
    }
  });
  try {
    const result = await runXxlAsrWithCudaCpuFallback(makeRunArgs(taskId));
    assert.equal(result.cpuFallback, true);
    assert.equal(spawn.calls.length, 2);
    assert.equal(spawn.calls[1][spawn.calls[1].indexOf("-d") + 1], "cpu");
  } finally {
    spawn.restore();
  }
});

test("a run that already used float16 does not get an identical float16 retry", async () => {
  const taskId = "xxl-ct-already-f16";
  const spawn = makeFakeXxlSpawn((context) => {
    if (context.device === "cpu") {
      emitSuccess(context);
    } else {
      emitCudaFailure(context);
    }
  });
  try {
    const args = makeRunArgs(taskId);
    args.asrConfig.computeType = "float16";
    const result = await runXxlAsrWithCudaCpuFallback(args);
    assert.equal(result.cpuFallback, true);
    assert.equal(spawn.calls.length, 2);
    assert.equal(computeTypeFlagOf(spawn.calls[0]), "float16");
    assert.equal(spawn.calls[1][spawn.calls[1].indexOf("-d") + 1], "cpu");
  } finally {
    spawn.restore();
  }
});

// ---------------------------------------------------------------------------
// isCublasNotSupportedError

test("isCublasNotSupportedError: matches only the specific cuBLAS status", () => {
  assert.equal(isCublasNotSupportedError(new Error("faster-whisper-xxl exited with code 1. RuntimeError: cuBLAS failed with status CUBLAS_STATUS_NOT_SUPPORTED")), true);
  assert.equal(isCublasNotSupportedError(new Error("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasGemmEx")), true);
  assert.equal(isCublasNotSupportedError(new Error("cudnnConvolutionForward failed")), false);
  assert.equal(isCublasNotSupportedError(new Error("CUDA error: no kernel image is available")), false);
  assert.equal(isCublasNotSupportedError(new Error("Task was cancelled.")), false);
});
