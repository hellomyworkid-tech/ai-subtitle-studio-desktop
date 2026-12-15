// Unit tests for the pyannote diarization device selection:
//   - normalizeAsrConfig / normalizeDiarizeDevice: diarizeDevice pass-through,
//     "auto" default, bogus values clamp to "auto"
//   - resolveDiarizationDevice: explicit cpu/cuda win, "auto" resolves via an
//     injectable NVIDIA-driver probe (probe failures silently stay on CPU),
//     DIARIZE_DEVICE / legacy PYANNOTE_DEVICE env override the config
//   - planPyannoteTorchInstall: wheel-flavor choice (cpu vs cu121 vs cu128 on
//     Blackwell) and the reinstall trigger when the installed torch flavor
//     mismatches
//   - pyannoteTorchFlavorFromCudaVersion: torch.version.cuda string → flavor
//   - ensurePyannoteDependencies: reinstall path uses --reinstall with the
//     matching index, the CUDA smoke check gates "cuda", and a failed smoke
//     reinstalls CPU torch and returns "cpu" instead of throwing
// All process-touching seams (torch probe, package installer, smoke check,
// GPU architecture) are stubbed through the options bag — fully deterministic.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-pyannote-device-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  normalizeAsrConfig,
  normalizeDiarizeDevice,
  resolveDiarizationDevice,
  planPyannoteTorchInstall,
  pyannoteTorchFlavorFromCudaVersion,
  installPythonPackagesWithIndexFallback,
  ensurePyannoteDependencies
} = require("../server.js");

const ENV_KEYS = ["DIARIZE_DEVICE", "PYANNOTE_DEVICE"];

// Runs fn with the diarize-device env vars set to the given values (undefined
// deletes the var) and restores the previous environment afterwards.
function withEnv(overrides, fn) {
  const saved = Object.fromEntries(ENV_KEYS.map((key) => [key, process.env[key]]));
  for (const key of ENV_KEYS) {
    if (overrides[key] === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = overrides[key];
    }
  }
  try {
    return fn();
  } finally {
    for (const key of ENV_KEYS) {
      if (saved[key] === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = saved[key];
      }
    }
  }
}

const withoutEnv = (fn) => withEnv({}, fn);

function readTaskLog(taskId) {
  try {
    return fs.readFileSync(path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`), "utf8");
  } catch {
    return "";
  }
}

// ---------------------------------------------------------------------------
// Config normalization
// ---------------------------------------------------------------------------

test("normalizeAsrConfig: diarizeDevice defaults to auto and passes valid values through", () => {
  assert.equal(normalizeAsrConfig({}).diarizeDevice, "auto");
  assert.equal(normalizeAsrConfig({ diarizeDevice: "cpu" }).diarizeDevice, "cpu");
  assert.equal(normalizeAsrConfig({ diarizeDevice: "cuda" }).diarizeDevice, "cuda");
  assert.equal(normalizeAsrConfig({ diarizeDevice: "CUDA" }).diarizeDevice, "cuda");
  assert.equal(normalizeAsrConfig({ diarizeDevice: "bogus" }).diarizeDevice, "auto");
  assert.equal(normalizeAsrConfig({ diarizeDevice: 42 }).diarizeDevice, "auto");
});

test("normalizeDiarizeDevice: trims, lowercases and clamps to auto/cpu/cuda", () => {
  assert.equal(normalizeDiarizeDevice(undefined), "auto");
  assert.equal(normalizeDiarizeDevice(""), "auto");
  assert.equal(normalizeDiarizeDevice("  Cpu  "), "cpu");
  assert.equal(normalizeDiarizeDevice("gpu"), "auto");
});

// ---------------------------------------------------------------------------
// Device resolution (probe is injected; no real GPU probing happens here)
// ---------------------------------------------------------------------------

test("resolveDiarizationDevice: explicit cpu/cuda configs are used as-is", () => {
  withoutEnv(() => {
    const probe = () => {
      throw new Error("probe must not run for explicit configs");
    };
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cpu" }, { probeNvidiaDriver: probe, appleSilicon: false }), "cpu");
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cuda" }, { probeNvidiaDriver: probe, appleSilicon: false }), "cuda");
  });
});

test("resolveDiarizationDevice: auto resolves by the NVIDIA driver probe", () => {
  withoutEnv(() => {
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "auto" }, { probeNvidiaDriver: () => true, appleSilicon: false }), "cuda");
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "auto" }, { probeNvidiaDriver: () => false, appleSilicon: false }), "cpu");
    // Missing/invalid config values behave as "auto".
    assert.equal(resolveDiarizationDevice({}, { probeNvidiaDriver: () => true, appleSilicon: false }), "cuda");
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "bogus" }, { probeNvidiaDriver: () => false, appleSilicon: false }), "cpu");
  });
});

test("resolveDiarizationDevice: a failing probe silently falls back to cpu", () => {
  withoutEnv(() => {
    const probe = () => {
      throw new Error("nvidia-smi blew up");
    };
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "auto" }, { probeNvidiaDriver: probe, appleSilicon: false }), "cpu");
  });
});

test("resolveDiarizationDevice: DIARIZE_DEVICE overrides the config, legacy PYANNOTE_DEVICE still works", () => {
  withEnv({ DIARIZE_DEVICE: "cuda" }, () => {
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cpu" }, { probeNvidiaDriver: () => false, appleSilicon: false }), "cuda");
  });
  withEnv({ DIARIZE_DEVICE: "cpu" }, () => {
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cuda" }, { probeNvidiaDriver: () => true, appleSilicon: false }), "cpu");
  });
  // Legacy spelling keeps working, and the new one wins over it.
  withEnv({ PYANNOTE_DEVICE: "cuda" }, () => {
    assert.equal(resolveDiarizationDevice({}, { probeNvidiaDriver: () => false, appleSilicon: false }), "cuda");
  });
  withEnv({ DIARIZE_DEVICE: "cpu", PYANNOTE_DEVICE: "cuda" }, () => {
    assert.equal(resolveDiarizationDevice({}, { probeNvidiaDriver: () => true, appleSilicon: false }), "cpu");
  });
  // A bogus env value is ignored and resolution falls back to the config.
  withEnv({ DIARIZE_DEVICE: "gpu", PYANNOTE_DEVICE: "also-bogus" }, () => {
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cuda" }, { appleSilicon: false }), "cuda");
  });
});

test("resolveDiarizationDevice: Apple Silicon uses its GPU (MPS) unless the CPU is chosen", () => {
  // Apple Silicon supports GPU inference without an NVIDIA probe.
  withoutEnv(() => {
    const probe = () => {
      throw new Error("no NVIDIA probe on a Mac");
    };
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "auto" }, { probeNvidiaDriver: probe, appleSilicon: true }), "mps");
    assert.equal(resolveDiarizationDevice({}, { probeNvidiaDriver: probe, appleSilicon: true }), "mps");
    // A "cuda" synced from a Windows machine means "the GPU".
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cuda" }, { probeNvidiaDriver: probe, appleSilicon: true }), "mps");
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cpu" }, { probeNvidiaDriver: probe, appleSilicon: true }), "cpu");
  });
  withEnv({ DIARIZE_DEVICE: "mps" }, () => {
    assert.equal(resolveDiarizationDevice({ diarizeDevice: "cpu" }, { appleSilicon: true }), "mps");
  });
});

test("pyannoteRunDevice: the CPU build of torch runs a requested mps on the Apple GPU", () => {
  const { pyannoteRunDevice } = require("../server.js");
  assert.equal(pyannoteRunDevice("mps", "cpu"), "mps");
  assert.equal(pyannoteRunDevice("cpu", "cpu"), "cpu");
  assert.equal(pyannoteRunDevice("cuda", "cuda"), "cuda");
  // CUDA requested but its build failed the smoke check: CPU, as before.
  assert.equal(pyannoteRunDevice("cuda", "cpu"), "cpu");
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const runner = source.slice(source.indexOf("async function runPyannoteSpeakerDiarization("), source.indexOf("// Assign each sidecar segment"));
  assert.match(runner, /const device = pyannoteRunDevice\(requestedDevice, await ensurePyannoteDependencies\(pythonPath, taskId, \{ device: requestedDevice \}\)\);/);
  assert.match(runner, /device === "mps" \? "Apple GPU"/);
});

// ---------------------------------------------------------------------------
// Torch install plan (pure): flavor/index choice + reinstall trigger
// ---------------------------------------------------------------------------

test("planPyannoteTorchInstall: cuda targets the cu121 index, cpu the cpu index", () => {
  assert.equal(planPyannoteTorchInstall("cuda", "", { blackwell: false }).indexUrl, "https://download.pytorch.org/whl/cu121");
  assert.equal(planPyannoteTorchInstall("cpu", "").indexUrl, "https://download.pytorch.org/whl/cpu");
  // Anything that is not "cuda" resolves to the cpu plan (and never probes the GPU).
  assert.equal(planPyannoteTorchInstall("auto", "").device, "cpu");
  assert.equal(planPyannoteTorchInstall(undefined, "").device, "cpu");
});

test("planPyannoteTorchInstall: reinstall only when the installed flavor mismatches", () => {
  assert.deepEqual(planPyannoteTorchInstall("cuda", "cpu", { blackwell: false }), {
    device: "cuda",
    flavor: "cu121",
    packages: ["torch==2.5.1", "torchaudio==2.5.1"],
    indexUrl: "https://download.pytorch.org/whl/cu121",
    needsReinstall: true
  });
  assert.deepEqual(planPyannoteTorchInstall("cpu", "cu121"), {
    device: "cpu",
    flavor: "cpu",
    packages: ["torch==2.5.1", "torchaudio==2.5.1"],
    indexUrl: "https://download.pytorch.org/whl/cpu",
    needsReinstall: true
  });
  // Matching flavor or no torch at all: plain ensure-install, no reinstall.
  assert.equal(planPyannoteTorchInstall("cuda", "cu121", { blackwell: false }).needsReinstall, false);
  assert.equal(planPyannoteTorchInstall("cpu", "cpu").needsReinstall, false);
  assert.equal(planPyannoteTorchInstall("cuda", "", { blackwell: false }).needsReinstall, false);
});

test("planPyannoteTorchInstall: Blackwell cuda targets the cu128 index with torch 2.7.1", () => {
  assert.deepEqual(planPyannoteTorchInstall("cuda", "", { blackwell: true }), {
    device: "cuda",
    flavor: "cu128",
    packages: ["torch==2.7.1", "torchaudio==2.7.1"],
    indexUrl: "https://download.pytorch.org/whl/cu128",
    needsReinstall: false
  });
  // An installed cu121 build has no Blackwell kernels: wrong flavor, reinstall.
  assert.equal(planPyannoteTorchInstall("cuda", "cu121", { blackwell: true }).needsReinstall, true);
  // Already on cu128: nothing to do. A cpu build still reinstalls.
  assert.equal(planPyannoteTorchInstall("cuda", "cu128", { blackwell: true }).needsReinstall, false);
  assert.equal(planPyannoteTorchInstall("cuda", "cpu", { blackwell: true }).needsReinstall, true);
});

test("planPyannoteTorchInstall: Blackwell with a cpu target keeps the plain cpu build", () => {
  const plan = planPyannoteTorchInstall("cpu", "", { blackwell: true });
  assert.equal(plan.device, "cpu");
  assert.equal(plan.flavor, "cpu");
  assert.equal(plan.indexUrl, "https://download.pytorch.org/whl/cpu");
  assert.deepEqual(plan.packages, ["torch==2.5.1", "torchaudio==2.5.1"]);
});

test("pyannoteTorchFlavorFromCudaVersion: distinguishes cu121 from cu128", () => {
  assert.equal(pyannoteTorchFlavorFromCudaVersion("12.1"), "cu121");
  assert.equal(pyannoteTorchFlavorFromCudaVersion("12.8"), "cu128");
  assert.equal(pyannoteTorchFlavorFromCudaVersion("11.8"), "cu118");
  // Probe stdout arrives with a trailing newline; a CPU build prints nothing.
  assert.equal(pyannoteTorchFlavorFromCudaVersion("12.1\r\n"), "cu121");
  assert.equal(pyannoteTorchFlavorFromCudaVersion(""), "cpu");
  assert.equal(pyannoteTorchFlavorFromCudaVersion("\r\n"), "cpu");
  // Garbage reads as "unknown" (fresh install, never a reinstall trigger).
  assert.equal(pyannoteTorchFlavorFromCudaVersion("not-a-version"), "");
});

// ---------------------------------------------------------------------------
// ensurePyannoteDependencies orchestration (all seams stubbed)
// ---------------------------------------------------------------------------

function stubbedDeps(overrides = {}) {
  const calls = { install: [], ensure: [], smoke: 0 };
  const options = {
    device: "cuda",
    gpuInfo: { blackwell: false },
    getInstalledTorchDevice: () => "cpu",
    installPackages: async (pythonPath, packageNames, opts) => {
      calls.install.push({ packageNames, opts });
    },
    ensureDependencies: async (pythonPath, importNames, packageNames, opts) => {
      calls.ensure.push({ importNames, packageNames, opts });
    },
    runCudaSmokeCheck: () => {
      calls.smoke += 1;
      return true;
    },
    ...overrides
  };
  return { calls, options };
}

test("ensurePyannoteDependencies: cpu torch + cuda target reinstalls torch from the cu121 index", async () => {
  const { calls, options } = stubbedDeps();
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-cuda-reinstall", options);
  assert.equal(device, "cuda");
  // One forced torch reinstall from cu121 (about 2.5GB, announced in the log),
  // then the pinned pyannote combo through the plain ensure path.
  assert.equal(calls.install.length, 1);
  assert.deepEqual(calls.install[0].packageNames, ["torch==2.5.1", "torchaudio==2.5.1"]);
  assert.equal(calls.install[0].opts.indexUrl, "https://download.pytorch.org/whl/cu121");
  assert.equal(calls.install[0].opts.reinstall, true);
  assert.equal(calls.ensure.length, 1);
  assert.deepEqual(calls.ensure[0].importNames, ["pyannote.audio", "huggingface_hub", "soundfile"]);
  assert.equal(calls.smoke, 1);
  const log = readTaskLog("pyannote-cuda-reinstall");
  assert.match(log, /2\.5GB/);
});

test("ensurePyannoteDependencies: failed CUDA smoke reinstalls CPU torch and returns cpu", async () => {
  const { calls, options } = stubbedDeps({ runCudaSmokeCheck: () => false });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-cuda-smoke-fail", options);
  assert.equal(device, "cpu");
  assert.equal(calls.install.length, 2);
  assert.equal(calls.install[0].opts.indexUrl, "https://download.pytorch.org/whl/cu121");
  assert.equal(calls.install[1].opts.indexUrl, "https://download.pytorch.org/whl/cpu");
  assert.equal(calls.install[1].opts.reinstall, true);
  assert.match(readTaskLog("pyannote-cuda-smoke-fail"), /CUDA smoke check failed/);
});

test("ensurePyannoteDependencies: matching cuda torch skips the reinstall", async () => {
  const { calls, options } = stubbedDeps({ getInstalledTorchDevice: () => "cu121" });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-cuda-match", options);
  assert.equal(device, "cuda");
  assert.equal(calls.install.length, 0);
  // Both layers go through the ensure path, torch with the cu121 index.
  assert.equal(calls.ensure.length, 2);
  assert.equal(calls.ensure[0].opts.indexUrl, "https://download.pytorch.org/whl/cu121");
  assert.equal(calls.smoke, 1);
});

test("ensurePyannoteDependencies: cuda torch + cpu target reinstalls from the cpu index, no smoke", async () => {
  const { calls, options } = stubbedDeps({
    device: "cpu",
    getInstalledTorchDevice: () => "cu121",
    runCudaSmokeCheck: () => {
      throw new Error("smoke must not run for a cpu target");
    }
  });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-cpu-reinstall", options);
  assert.equal(device, "cpu");
  assert.equal(calls.install.length, 1);
  assert.equal(calls.install[0].opts.indexUrl, "https://download.pytorch.org/whl/cpu");
  assert.equal(calls.install[0].opts.reinstall, true);
  assert.match(readTaskLog("pyannote-cpu-reinstall"), /switching torch back to the CPU build/);
});

test("ensurePyannoteDependencies: fresh venv installs torch from the target index without reinstall", async () => {
  const { calls, options } = stubbedDeps({ getInstalledTorchDevice: () => "" });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-fresh", options);
  assert.equal(device, "cuda");
  assert.equal(calls.install.length, 0);
  assert.equal(calls.ensure.length, 2);
  assert.deepEqual(calls.ensure[0].packageNames, ["torch==2.5.1", "torchaudio==2.5.1"]);
  assert.equal(calls.ensure[0].opts.indexUrl, "https://download.pytorch.org/whl/cu121");
  assert.equal(calls.ensure[0].opts.reinstall, undefined);
});

// ---------------------------------------------------------------------------
// Blackwell (RTX 50, sm_120): cu128 torch 2.7.1 orchestration
// ---------------------------------------------------------------------------

test("ensurePyannoteDependencies: Blackwell reinstalls torch 2.7.1 from the cu128 index", async () => {
  const { calls, options } = stubbedDeps({
    gpuInfo: { blackwell: true },
    getInstalledTorchDevice: () => "cu121"
  });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-blackwell-reinstall", options);
  assert.equal(device, "cuda");
  // The installed cu121 build is the wrong flavor for sm_120: forced reinstall
  // of the 2.7.1 pair from cu128, then the pinned pyannote combo, then smoke.
  assert.equal(calls.install.length, 1);
  assert.deepEqual(calls.install[0].packageNames, ["torch==2.7.1", "torchaudio==2.7.1"]);
  assert.equal(calls.install[0].opts.indexUrl, "https://download.pytorch.org/whl/cu128");
  assert.equal(calls.install[0].opts.torchFlavor, "cu128");
  assert.equal(calls.install[0].opts.reinstall, true);
  assert.equal(calls.smoke, 1);
});

test("ensurePyannoteDependencies: Blackwell with a fresh venv ensures torch 2.7.1 from cu128", async () => {
  const { calls, options } = stubbedDeps({
    gpuInfo: { blackwell: true },
    getInstalledTorchDevice: () => ""
  });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-blackwell-fresh", options);
  assert.equal(device, "cuda");
  assert.equal(calls.install.length, 0);
  assert.deepEqual(calls.ensure[0].packageNames, ["torch==2.7.1", "torchaudio==2.7.1"]);
  assert.equal(calls.ensure[0].opts.indexUrl, "https://download.pytorch.org/whl/cu128");
  assert.equal(calls.ensure[0].opts.torchFlavor, "cu128");
});

test("ensurePyannoteDependencies: Blackwell smoke failure still falls back to the CPU build", async () => {
  const { calls, options } = stubbedDeps({
    gpuInfo: { blackwell: true },
    getInstalledTorchDevice: () => "cu128",
    runCudaSmokeCheck: () => false
  });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-blackwell-smoke-fail", options);
  assert.equal(device, "cpu");
  // cu128 already matches, so the only install is the CPU fallback (2.5.1).
  assert.equal(calls.install.length, 1);
  assert.deepEqual(calls.install[0].packageNames, ["torch==2.5.1", "torchaudio==2.5.1"]);
  assert.equal(calls.install[0].opts.indexUrl, "https://download.pytorch.org/whl/cpu");
});

test("ensurePyannoteDependencies: Blackwell with a cpu target never touches the cu128 index", async () => {
  const { calls, options } = stubbedDeps({
    device: "cpu",
    gpuInfo: { blackwell: true },
    getInstalledTorchDevice: () => "",
    runCudaSmokeCheck: () => {
      throw new Error("smoke must not run for a cpu target");
    }
  });
  const device = await ensurePyannoteDependencies("fake-python", "pyannote-blackwell-cpu", options);
  assert.equal(device, "cpu");
  assert.equal(calls.install.length, 0);
  assert.deepEqual(calls.ensure[0].packageNames, ["torch==2.5.1", "torchaudio==2.5.1"]);
  assert.equal(calls.ensure[0].opts.indexUrl, "https://download.pytorch.org/whl/cpu");
});

test("installPythonPackagesWithIndexFallback: a cu128 install falls back to the cu128 mirrors", async () => {
  const tried = [];
  await installPythonPackagesWithIndexFallback("fake-python", ["torch==2.7.1", "torchaudio==2.7.1"], {
    taskId: "pyannote-mirror-cu128",
    indexUrl: "https://download.pytorch.org/whl/cu128",
    device: "cuda",
    torchFlavor: "cu128",
    installFn: async (_pythonPath, _packages, opts) => {
      tried.push(opts.indexUrl);
      if (tried.length === 1) {
        throw new Error("Connection timed out after 30s");
      }
    }
  });
  assert.deepEqual(tried, [
    "https://download.pytorch.org/whl/cu128",
    "https://mirrors.aliyun.com/pytorch-wheels/cu128"
  ]);
});
