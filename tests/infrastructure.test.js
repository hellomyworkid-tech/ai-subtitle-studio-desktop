// Unit tests for server infrastructure:
//   - countActiveWork: in-flight LLM tasks count alongside child processes
//     (the translation-time "no active task" misread)
//   - hasPyannoteModelCache: a cached repo needs EVERY manifest file, present
//     and non-empty (half-download poisoning regression)
//   - getDiarizationTimeoutMs: 10-minute floor when no duration is probeable
//   - readDiarizationTurnsFile: the --out JSON file is the primary turns channel
//   - dependency sentinels: a fresh .deps-ok.json skips all import probes, a
//     stale one re-probes, a failed install clears the entry
//   - torch index mirror fallback: network-class errors only, aggregated final
//     error
//   - resolveUv 60s cache, maskTokenForLog
//   - process-wide error handlers: a throw while server.js loads fails a test
//     import; the running server still logs and survives stray async errors
// Everything process-touching is stubbed or runs against fake venv layouts.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-infrastructure-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  countActiveWork,
  sanitizeAppSettings,
  registerLlmAbortController,
  unregisterLlmAbortController,
  hasPyannoteModelCache,
  getDiarizationTimeoutMs,
  readDiarizationTurnsFile,
  depsFingerprint,
  ensureFunAsrDependencies,
  funAsrRuntimeStatus,
  ensureDiarizationDependencies,
  DIARIZATION_DEPENDENCY_PACKAGES,
  ensurePyannoteDependencies,
  isDeterministicInstallError,
  installPythonPackagesWithIndexFallback,
  ensurePythonDependencies,
  ensurePythonDependenciesWithIndexFallback,
  ensureVcruntimeForVenv,
  ensureFunAsrPython,
  ensurePyannotePython,
  resolveUv,
  maskTokenForLog,
  venvPythonPath
} = require("../server.js");

test("retired ASR choices fall back to Whisper without a local Cohere installation", () => {
  for (const chineseEngine of ["sensevoice", "funasr-nano"]) {
    const { asr } = sanitizeAppSettings({ asr: {
      chineseEngine, language: "ja", model: "large-v3", diarize: true, standardDiarize: false
    } });
    assert.equal(asr.chineseEngine, "whisper");
    assert.equal(asr.diarize, false);
    assert.equal(asr.language, "ja");
    assert.equal(asr.model, "large-v3");
  }
  for (const chineseEngine of ["funasr", "cohere", "whisper"]) {
    assert.equal(sanitizeAppSettings({ asr: { chineseEngine } }).asr.chineseEngine, chineseEngine);
  }
});

// The app-local VC++ runtime top-up and its install hint only exist on Windows.
const vcruntimeOnly = { skip: process.platform !== "win32" && "Windows-only: app-local VC++ runtime" };

// ---------------------------------------------------------------------------
// Active-work accounting
// ---------------------------------------------------------------------------

test("countActiveWork: in-flight LLM tasks count alongside child processes", () => {
  const base = countActiveWork();
  assert.equal(base.active, base.breakdown.processes + base.breakdown.llmTasks + base.breakdown.modelDownloads);

  const controller = new AbortController();
  registerLlmAbortController("infra-m2-task", controller);
  const during = countActiveWork();
  assert.equal(during.active, base.active + 1);
  assert.equal(during.breakdown.llmTasks, base.breakdown.llmTasks + 1);

  unregisterLlmAbortController("infra-m2-task", controller);
  const after = countActiveWork();
  assert.equal(after.active, base.active);
  assert.equal(after.breakdown.llmTasks, base.breakdown.llmTasks);
});

// ---------------------------------------------------------------------------
// pyannote model cache completeness
// ---------------------------------------------------------------------------

const PYANNOTE_REPOS = [
  "pyannote/speaker-diarization-3.1",
  "pyannote/segmentation-3.0",
  "pyannote/wespeaker-voxceleb-resnet34-LM"
];

function writeSnapshot(cacheDir, repo, files) {
  const dir = path.join(cacheDir, `models--${repo.replace("/", "--")}`, "snapshots", "abc123");
  fs.mkdirSync(dir, { recursive: true });
  for (const [name, content] of Object.entries(files)) {
    fs.writeFileSync(path.join(dir, name), content);
  }
}

function makeCompleteCache() {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-pyannote-cache-"));
  for (const repo of PYANNOTE_REPOS) {
    writeSnapshot(cacheDir, repo, { "config.yaml": "pipeline: x\n", "pytorch_model.bin": "weights" });
  }
  return cacheDir;
}

test("hasPyannoteModelCache: a complete snapshot set is accepted", () => {
  assert.equal(hasPyannoteModelCache(makeCompleteCache()), true);
});

test("hasPyannoteModelCache: config.yaml without pytorch_model.bin is NOT cached (poison regression)", () => {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-pyannote-cache-"));
  // speaker-diarization-3.1 legitimately ships config.yaml only.
  writeSnapshot(cacheDir, "pyannote/speaker-diarization-3.1", { "config.yaml": "pipeline: x\n" });
  // The other two repos died mid-download: config landed, weights did not.
  writeSnapshot(cacheDir, "pyannote/segmentation-3.0", { "config.yaml": "pipeline: x\n" });
  writeSnapshot(cacheDir, "pyannote/wespeaker-voxceleb-resnet34-LM", { "config.yaml": "pipeline: x\n" });
  assert.equal(hasPyannoteModelCache(cacheDir), false);
});

test("hasPyannoteModelCache: a zero-byte weights file does not count", () => {
  const cacheDir = makeCompleteCache();
  const zeroed = path.join(
    cacheDir,
    "models--pyannote--segmentation-3.0",
    "snapshots",
    "abc123",
    "pytorch_model.bin"
  );
  fs.writeFileSync(zeroed, "");
  assert.equal(hasPyannoteModelCache(cacheDir), false);
});

test("hasPyannoteModelCache: a missing cache dir is not cached", () => {
  assert.equal(hasPyannoteModelCache(path.join(os.tmpdir(), "subtitle-pyannote-cache-missing")), false);
});

// ---------------------------------------------------------------------------
// Diarization timeout + turns file channel
// ---------------------------------------------------------------------------

test("getDiarizationTimeoutMs: unprobeable audio gets the 10-minute floor", () => {
  assert.equal(getDiarizationTimeoutMs(path.join(os.tmpdir(), "no-such-audio.wav")), 10 * 60 * 1000);
  assert.equal(getDiarizationTimeoutMs(""), 10 * 60 * 1000);
});

test("readDiarizationTurnsFile: valid turns file wins, anything else is null", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-turns-file-"));
  const outPath = path.join(dir, "turns.json");
  fs.writeFileSync(outPath, JSON.stringify({ turns: [{ speaker: 0, start: 0.2, end: 0.8 }] }));
  assert.deepEqual(readDiarizationTurnsFile(outPath), [{ speaker: 0, start: 0.2, end: 0.8 }]);

  fs.writeFileSync(outPath, JSON.stringify({ turns: [] }));
  assert.equal(readDiarizationTurnsFile(outPath), null);
  fs.writeFileSync(outPath, "not json at all");
  assert.equal(readDiarizationTurnsFile(outPath), null);
  assert.equal(readDiarizationTurnsFile(path.join(dir, "missing.json")), null);
});

// ---------------------------------------------------------------------------
// Dependency sentinels
// ---------------------------------------------------------------------------

// A venv-shaped layout (the platform's own: Scripts/python.exe or
// bin/python, plus pyvenv.cfg) whose interpreter is an empty placeholder: any
// real import probe against it fails, so a call that SUCCEEDS must have been
// served by the sentinel.
function makeFakeVenv() {
  const venv = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-sentinel-venv-"));
  const pythonPath = venvPythonPath(venv);
  fs.mkdirSync(path.dirname(pythonPath), { recursive: true });
  fs.writeFileSync(pythonPath, "");
  fs.writeFileSync(path.join(venv, "pyvenv.cfg"), "home = /nowhere\n");
  return { venv, pythonPath, sentinelPath: path.join(venv, ".deps-ok.json") };
}

function writeSentinel(sentinelPath, key, hash, extra = {}) {
  fs.writeFileSync(sentinelPath, JSON.stringify({ [key]: { hash, ...extra } }));
}

test("ensureFunAsrDependencies: a fresh sentinel skips every import probe", async () => {
  const { pythonPath, sentinelPath } = makeFakeVenv();
  const site = path.join(path.dirname(sentinelPath), process.platform === "win32" ? "Lib" : "lib/python3.12", "site-packages");
  fs.mkdirSync(path.join(site, "funasr"), { recursive: true });
  fs.writeFileSync(path.join(site, "funasr", "__init__.py"), "");
  fs.mkdirSync(path.join(site, "funasr-1.5.0.dist-info"));
  fs.writeFileSync(path.join(site, "funasr-1.5.0.dist-info", "METADATA"), "Version: 1.5.0\n");
  writeSentinel(sentinelPath, "funasr-runtime", depsFingerprint(["torch", "torchaudio", "funasr==1.5.0", "modelscope", "aliyun-python-sdk-core"]));
  // Resolves without touching the (deliberately broken) interpreter.
  await ensureFunAsrDependencies(pythonPath, "infra-sentinel-funasr");
  assert.equal(funAsrRuntimeStatus(pythonPath).ready, true);
  // Downgrading the package independently must invalidate even a fresh marker.
  fs.writeFileSync(path.join(site, "funasr-1.5.0.dist-info", "METADATA"), "Version: 1.4.30\n");
  assert.equal(funAsrRuntimeStatus(pythonPath).version, "1.4.30");
  assert.equal(funAsrRuntimeStatus(pythonPath).ready, false);
  fs.unlinkSync(path.join(site, "funasr", "__init__.py"));
  assert.equal(funAsrRuntimeStatus(pythonPath).version, "");
});

test("ensureFunAsrDependencies: without a sentinel it really probes (and fails on a broken venv)", async () => {
  const { pythonPath } = makeFakeVenv();
  await assert.rejects(() => ensureFunAsrDependencies(pythonPath, "infra-sentinel-funasr-stale"));
});

test("ensureDiarizationDependencies: a fresh sentinel skips every import probe", async () => {
  const { pythonPath, sentinelPath } = makeFakeVenv();
  writeSentinel(sentinelPath, "diarization-runtime", depsFingerprint(DIARIZATION_DEPENDENCY_PACKAGES));
  await ensureDiarizationDependencies(pythonPath, "infra-sentinel-diarization");
});

test("ensureDiarizationDependencies: the deps list carries pillow (imported as PIL)", () => {
  // modelscope hard-depends on PIL; its absence broke cam++ startup in the
  // field ("No module named 'PIL'").
  assert.ok(DIARIZATION_DEPENDENCY_PACKAGES.includes("pillow"));
});

test("ensureDiarizationDependencies: a pre-pillow sentinel fingerprint is stale and re-probes", async () => {
  const { pythonPath, sentinelPath } = makeFakeVenv();
  // The fingerprint written before pillow joined the list must NOT be served:
  // adding a package busts the sentinel so the new dep actually installs.
  writeSentinel(sentinelPath, "diarization-runtime", depsFingerprint(["torchaudio", "librosa", "datasets", "addict", "einops", "pytorch_wpe"]));
  await assert.rejects(() => ensureDiarizationDependencies(pythonPath, "infra-sentinel-diarization-stale"));
});

test("ensurePyannoteDependencies: the second run is served by the sentinel, device included", async () => {
  const { venv, pythonPath, sentinelPath } = makeFakeVenv();
  const calls = { ensure: 0 };
  const options = {
    device: "cpu",
    getInstalledTorchDevice: () => "cpu",
    ensureDependencies: async () => {
      calls.ensure += 1;
    },
    installPackages: async () => {},
    runCudaSmokeCheck: () => {
      throw new Error("smoke must not run for a cpu target");
    }
  };
  const first = await ensurePyannoteDependencies(pythonPath, "infra-sentinel-pyannote", options);
  assert.equal(first, "cpu");
  assert.ok(calls.ensure > 0);
  const sentinel = JSON.parse(fs.readFileSync(sentinelPath, "utf8"));
  assert.equal(sentinel["pyannote-runtime"].device, "cpu");

  // Second run: stubs that explode if touched — the sentinel must serve it.
  const second = await ensurePyannoteDependencies(pythonPath, "infra-sentinel-pyannote", {
    device: "cpu",
    getInstalledTorchDevice: () => {
      throw new Error("probe must not run with a fresh sentinel");
    }
  });
  assert.equal(second, "cpu");

  // A device change busts the fingerprint and re-runs the real path.
  const third = await ensurePyannoteDependencies(pythonPath, "infra-sentinel-pyannote", options);
  assert.equal(third, "cpu");
  assert.ok(calls.ensure > 0);
  assert.ok(fs.existsSync(sentinelPath));
  assert.ok(fs.readdirSync(venv).includes(".deps-ok.json"));
});

test("ensurePyannoteDependencies: a failed install clears the sentinel entry", async () => {
  const { pythonPath, sentinelPath } = makeFakeVenv();
  writeSentinel(sentinelPath, "pyannote-runtime", "stale-hash", { device: "cpu" });
  await assert.rejects(() =>
    ensurePyannoteDependencies(pythonPath, "infra-sentinel-pyannote-fail", {
      device: "cpu",
      getInstalledTorchDevice: () => "cpu",
      ensureDependencies: async () => {
        throw new Error("install blew up");
      }
    })
  );
  // The entry is gone (the file is removed once it holds nothing).
  assert.equal(fs.existsSync(sentinelPath), false);
});

// ---------------------------------------------------------------------------
// Torch index mirror fallback
// ---------------------------------------------------------------------------

test("isDeterministicInstallError: only clearly deterministic failures match", () => {
  for (const message of [
    "ENOSPC: no space left on device",
    "EACCES: permission denied",
    "HTTP error 404 Not Found",
    "No matching distribution found for torch==2.5.1",
    "could not find a version that satisfies the requirement"
  ]) {
    assert.equal(isDeterministicInstallError(new Error(message)), true, message);
  }
  // Everything else — network stalls, bare exit codes, TLS resets — must
  // allow the mirror fallback (previously a bare "pip exited with code 1"
  // wrongly skipped it).
  for (const message of [
    "Connection timed out after 30s",
    "connect ECONNREFUSED 127.0.0.1:443",
    "read ECONNRESET",
    "SSLError: certificate verify failed",
    "HTTP error 503 Service Unavailable",
    "Temporary failure in name resolution",
    "venv is using uv's managed interpreter directly",
    "pip exited with code 1"
  ]) {
    assert.equal(isDeterministicInstallError(new Error(message)), false, message);
  }
});

test("installPythonPackagesWithIndexFallback: a network error falls through to the mirror", async () => {
  const tried = [];
  const result = await installPythonPackagesWithIndexFallback("fake-python", ["torch==2.5.1"], {
    taskId: "infra-mirror-ok",
    indexUrl: "https://primary.example/whl/cpu",
    device: "cpu",
    installFn: async (_pythonPath, _packages, opts) => {
      tried.push(opts.indexUrl);
      if (tried.length === 1) {
        throw new Error("Connection timed out after 30s");
      }
      return "installed";
    }
  });
  assert.equal(result, "installed");
  assert.equal(tried.length, 2);
  assert.equal(tried[0], "https://primary.example/whl/cpu");
  assert.notEqual(tried[1], tried[0]);
});

test("installPythonPackagesWithIndexFallback: a non-network failure never touches the mirrors", async () => {
  let calls = 0;
  await assert.rejects(
    () =>
      installPythonPackagesWithIndexFallback("fake-python", ["torch==2.5.1"], {
        taskId: "infra-mirror-fatal",
        indexUrl: "https://primary.example/whl/cpu",
        device: "cpu",
        installFn: async () => {
          calls += 1;
          throw new Error("No matching distribution found for torch==2.5.1");
        }
      }),
    /No matching distribution/
  );
  assert.equal(calls, 1);
});

test("installPythonPackagesWithIndexFallback: when every index fails the error aggregates all reasons", async () => {
  await assert.rejects(
    () =>
      installPythonPackagesWithIndexFallback("fake-python", ["torch==2.5.1"], {
        taskId: "infra-mirror-all-fail",
        indexUrl: "https://primary.example/whl/cpu",
        device: "cpu",
        installFn: async (_pythonPath, _packages, opts) => {
          throw new Error(`timed out via ${opts.indexUrl}`);
        }
      }),
    (error) => {
      assert.match(error.message, /every index/);
      assert.match(error.message, /primary\.example/);
      assert.match(error.message, /aliyun/);
      assert.match(error.message, /sjtu/);
      return true;
    }
  );
});

test("ensurePythonDependenciesWithIndexFallback: the ensure path retries on network errors only", async () => {
  const tried = [];
  await ensurePythonDependenciesWithIndexFallback("fake-python", ["torch"], ["torch==2.5.1"], {
    taskId: "infra-mirror-ensure",
    indexUrl: "https://primary.example/whl/cpu",
    device: "cpu",
    ensureFn: async (_pythonPath, _imports, _packages, opts) => {
      tried.push(opts.indexUrl);
      if (tried.length === 1) {
        throw new Error("ReadTimeoutError: HTTPSConnectionPool");
      }
    }
  });
  assert.equal(tried.length, 2);

  let calls = 0;
  await assert.rejects(
    () =>
      ensurePythonDependenciesWithIndexFallback("fake-python", ["torch"], ["torch==2.5.1"], {
        taskId: "infra-mirror-ensure-fatal",
        indexUrl: "https://primary.example/whl/cpu",
        device: "cpu",
        ensureFn: async () => {
          calls += 1;
          throw new Error("No matching distribution found for torch==2.5.1");
        }
      }),
    /No matching distribution/
  );
  assert.equal(calls, 1);
});

// ---------------------------------------------------------------------------
// Post-install import-probe diagnostics (stderr tail + one delayed retry)
// ---------------------------------------------------------------------------

function readTaskLogFile(taskId) {
  const logPath = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  return fs.existsSync(logPath) ? fs.readFileSync(logPath, "utf8") : "";
}

test("ensurePythonDependencies waits for background import checks before installing or marking ready", async () => {
  let installed = false;
  let probes = 0;
  await ensurePythonDependencies("fake-python", ["funasr"], ["funasr==1.5.0"], {
    taskId: "infra-async-import",
    probeFn: async () => {
      await new Promise(resolve => setImmediate(resolve));
      probes++;
      return installed ? "" : "old version";
    },
    installFn: async () => {
      assert.equal(probes, 1);
      installed = true;
    }
  });
  assert.equal(probes, 2);
});

test("ensurePythonDependencies: a failed post-install probe logs the stderr tail and retries once", async () => {
  const taskId = "infra-probe-retry-log";
  const probeCalls = [];
  await ensurePythonDependencies("fake-python", ["pyannote.audio"], ["pyannote.audio"], {
    taskId,
    label: "说话人分离环境",
    probeRetryDelayMs: 0,
    installFn: async () => {},
    probeFn: (_pythonPath, name) => {
      probeCalls.push(name);
      return probeCalls.length <= 2
        ? "ImportError: DLL load failed while importing _C: 找不到指定的模块。"
        : "";
    }
  });
  // initial check + post-install probe + one delayed retry (which passes).
  assert.equal(probeCalls.length, 3);
  const logText = readTaskLogFile(taskId);
  assert.ok(logText.includes("pyannote.audio import failed:"), "stderr tail should reach the task log");
  assert.ok(logText.includes("DLL load failed"), "log should carry the probe stderr");
  assert.ok(logText.includes("import probe passed on retry"), "retry should be visible in the log");
});

test("ensurePythonDependencies: a persistent DLL load failure adds the VC++ Redistributable hint", vcruntimeOnly, async () => {
  const taskId = "infra-probe-dll-hint";
  await assert.rejects(
    () =>
      ensurePythonDependencies("fake-python", ["torch"], ["torch"], {
        taskId,
        label: "Pyannote runtime",
        probeRetryDelayMs: 0,
        installFn: async () => {},
        probeFn: () => "ImportError: DLL load failed: 找不到指定的模块。"
      }),
    /still missing/
  );
  const logText = readTaskLogFile(taskId);
  assert.ok(logText.includes("torch import failed:"));
  assert.ok(logText.includes("Microsoft Visual C++ Redistributable"));
});

// ---------------------------------------------------------------------------
// resolveUv cache + token masking
// ---------------------------------------------------------------------------

test("resolveUv: the result is cached, and a UV_PATH change re-resolves", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-uv-cache-"));
  const fakeA = path.join(dir, "uv-fake-a.exe");
  const fakeB = path.join(dir, "uv-fake-b.exe");
  fs.writeFileSync(fakeA, "");
  fs.writeFileSync(fakeB, "");
  const saved = process.env.UV_PATH;
  try {
    process.env.UV_PATH = fakeA;
    assert.equal(resolveUv(), fakeA);
    // Deleting the binary does not change the answer: the cache is serving it.
    fs.unlinkSync(fakeA);
    assert.equal(resolveUv(), fakeA);
    // An env change busts the cache immediately.
    process.env.UV_PATH = fakeB;
    assert.equal(resolveUv(), fakeB);
  } finally {
    if (saved === undefined) {
      delete process.env.UV_PATH;
    } else {
      process.env.UV_PATH = saved;
    }
  }
});

test("maskTokenForLog: the startup log never prints the real token", () => {
  assert.equal(maskTokenForLog("5f2c9a71d3b8-secret"), "***");
  assert.equal(maskTokenForLog(""), "");
});

// ---------------------------------------------------------------------------
// Process-wide error handlers. Installed on a test import too, they logged and
// swallowed a throw while server.js was still loading (an export that names an
// undefined function): the test file registered no tests and `node --test`
// reported it as one passing test.
// ---------------------------------------------------------------------------

function runNodeScript(script, env) {
  return require("node:child_process").spawnSync(process.execPath, ["-e", script], {
    env: { ...process.env, APP_DATA_DIR, APP_SETTINGS_DIR: APP_DATA_DIR, ...env },
    encoding: "utf8",
    timeout: 30000
  });
}

test("process handlers: a throw while server.js loads fails the requiring test process", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-load-error-"));
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const intactPath = path.join(dir, "server-intact.js");
  const brokenPath = path.join(dir, "server-broken.js");
  fs.writeFileSync(intactPath, source);
  fs.writeFileSync(brokenPath, `${source}\nmodule.exports.injectedLoadError = injectedUndefinedName;\n`);
  // server.js requires its sibling modules relative to itself.
  fs.mkdirSync(path.join(dir, "electron"));
  for (const modulePath of ["local-llm.js", "crisp-asr.js", "electron/cue-quality.js", "electron/whisper-timing.js", "electron/dialogue-review.js", "electron/model-resources.js", "electron/privacy.js", "electron/settings-store.js", "electron/cuda-runtime.js", "electron/resumable-download.js", "electron/speaker-models.js", "electron/speaker-runtime.js", "electron/translation-review.js"]) {
    fs.copyFileSync(path.join(__dirname, "..", modulePath), path.join(dir, modulePath));
  }

  // The copy itself loads cleanly, so only the injected line can fail below.
  const intact = runNodeScript(`require(${JSON.stringify(intactPath)});`, { SUBTITLE_NO_LISTEN: "1" });
  assert.equal(intact.status, 0, intact.stderr);

  const broken = runNodeScript(`require(${JSON.stringify(brokenPath)});`, { SUBTITLE_NO_LISTEN: "1" });
  assert.match(broken.stderr, /ReferenceError: injectedUndefinedName is not defined/);
  assert.notEqual(broken.status, 0, "the load-time ReferenceError was swallowed");
});

test("process handlers: the running server still logs and survives stray async errors", () => {
  const serverPath = path.join(__dirname, "..", "server.js");
  const result = runNodeScript(
    [
      `require(${JSON.stringify(serverPath)});`,
      'setTimeout(() => { throw new Error("stray async error"); }, 0);',
      'Promise.reject(new Error("stray rejection"));',
      'setTimeout(() => { console.log("server survived"); process.exit(0); }, 200);'
    ].join("\n"),
    { SUBTITLE_NO_LISTEN: "", PORT: "0", OPEN_BROWSER: "0" }
  );
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /server survived/);
  assert.match(result.stderr, /\[uncaughtException\] Error: stray async error/);
  assert.match(result.stderr, /\[unhandledRejection\] Error: stray rejection/);
});

// ---------------------------------------------------------------------------
// App-local VC++ runtime top-up (private runtime folder → <venv>/Scripts)
// ---------------------------------------------------------------------------

function makeFakeVcruntimeDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-vcredist-"));
  fs.writeFileSync(path.join(dir, "vcruntime140.dll"), "FAKE-VCRUNTIME-140");
  fs.writeFileSync(path.join(dir, "msvcp140.dll"), "FAKE-MSVCP-140-DLL!");
  // Non-DLL payload (e.g. README.txt) must never be copied.
  fs.writeFileSync(path.join(dir, "README.txt"), "not a dll");
  return dir;
}

test("ensureVcruntimeForVenv: copies explicitly supplied DLLs into the venv Scripts dir and logs once", vcruntimeOnly, () => {
  const taskId = "infra-vcruntime-copy";
  const vcredistDir = makeFakeVcruntimeDir();
  const venvDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-venv-"));
  const copied = ensureVcruntimeForVenv(venvDir, { taskId, vcredistDir });
  assert.deepEqual(copied, ["msvcp140.dll", "vcruntime140.dll"]);
  const scriptsDir = path.join(venvDir, "Scripts");
  assert.equal(fs.readFileSync(path.join(scriptsDir, "vcruntime140.dll"), "utf8"), "FAKE-VCRUNTIME-140");
  assert.equal(fs.readFileSync(path.join(scriptsDir, "msvcp140.dll"), "utf8"), "FAKE-MSVCP-140-DLL!");
  assert.equal(fs.existsSync(path.join(scriptsDir, "README.txt")), false);
  const logText = readTaskLogFile(taskId);
  assert.ok(logText.includes("已从指定目录补入 VC++ 运行库：2 个 DLL"), "copy should be logged");
});

test("ensureVcruntimeForVenv: idempotent — an existing same-size DLL is not rewritten", vcruntimeOnly, () => {
  const vcredistDir = makeFakeVcruntimeDir();
  const venvDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-venv-"));
  ensureVcruntimeForVenv(venvDir, { vcredistDir });
  // Same size as the source, different bytes: a rewrite would clobber this.
  const target = path.join(venvDir, "Scripts", "vcruntime140.dll");
  fs.writeFileSync(target, "tampered-same-size");
  assert.equal("tampered-same-size".length, "FAKE-VCRUNTIME-140".length);
  const second = ensureVcruntimeForVenv(venvDir, { vcredistDir });
  assert.deepEqual(second, []);
  assert.equal(fs.readFileSync(target, "utf8"), "tampered-same-size");
});

test("ensureVcruntimeForVenv: no bundled DLLs (or no venv) returns [] and touches nothing", () => {
  const venvDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-venv-"));
  const missingDir = path.join(os.tmpdir(), "subtitle-vcredist-does-not-exist");
  assert.deepEqual(ensureVcruntimeForVenv(venvDir, { vcredistDir: missingDir }), []);
  const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-vcredist-empty-"));
  assert.deepEqual(ensureVcruntimeForVenv(venvDir, { vcredistDir: emptyDir }), []);
  assert.deepEqual(ensureVcruntimeForVenv("", {}), []);
  assert.equal(fs.existsSync(path.join(venvDir, "Scripts")), false);
});

// ---------------------------------------------------------------------------
// Assembly wiring: a freshly created venv gets the runtime top-up BEFORE any
// dependency install (both dedicated venvs share the pattern).
// ---------------------------------------------------------------------------

async function assertVenvCreationTopsUpVcruntime(venvEnvVar, venvDirName, ensureFn) {
  const baseDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-venv-wiring-"));
  const venvDir = path.join(baseDir, venvDirName);
  const pythonPath = venvPythonPath(venvDir);
  const fakeUv = path.join(baseDir, "uv-fake.exe");
  fs.writeFileSync(fakeUv, "");
  const events = [];
  const savedEnv = { venv: process.env[venvEnvVar], uv: process.env.UV_PATH };
  try {
    process.env[venvEnvVar] = venvDir;
    process.env.UV_PATH = fakeUv;
    const result = await ensureFn("infra-vcruntime-wiring", {
      runProcess: async (_cmd, args) => {
        events.push(["runProcess", args[0]]);
        fs.mkdirSync(path.dirname(pythonPath), { recursive: true });
        fs.writeFileSync(pythonPath, "");
      },
      isUsable: (candidate) => Boolean(candidate) && fs.existsSync(candidate),
      ensureVcruntime: (dir) => {
        events.push(["ensureVcruntime", dir]);
        return ["vcruntime140.dll"];
      }
    });
    assert.equal(result, pythonPath);
    assert.deepEqual(events, [
      ["runProcess", "venv"],
      ["ensureVcruntime", venvDir]
    ]);
  } finally {
    for (const [key, value] of [[venvEnvVar, savedEnv.venv], ["UV_PATH", savedEnv.uv]]) {
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
  }
}

test("ensureFunAsrPython: tops up the app-local VC++ runtime right after venv creation", async () => {
  await assertVenvCreationTopsUpVcruntime("FUNASR_VENV_DIR", ".venv-funasr", ensureFunAsrPython);
});

test("ensurePyannotePython: tops up the app-local VC++ runtime right after venv creation", async () => {
  await assertVenvCreationTopsUpVcruntime("PYANNOTE_VENV_DIR", ".venv-pyannote", ensurePyannotePython);
});

// ---------------------------------------------------------------------------
// ensurePythonDependencies fallback: a DLL-signature probe failure on an OLD
// venv triggers one top-up + re-probe before judging the package missing.
// ---------------------------------------------------------------------------

test("ensurePythonDependencies: a DLL load error triggers the runtime top-up and re-probe (no reinstall)", vcruntimeOnly, async () => {
  const taskId = "infra-vcruntime-reprobe";
  const { venv: venvDir, pythonPath } = makeFakeVenv();
  const probeErrors = ["ImportError: DLL load failed while importing _C: 找不到指定的模块。"];
  let probeCalls = 0;
  let installCalls = 0;
  const toppedUp = [];
  await ensurePythonDependencies(pythonPath, ["torch"], ["torch"], {
    taskId,
    label: "Pyannote runtime",
    probeFn: () => {
      probeCalls += 1;
      return probeErrors.shift() || "";
    },
    installFn: async () => {
      installCalls += 1;
    },
    ensureVcruntime: (dir) => {
      toppedUp.push(dir);
      return ["vcruntime140.dll"];
    }
  });
  assert.equal(probeCalls, 2);
  assert.deepEqual(toppedUp, [venvDir]);
  assert.equal(installCalls, 0, "a successful re-probe must skip the reinstall");
  const logText = readTaskLogFile(taskId);
  assert.ok(logText.includes("import probe passed after the app-local VC++ runtime top-up"));
});

test("ensurePythonDependencies: with nothing to top up, a DLL failure keeps the old install-and-hint path", vcruntimeOnly, async () => {
  const taskId = "infra-vcruntime-noop";
  const { pythonPath } = makeFakeVenv();
  let installCalls = 0;
  await assert.rejects(
    () =>
      ensurePythonDependencies(pythonPath, ["torch"], ["torch"], {
        taskId,
        label: "Pyannote runtime",
        probeRetryDelayMs: 0,
        probeFn: () => "ImportError: DLL load failed: 找不到指定的模块。",
        installFn: async () => {
          installCalls += 1;
        },
        ensureVcruntime: () => []
      }),
    /still missing/
  );
  assert.equal(installCalls, 1);
  const logText = readTaskLogFile(taskId);
  assert.ok(logText.includes("Microsoft Visual C++ Redistributable"));
});
