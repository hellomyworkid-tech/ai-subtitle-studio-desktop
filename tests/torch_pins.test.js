// The diarization runtimes pin torch/torchaudio, but the packages installed
// after the pin did not repeat it. In Oct 2026 `uv pip install
// pyannote.audio==3.4.0` resolved speechbrain 1.1.2, which pulled torch
// 2.15 and torchaudio 2.11 over the pinned 2.5.1; torchaudio 2.9+ dropped
// AudioMetaData, so pyannote.audio no longer imported and every run fell back
// to cam++ ("pyannote.audio is still missing"). Every later install in a
// pinned runtime now carries the pins, which also heals a broken venv.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-torch-pins-test-"));

const {
  ensurePyannoteDependencies,
  ensurePythonDependencies,
  DIARIZATION_DEPENDENCY_PACKAGES,
  FUNASR_RUNTIME_PACKAGES,
  PYANNOTE_TORCH_PACKAGES
} = require("../server.js");

function pyannoteCalls(options) {
  const calls = [];
  return {
    calls,
    options: {
      getInstalledTorchDevice: () => options.installed,
      installPackages: async () => {},
      ensureDependencies: async (pythonPath, importNames, packageNames, opts = {}) => {
        calls.push({ importNames, packageNames, options: opts });
      },
      runCudaSmokeCheck: () => true,
      ...options
    }
  };
}

test("pyannote.audio installs with the planned torch/torchaudio pinned (cpu and CUDA flavors)", async () => {
  for (const [label, options, flavor] of [
    ["cpu", { device: "cpu", installed: "cpu" }, "cpu"],
    ["cuda", { device: "cuda", installed: "cuda", gpuInfo: { blackwell: false } }, "cu121"],
    ["blackwell", { device: "cuda", installed: "cuda", gpuInfo: { blackwell: true } }, "cu128"]
  ]) {
    const { calls, options: stubbed } = pyannoteCalls(options);
    await ensurePyannoteDependencies(`fake-python-${label}`, `torch-pins-${label}`, stubbed);
    const pyannote = calls.find((call) => call.importNames.includes("pyannote.audio"));
    assert.ok(pyannote, label);
    for (const pin of PYANNOTE_TORCH_PACKAGES[flavor]) {
      assert.ok(pyannote.packageNames.includes(pin), `${label}: ${pin} missing from ${pyannote.packageNames.join(" ")}`);
    }
    if (options.device === "cuda") {
      assert.match(String(pyannote.options?.extraIndexUrl || ""), new RegExp(`/whl/${flavor}$`), `${label}: CUDA extraIndexUrl missing`);
    } else {
      assert.equal(pyannote.options?.extraIndexUrl, undefined, "CPU install does not pass a CUDA extraIndexUrl");
    }
  }
});

test("FunASR and cam++ installs keep the FunASR torch pins", () => {
  for (const list of [FUNASR_RUNTIME_PACKAGES, DIARIZATION_DEPENDENCY_PACKAGES]) {
    assert.ok(list.includes("torch==2.8.0"), list.join(" "));
    assert.ok(list.includes("torchaudio==2.8.0"), list.join(" "));
    assert.ok(!list.includes("torchaudio"), "no unpinned torchaudio");
  }
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  assert.ok(FUNASR_RUNTIME_PACKAGES.includes("funasr==1.5.0"));
  assert.match(source, /\["funasr", "modelscope"\],\s*wheels \? \[FUNASR_PACKAGE, "modelscope", \.\.\.wheels\] : FUNASR_RUNTIME_PACKAGES,/);
  const { wheelPlan } = require("../electron/speaker-runtime");
  const pinned = wheelPlan("funasr", "cache").map(file =>
    path.basename(file.destPath).split("+")[0].replace("-", "=="));
  assert.deepEqual(pinned, ["torch==2.8.0", "torchaudio==2.8.0"]);
});

test("a package that installs but cannot import is reported with its real error", async () => {
  const detail = [
    "Traceback (most recent call last):",
    '  File "pyannote/audio/core/io.py", line 60, in <module>',
    "    ) -> torchaudio.AudioMetaData:",
    "AttributeError: module 'torchaudio' has no attribute 'AudioMetaData'"
  ].join("\n");
  await assert.rejects(
    ensurePythonDependencies("fake-python", ["pyannote.audio"], ["pyannote.audio==3.4.0"], {
      label: "pyannote runtime",
      probeFn: () => detail,
      installFn: async () => {},
      probeRetryDelayMs: 0
    }),
    /pyannote runtime is incomplete: pyannote\.audio is still missing or broken \(AttributeError: module 'torchaudio' has no attribute 'AudioMetaData'\)/
  );
});
