// The built-in faster-whisper runtime the app installs on demand:
//   - PyAV 19 removed av.open(metadata_errors=...), which faster-whisper 1.2.1
//     passes, so every transcription died with a TypeError. The install keeps
//     PyAV < 19, and an environment that already has 19 counts as broken so it
//     gets repaired instead of passing the bare `import faster_whisper` probe.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-asr-deps-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  FASTER_WHISPER_PACKAGES,
  probeFasterWhisperRuntime,
  ensurePythonDependencies
} = require("../server.js");

function findTestPython() {
  const candidates = [
    process.env.PYTHON_PATH,
    "python3",
    "python",
    ...(process.platform === "win32"
      ? [
          path.join(process.env.LOCALAPPDATA || "", "Programs", "Python", "Python312", "python.exe"),
          path.join(process.env.USERPROFILE || "", "AppData", "Local", "Programs", "Python", "Python312", "python.exe")
        ]
      : [])
  ].filter((candidate) => candidate && !/[\\/]uv[\\/]python[\\/]/i.test(candidate));
  for (const candidate of candidates) {
    const probe = childProcess.spawnSync(candidate, ["--version"], { encoding: "utf8", windowsHide: true });
    if (!probe.error && probe.status === 0 && /Python 3\./.test(`${probe.stdout}${probe.stderr}`)) {
      return candidate;
    }
  }
  return "";
}

const TEST_PYTHON = findTestPython();

// Stub faster_whisper/av packages in a temp dir loaded via PYTHONPATH so the
// real Python interpreter runs the PyAV probe on both Windows and POSIX. No
// bytecode cache: the version swap rewrites av/__init__.py within the same
// second at the same size ("19.0.1" / "18.0.0"), which a cached .pyc cannot
// tell apart.
function makeStubPython(t, avVersion) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-asr-deps-stub-"));
  for (const pkg of ["faster_whisper", "av"]) {
    fs.mkdirSync(path.join(dir, pkg));
  }
  fs.writeFileSync(path.join(dir, "faster_whisper", "__init__.py"), "");
  const setAvVersion = (version) => fs.writeFileSync(path.join(dir, "av", "__init__.py"), `__version__ = "${version}"\n`);
  setAvVersion(avVersion);
  const savedPythonPath = process.env.PYTHONPATH;
  const savedNoBytecode = process.env.PYTHONDONTWRITEBYTECODE;
  process.env.PYTHONPATH = savedPythonPath ? `${dir}${path.delimiter}${savedPythonPath}` : dir;
  process.env.PYTHONDONTWRITEBYTECODE = "1";
  t.after(() => {
    if (savedPythonPath === undefined) delete process.env.PYTHONPATH;
    else process.env.PYTHONPATH = savedPythonPath;
    if (savedNoBytecode === undefined) delete process.env.PYTHONDONTWRITEBYTECODE;
    else process.env.PYTHONDONTWRITEBYTECODE = savedNoBytecode;
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return { pythonPath: TEST_PYTHON, setAvVersion };
}

test("the on-demand ASR install keeps PyAV below 19", () => {
  assert.ok(FASTER_WHISPER_PACKAGES.includes("faster-whisper"));
  assert.ok(FASTER_WHISPER_PACKAGES.includes("av<19"));
  const requirements = fs.readFileSync(path.join(__dirname, "..", "requirements-asr.txt"), "utf8");
  assert.match(requirements, /^av<19$/m);
  // Every runtime install of faster-whisper goes through the pinned list and
  // the version-aware probe.
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  assert.doesNotMatch(source, /\["faster-whisper"\]|"huggingface-hub", "faster-whisper"\]/);
  assert.equal((source.match(/probeFn: probeFasterWhisperRuntime/g) || []).length, 3);
});

test("PyAV 19 fails the faster-whisper probe; 18 passes", { skip: !TEST_PYTHON && "needs Python 3" }, (t) => {
  const { pythonPath, setAvVersion } = makeStubPython(t, "19.0.1");
  assert.match(probeFasterWhisperRuntime(pythonPath, "faster_whisper"), /PyAV 19\.0\.1/);
  setAvVersion("18.0.0");
  assert.equal(probeFasterWhisperRuntime(pythonPath, "faster_whisper"), "");
});

test("an environment that already pulled PyAV 19 is repaired", { skip: !TEST_PYTHON && "needs Python 3" }, async (t) => {
  const { pythonPath, setAvVersion } = makeStubPython(t, "19.0.1");
  const installs = [];
  await ensurePythonDependencies(pythonPath, ["faster_whisper"], FASTER_WHISPER_PACKAGES, {
    taskId: "asr-deps-repair",
    probeFn: probeFasterWhisperRuntime,
    probeRetryDelayMs: 0,
    installFn: async (_python, packages) => {
      installs.push(packages);
      setAvVersion("18.0.0");
    }
  });
  assert.deepEqual(installs, [FASTER_WHISPER_PACKAGES]);
});
