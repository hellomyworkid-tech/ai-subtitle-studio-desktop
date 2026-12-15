// macOS port: platform-dependent layouts and OS integration.
//   - venv interpreters: <venv>\Scripts\python.exe on Windows, <venv>/bin/python
//     elsewhere (what `uv venv` / `python -m venv` actually create)
//   - dependency sentinels only for real venvs; the VC++ runtime top-up and
//     its install hint only on Windows
//   - tool lookup (uv/ffmpeg/ffprobe) with the minimal PATH Finder gives apps
//   - the Windows-only XXL engine is never required or offered elsewhere
//   - cancelling a task kills the whole process tree
//   - folders and URLs open with the platform launcher
//   - macOS reports CUDA as unsupported instead of "missing"
//   - subtitle font defaults that libass can render on the platform
//   - Hugging Face cache under the home directory without USERPROFILE
//   - FFmpeg install through Homebrew on macOS
// Every assertion is written for the platform running the suite, so the same
// file guards the Windows layout on Windows and the POSIX layout on the Mac.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  venvPythonPath,
  getManagedVenvDir,
  getManagedVenvPythonPath,
  getFunAsrVenvDir,
  getFunAsrPythonPath,
  getPyannoteVenvDir,
  getPyannotePythonPath,
  venvDirFromPythonPath,
  depsSentinelPathForPython,
  ensureVcruntimeForVenv,
  ensurePythonDependencies,
  resolveFfprobe,
  getXxlEngineStatus,
  isXxlEngineRequiredForAsr,
  handleDownloadXxlEngine,
  runProcess,
  killAllTrackedProcesses,
  openFolder,
  openBrowser,
  getCudaStatus,
  normalizeSubtitleStyle,
  sanitizeAppSettings,
  installFfmpegWithHomebrew
} = require("../server.js");

const isWindows = process.platform === "win32";

// A venv the way the platform's tooling lays it out (pyvenv.cfg included).
function makeVenv() {
  const venvDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-venv-"));
  const pythonPath = isWindows ? path.join(venvDir, "Scripts", "python.exe") : path.join(venvDir, "bin", "python");
  fs.mkdirSync(path.dirname(pythonPath), { recursive: true });
  fs.writeFileSync(pythonPath, "");
  fs.writeFileSync(path.join(venvDir, "pyvenv.cfg"), "home = /nowhere\n");
  return { venvDir, pythonPath };
}

test("venv interpreter paths follow the platform layout", () => {
  const { venvDir, pythonPath } = makeVenv();
  assert.equal(venvPythonPath(venvDir), pythonPath);
  assert.equal(getManagedVenvPythonPath(), venvPythonPath(getManagedVenvDir()));
  assert.equal(getFunAsrPythonPath(), venvPythonPath(getFunAsrVenvDir()));
  assert.equal(getPyannotePythonPath(), venvPythonPath(getPyannoteVenvDir()));
});

test("venvDirFromPythonPath / depsSentinelPathForPython recognize a real venv", () => {
  const { venvDir, pythonPath } = makeVenv();
  assert.equal(venvDirFromPythonPath(pythonPath), venvDir);
  assert.equal(depsSentinelPathForPython(pythonPath), path.join(venvDir, ".deps-ok.json"));
  assert.equal(venvDirFromPythonPath(""), "");
  assert.equal(depsSentinelPathForPython(""), "");
});

test("a bare system interpreter is never treated as a venv", { skip: isWindows && "POSIX layout only" }, () => {
  // /usr/bin/python3 has the same <dir>/bin/<python> shape as a venv; without
  // pyvenv.cfg it must not get a sentinel written into /usr.
  const prefix = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-sys-"));
  const pythonPath = path.join(prefix, "bin", "python3");
  fs.mkdirSync(path.dirname(pythonPath), { recursive: true });
  fs.writeFileSync(pythonPath, "");
  assert.equal(venvDirFromPythonPath(pythonPath), "");
  assert.equal(depsSentinelPathForPython(pythonPath), "");
});

test("the VC++ runtime top-up and its hint are Windows-only", { skip: isWindows && "Windows behavior is covered by infrastructure.test.js" }, async () => {
  const vcredistDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-vcredist-"));
  fs.writeFileSync(path.join(vcredistDir, "vcruntime140.dll"), "FAKE");
  const { venvDir, pythonPath } = makeVenv();
  // No DLLs dropped into a macOS/Linux venv.
  assert.deepEqual(ensureVcruntimeForVenv(venvDir, { vcredistDir }), []);
  assert.equal(fs.existsSync(path.join(venvDir, "Scripts")), false);

  // A native-library load failure must not send the user to install the
  // Microsoft Visual C++ Redistributable.
  const taskId = "platform-no-vcredist-hint";
  let toppedUp = 0;
  await assert.rejects(
    () =>
      ensurePythonDependencies(pythonPath, ["torch"], ["torch"], {
        taskId,
        probeRetryDelayMs: 0,
        installFn: async () => {},
        probeFn: () => "ImportError: dlopen(_C.so): error loading library: Library not loaded: @rpath/libtorch.dylib",
        ensureVcruntime: () => {
          toppedUp += 1;
          return ["vcruntime140.dll"];
        }
      }),
    /still missing/
  );
  assert.equal(toppedUp, 0);
  const logPath = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  assert.ok(fs.existsSync(logPath));
  assert.equal(fs.readFileSync(logPath, "utf8").includes("Visual C++"), false);
});

// ---------------------------------------------------------------------------
// Tool lookup: an app started from Finder gets PATH=/usr/bin:/bin:/usr/sbin:/sbin,
// which misses Homebrew (uv, ffmpeg, ffprobe) and ~/.local/bin (uv installer).
// ---------------------------------------------------------------------------

test("a Finder-style PATH gains the Homebrew and ~/.local/bin tool dirs at startup", { skip: isWindows && "POSIX only" }, () => {
  const { spawnSync } = require("node:child_process");
  const script = `
    process.env.SUBTITLE_NO_LISTEN = "1";
    require(${JSON.stringify(path.join(__dirname, "..", "server.js"))});
    process.stdout.write(process.env.PATH);
  `;
  const result = spawnSync(process.execPath, ["-e", script], {
    encoding: "utf8",
    env: { HOME: os.homedir(), PATH: "/usr/bin:/bin:/usr/sbin:/sbin", APP_DATA_DIR }
  });
  assert.equal(result.status, 0, result.stderr);
  const dirs = result.stdout.split(path.delimiter);
  // The inherited entries keep their order and precedence.
  assert.deepEqual(dirs.slice(0, 4), ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]);
  for (const dir of ["/opt/homebrew/bin", "/usr/local/bin", path.join(os.homedir(), ".local", "bin")]) {
    assert.ok(dirs.includes(dir), `${dir} missing from ${result.stdout}`);
  }
});

test("ffprobe is looked up next to an absolute ffmpeg with the platform executable name", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-ffmpeg-"));
  const exe = isWindows ? ".exe" : "";
  fs.writeFileSync(path.join(dir, `ffmpeg${exe}`), "");
  fs.writeFileSync(path.join(dir, `ffprobe${exe}`), "");
  assert.equal(resolveFfprobe(path.join(dir, `ffmpeg${exe}`)), path.join(dir, `ffprobe${exe}`));
});

// ---------------------------------------------------------------------------
// Faster-Whisper-XXL only ships for Windows. Elsewhere the Whisper route must
// run the built-in engine instead of demanding a download that cannot work.
// ---------------------------------------------------------------------------

test("XXL is never required, offered or downloaded off Windows", { skip: isWindows && "XXL is the Windows default" }, async () => {
  const status = getXxlEngineStatus();
  assert.equal(status.supported, false);
  assert.equal(status.installed, false);
  for (const engineVariant of ["", "auto", "xxl", "python"]) {
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant }), false, `engineVariant=${JSON.stringify(engineVariant)}`);
  }
  const res = {
    status: 0,
    body: "",
    writeHead(code) {
      this.status = code;
    },
    end(body) {
      this.body = body;
    }
  };
  await handleDownloadXxlEngine({ headers: {} }, res);
  assert.equal(res.status, 400);
  assert.match(JSON.parse(res.body).error, /Windows/);
});

test("the front end only asks for the XXL download where the engine is supported", () => {
  const appSource = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const match = appSource.match(/function xxlEngineNeedsDownload\([\s\S]*?\r?\n}\r?\n/);
  assert.ok(match, "xxlEngineNeedsDownload not found in app.js");
  const xxlEngineNeedsDownload = new Function(`${match[0]}; return xxlEngineNeedsDownload;`)();
  assert.equal(xxlEngineNeedsDownload(null), false);
  assert.equal(xxlEngineNeedsDownload({ supported: true, installed: false }), true);
  assert.equal(xxlEngineNeedsDownload({ supported: true, installed: true }), false);
  assert.equal(xxlEngineNeedsDownload({ supported: false, installed: false }), false);
  // A server from before the flag existed is a Windows build: keep asking.
  assert.equal(xxlEngineNeedsDownload({ installed: false }), true);
  // The batch pre-flight and the settings hint both go through it.
  const batch = appSource.match(/async function runBatchRecognize\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(batch, /xxlEngineNeedsDownload\(xxlStatus\)/);
  assert.doesNotMatch(batch, /!xxlStatus\.installed/);
  const hint = appSource.match(/function updateXxlEngineHint\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(hint, /xxlEngineNeedsDownload\(latestXxlEngineStatus\)/);
});

// ---------------------------------------------------------------------------
// Cancelling a task takes down the whole process tree (python -> ffmpeg,
// pip -> build helpers). POSIX child.kill() only reaches the direct child.
// ---------------------------------------------------------------------------

function isAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitFor(predicate, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) {
      return true;
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  return predicate();
}

test("cancelling a task also kills the grandchildren", { skip: isWindows && "Windows uses taskkill /T" }, async () => {
  const taskId = "platform-kill-tree";
  const pidFile = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-kill-")), "grandchild.pid");
  // sh (tracked child) starts a sleep (grandchild) and waits on it.
  const run = runProcess("/bin/sh", ["-c", `sleep 60 & echo $! > "${pidFile}"; wait`], { taskId }).catch((error) => error);
  assert.ok(await waitFor(() => fs.existsSync(pidFile) && fs.readFileSync(pidFile, "utf8").trim(), 5000), "grandchild never started");
  const grandchild = Number(fs.readFileSync(pidFile, "utf8").trim());
  assert.ok(isAlive(grandchild));

  assert.ok(killAllTrackedProcesses() >= 1);
  const gone = await waitFor(() => !isAlive(grandchild), 3000);
  if (!gone) {
    process.kill(grandchild, "SIGKILL");
  }
  assert.ok(gone, "the grandchild outlived the cancelled task");
  // The surviving grandchild also held the stdout pipe open, so the task
  // itself never settled until it exited on its own.
  await run;
});

test("Windows: timing out a task kills grandchild processes too (parity with POSIX killTimedOutChild)", { skip: !isWindows && "Windows only" }, async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-win-timeout-kill-"));
  const pidFile = path.join(dir, "grandchild.pid");
  const parentScript = path.join(dir, "parent.js");
  fs.writeFileSync(
    parentScript,
    `const cp = require("node:child_process");
     const fs = require("node:fs");
     const child = cp.spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore", windowsHide: true });
     fs.writeFileSync(${JSON.stringify(pidFile)}, String(child.pid));
     setInterval(() => {}, 1000);`
  );
  let grandchildPid = 0;
  t.after(() => {
    if (grandchildPid && isAlive(grandchildPid)) {
      try {
        process.kill(grandchildPid);
      } catch {}
    }
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const run = runProcess(process.execPath, [parentScript], { taskId: "win-timeout-tree", timeoutMs: 800 }).catch((error) => error);
  assert.ok(await waitFor(() => fs.existsSync(pidFile) && fs.readFileSync(pidFile, "utf8").trim(), 5000), "grandchild never started");
  grandchildPid = Number(fs.readFileSync(pidFile, "utf8").trim());
  assert.ok(isAlive(grandchildPid));
  const err = await run;
  assert.match(String(err?.message || err), /timed out/i);
  const gone = await waitFor(() => !isAlive(grandchildPid), 3000);
  assert.ok(gone, "grandchild outlived the timed-out Windows task");
});

test("runFasterWhisperXxlAsr and killTimedOutChild use killProcessTree and server cleans up on Windows SIGINT", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const xxlFn = source.match(/async function runFasterWhisperXxlAsr\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.doesNotMatch(xxlFn, /\bchild\.kill\(/, "runFasterWhisperXxlAsr should use killProcessTree instead of bare child.kill()");
  assert.match(xxlFn, /killProcessTree\(child\)/);
  const timeoutKillFn = source.match(/function killTimedOutChild\(child\) \{[\s\S]*?\r?\n}/)[0];
  assert.match(timeoutKillFn, /killProcessTree\(child\)/);
  assert.doesNotMatch(timeoutKillFn, /process\.platform !== "win32"/, "Windows timeouts should also kill the full process tree");
  const listenBlock = source.slice(source.indexOf("if (!process.env.SUBTITLE_NO_LISTEN)"), source.indexOf("server.listen(port"));
  assert.doesNotMatch(listenBlock, /if \(process\.platform !== "win32"\)/, "SIGINT/SIGTERM cleanup should run on Windows too");
});

// ---------------------------------------------------------------------------
// Opening folders / URLs goes through the platform launcher.
// ---------------------------------------------------------------------------

test("folders and URLs open with the platform launcher", { skip: isWindows && "Windows keeps explorer.exe / cmd start" }, () => {
  const childProcessModule = require("node:child_process");
  const realSpawn = childProcessModule.spawn;
  const calls = [];
  childProcessModule.spawn = (command, args, options) => {
    calls.push({ command, args, options });
    return { on() {}, unref() {} };
  };
  try {
    openFolder("/tmp/some folder");
    openBrowser("http://127.0.0.1:5177/?token=x");
  } finally {
    childProcessModule.spawn = realSpawn;
  }
  const launcher = process.platform === "darwin" ? "open" : "xdg-open";
  assert.deepEqual(calls.map(({ command, args }) => [command, args]), [
    [launcher, ["/tmp/some folder"]],
    [launcher, ["http://127.0.0.1:5177/?token=x"]]
  ]);
  for (const { options } of calls) {
    assert.equal(options.detached, true);
    assert.equal(options.stdio, "ignore");
  }
});

// ---------------------------------------------------------------------------
// macOS has no NVIDIA CUDA: report it as unsupported without probing.
// ---------------------------------------------------------------------------

test("CUDA is reported unsupported on macOS without spawning any probe", { skip: process.platform !== "darwin" && "macOS only" }, () => {
  const childProcessModule = require("node:child_process");
  const real = { spawn: childProcessModule.spawn, spawnSync: childProcessModule.spawnSync };
  const spawned = [];
  childProcessModule.spawn = (command) => {
    spawned.push(command);
    throw new Error("unexpected spawn");
  };
  childProcessModule.spawnSync = (command) => {
    spawned.push(command);
    return { status: 1, stdout: "", stderr: "", error: new Error("unexpected spawnSync") };
  };
  let status;
  try {
    status = getCudaStatus();
  } finally {
    Object.assign(childProcessModule, real);
  }
  assert.deepEqual(spawned, []);
  assert.equal(status.supported, false);
  assert.equal(status.hasNvidiaGpu, false);
  assert.equal(status.cudaRuntimeReady, false);
  assert.deepEqual(status.missingRuntimeDlls, []);
  assert.doesNotMatch(status.cudaRuntimeMessage, /\.dll/);
});

test("the front end hides the CUDA controls when the server says unsupported", () => {
  const appSource = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const refresh = appSource.match(/async function refreshCudaStatus\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(refresh, /result\.supported === false/);
  assert.match(appSource, /function applyCudaSupportUi\(/);
});

// ---------------------------------------------------------------------------
// Subtitle fonts: libass on macOS (CoreText) cannot reach Microsoft YaHei or
// PingFang SC — most CJK glyphs burn in as boxes — while Hiragino Sans GB
// covers simplified Chinese and Japanese.
// ---------------------------------------------------------------------------

test("the default subtitle font is one libass can render on the platform", () => {
  const expected = process.platform === "darwin" ? "Hiragino Sans GB" : "Microsoft YaHei";
  assert.equal(normalizeSubtitleStyle({}).fontName, expected);
  assert.equal(sanitizeAppSettings({}).subtitleStyle.fontName, expected);
  // An explicit choice is still respected.
  assert.equal(normalizeSubtitleStyle({ fontName: "Songti SC" }).fontName, "Songti SC");
});

test("the Mac font list offers only fonts that render CJK through libass", () => {
  const appSource = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const match = appSource.match(/const MAC_SUBTITLE_FONTS = (\[[^\]]*\]);/);
  assert.ok(match, "MAC_SUBTITLE_FONTS not found in app.js");
  const fonts = JSON.parse(match[1]);
  assert.equal(fonts[0], "Hiragino Sans GB");
  for (const broken of ["Microsoft YaHei", "PingFang SC", "SimHei"]) {
    assert.ok(!fonts.includes(broken), `${broken} renders boxes on macOS`);
  }
  // No hard-coded Windows font fallback left in the front end.
  assert.doesNotMatch(appSource, /\|\| "Microsoft YaHei"/);
});

// ---------------------------------------------------------------------------
// Hugging Face cache: without USERPROFILE (macOS/Linux) the roots were empty
// and the pyannote model cache dir came back undefined.
// ---------------------------------------------------------------------------

test("the Hugging Face cache defaults to ~/.cache/huggingface without USERPROFILE", { skip: isWindows && "USERPROFILE is always set on Windows" }, () => {
  const { spawnSync } = require("node:child_process");
  const script = `
    process.env.SUBTITLE_NO_LISTEN = "1";
    const server = require(${JSON.stringify(path.join(__dirname, "..", "server.js"))});
    process.stdout.write(JSON.stringify({ home: process.env.HF_HOME || "", roots: server.getHuggingFaceCacheRoots() }));
  `;
  const env = { HOME: os.homedir(), PATH: process.env.PATH, APP_DATA_DIR };
  const result = spawnSync(process.execPath, ["-e", script], { encoding: "utf8", env });
  assert.equal(result.status, 0, result.stderr);
  const { home, roots } = JSON.parse(result.stdout);
  assert.equal(home, path.join(os.homedir(), ".cache", "huggingface"));
  assert.equal(roots[0], path.join(os.homedir(), ".cache", "huggingface", "hub"));
});

// ---------------------------------------------------------------------------
// FFmpeg install on macOS: Homebrew plays winget's role.
// ---------------------------------------------------------------------------

function captureRes() {
  return {
    status: 0,
    body: "",
    writeHead(code) {
      this.status = code;
    },
    end(body) {
      this.body = body;
    },
    json() {
      return JSON.parse(this.body);
    }
  };
}

test("macOS installs FFmpeg with Homebrew, or explains how without it", async () => {
  const noBrew = captureRes();
  await installFfmpegWithHomebrew(noBrew, "platform-ffmpeg-nobrew", { brewAvailable: () => false });
  assert.equal(noBrew.status, 400);
  assert.match(noBrew.json().error, /brew\.sh/);
  assert.match(noBrew.json().error, /brew install ffmpeg/);

  const calls = [];
  const withBrew = captureRes();
  await installFfmpegWithHomebrew(withBrew, "platform-ffmpeg-brew", {
    brewAvailable: () => true,
    runProcess: async (command, args) => {
      calls.push([command, args]);
    },
    getStatus: () => ({ installed: true, path: "ffmpeg" })
  });
  assert.deepEqual(calls, [["brew", ["install", "ffmpeg"]]]);
  assert.equal(withBrew.status, 200);
  assert.equal(withBrew.json().method, "homebrew");

  const failed = captureRes();
  await installFfmpegWithHomebrew(failed, "platform-ffmpeg-brew-fail", {
    brewAvailable: () => true,
    runProcess: async () => {
      throw new Error("Error: No available formula");
    },
    getStatus: () => ({ installed: false })
  });
  assert.equal(failed.status, 500);
  assert.match(failed.json().error, /No available formula/);

  // The install endpoint takes this route on macOS instead of winget/download.
  const serverSource = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const handler = serverSource.match(/async function handleInstallFfmpeg\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(handler, /process\.platform === "darwin"[\s\S]*installFfmpegWithHomebrew\(/);
});

// ---------------------------------------------------------------------------
// npm run dev:asr used cmd's `set X=..&&` syntax: under sh it still started
// the server but silently dropped every variable (ASR stayed "placeholder").
// ---------------------------------------------------------------------------

test("npm run dev:asr applies its ASR settings in any shell", async () => {
  const { spawn } = require("node:child_process");
  const http = require("node:http");
  const port = 20000 + Math.floor(Math.random() * 20000);
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-platform-devasr-"));
  const child = spawn(isWindows ? "npm.cmd" : "npm", ["run", "--silent", "dev:asr"], {
    cwd: path.join(__dirname, ".."),
    env: { ...process.env, SUBTITLE_NO_LISTEN: "", ASR_ENGINE: "", PORT: String(port), APP_DATA_DIR: dataDir, APP_SETTINGS_DIR: dataDir },
    detached: !isWindows,
    shell: isWindows,
    stdio: "ignore"
  });
  const getHealth = () =>
    new Promise((resolve) => {
      const request = http.get({ host: "127.0.0.1", port, path: "/api/health", timeout: 1000 }, (response) => {
        let body = "";
        response.on("data", (chunk) => (body += chunk));
        response.on("end", () => resolve(JSON.parse(body)));
      });
      request.on("error", () => resolve(null));
      request.on("timeout", () => request.destroy());
    });
  try {
    let health = null;
    for (let attempt = 0; attempt < 60 && !health; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 200));
      health = await getHealth();
    }
    assert.ok(health, "dev:asr server never answered");
    assert.equal(health.asrEngine, "faster-whisper");
  } finally {
    try {
      if (isWindows) {
        require("node:child_process").spawnSync("taskkill", ["/pid", String(child.pid), "/T", "/F"]);
      } else {
        process.kill(-child.pid, "SIGTERM");
      }
    } catch {}
  }
});

// ---------------------------------------------------------------------------
// Packaged macOS app: data must never be written inside the .app bundle
// (breaks its code signature, lost on update) -> ~/Library/Application Support.
// ---------------------------------------------------------------------------

test("the packaged macOS app keeps its data in userData, not next to the executable", () => {
  const src = fs.readFileSync(path.join(__dirname, "..", "electron", "main.js"), "utf8");
  const packaged = src.match(/if \(app\.isPackaged\) \{\s*const exeDataDir[\s\S]*?\n\}/);
  assert.ok(packaged, "packaged data-dir block not found");
  assert.match(packaged[0], /process\.platform === "darwin"/);
  assert.match(packaged[0], /process\.platform === "darwin"[\s\S]*?fallbackDataDir/);
});
