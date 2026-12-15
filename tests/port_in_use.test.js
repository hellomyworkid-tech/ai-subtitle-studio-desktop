// Port 5177 taken (e.g. a dev server running while the installed app
// starts): server.js used to process.exit(1) inside the Electron main
// process, so the app vanished without a word. Under the desktop shell the
// error is now kept for main.js to show; `node server.js` still exits.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const REPO = path.join(__dirname, "..");

function withBusyPort(fn) {
  return new Promise((resolve, reject) => {
    const blocker = net.createServer();
    blocker.listen(0, "127.0.0.1", () => {
      const { port } = blocker.address();
      Promise.resolve()
        .then(() => fn(port))
        .then(resolve, reject)
        .finally(() => blocker.close());
    });
  });
}

function runServer(port, extraEnv) {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-port-test-"));
  const script = "const s = require('./server.js'); setTimeout(() => { const e = s.getServerStartupError && s.getServerStartupError(); console.log('STARTUP_ERROR=' + (e ? e.message : '')); process.exit(0); }, 800);";
  const env = { ...process.env, PORT: String(port), APP_DATA_DIR: dataDir, APP_SETTINGS_DIR: dataDir, OPEN_BROWSER: "0", ...extraEnv };
  delete env.SUBTITLE_NO_LISTEN;
  return spawnSync(process.execPath, ["-e", script], { cwd: REPO, env, encoding: "utf8", timeout: 20000 });
}

test("desktop shell: a taken port is reported to the shell instead of exiting", async () => {
  await withBusyPort((port) => {
    const result = runServer(port, { SUBTITLE_DESKTOP_SHELL: "1" });
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, new RegExp(`STARTUP_ERROR=端口 ${port} 已被占用`));
  });
});

test("node server.js: a taken port still exits with code 1", async () => {
  await withBusyPort((port) => {
    const result = runServer(port, {});
    assert.equal(result.status, 1);
    assert.doesNotMatch(result.stdout, /STARTUP_ERROR=/);
  });
});

test("main.js marks the desktop shell and fails startup with the server's error", () => {
  const main = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");
  assert.match(main, /process\.env\.SUBTITLE_DESKTOP_SHELL = "1";/);
  assert.match(main, /const startupError = require\(serverPath\)\.getServerStartupError\?\.\(\);\s*if \(startupError\) \{\s*reject\(startupError\);/);
});
