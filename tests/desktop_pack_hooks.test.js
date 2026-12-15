// Tests for the S4 desktop packaging fixes:
//   - scripts/before-pack.js / scripts/afterpack-icon.js user-data stash hooks
//     (functional, run against temp copies so the real release/ dir is safe)
//   - electron/main.js portability + tray/exit changes (static assertions;
//     the module needs electron, so it cannot be required here).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const REPO = path.join(__dirname, "..");

test("Windows resource editing preserves Unicode metadata and discards failed edits", t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "字幕 测试-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const name = "字幕工坊";
  const file = path.join(dir, name + ".exe");
  const icon = path.join(dir, "图标.ico");
  fs.writeFileSync(file, "original");
  fs.writeFileSync(icon, "icon");
  const script = require.resolve("../scripts/embed-win-icon.js");
  const cached = require.cache[script];
  delete require.cache[script];
  t.after(() => {
    delete require.cache[script];
    if (cached) require.cache[script] = cached;
  });
  t.mock.method(require("node:child_process"), "spawnSync", (tool, args, { cwd }) => {
    assert.ok(path.isAbsolute(tool));
    assert.deepEqual(args.slice(0, 3), ["app.exe", "--set-icon", "icon.ico"]);
    assert.equal(args.at(-1), name + ".exe");
    assert.equal(fs.readFileSync(path.join(cwd, args[2]), "utf8"), "icon");
    const copy = path.join(cwd, args[0]);
    assert.equal(fs.readFileSync(copy, "utf8"), "original");
    const success = path.basename(tool) === "working.exe";
    fs.writeFileSync(copy, success ? "patched" : "partial");
    return { status: success ? 0 : 1 };
  });
  const { patchExecutable } = require(script);
  const patch = tools => patchExecutable(tools, file, { productName: name, iconPath: icon });
  assert.equal(patch(["broken.exe"]), false);
  assert.equal(fs.readFileSync(file, "utf8"), "original");
  assert.equal(patch(["broken.exe", "working.exe"]), true);
  assert.equal(fs.readFileSync(file, "utf8"), "patched");
  assert.equal(fs.readdirSync(dir).length, 2);
});

// Copy the hook scripts into a fake project layout:
//   tmp/scripts/*.js, tmp/package.json, tmp/release/win-unpacked/...
// The hooks resolve paths from __dirname, so the copies operate on tmp only.
function makeFakeProject() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pack-hooks-test-"));
  fs.mkdirSync(path.join(tmp, "scripts"), { recursive: true });
  for (const file of ["before-pack.js", "afterpack-icon.js", "embed-win-icon.js"]) {
    fs.copyFileSync(path.join(REPO, "scripts", file), path.join(tmp, "scripts", file));
  }
  fs.writeFileSync(path.join(tmp, "package.json"), JSON.stringify({ build: { productName: "TestApp" } }));
  const appOutDir = path.join(tmp, "release", "win-unpacked");
  fs.mkdirSync(appOutDir, { recursive: true });
  return {
    tmp,
    appOutDir,
    dataDir: path.join(appOutDir, "data"),
    stashDir: path.join(tmp, "release", ".userdata-stash"),
    beforePack: require(path.join(tmp, "scripts", "before-pack.js")),
    afterPack: require(path.join(tmp, "scripts", "afterpack-icon.js"))
  };
}

function writeMarker(dir, text) {
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "marker.txt"), text);
}

function afterPackContext(fake) {
  return {
    electronPlatformName: "win32",
    appOutDir: fake.appOutDir,
    // afterPack only restores the stash for dir-only builds (distributable
    // targets keep user data out of the package; embed-win-icon.js restores
    // it after packaging). These tests exercise the dir-build path.
    targets: [{ name: "dir" }],
    packager: { projectDir: fake.tmp, appInfo: { productFilename: "TestApp" } }
  };
}

test("embed-win-icon restores the data stash even when it stops early", () => {
  // No icon / no rcedit / no exe in the fake project: every early exit path.
  const fake = makeFakeProject();
  writeMarker(fake.stashDir, "user-data");
  const result = require("node:child_process").spawnSync(process.execPath, [path.join(fake.tmp, "scripts", "embed-win-icon.js")], {
    encoding: "utf8",
    timeout: 20000
  });
  assert.ok(fs.existsSync(path.join(fake.dataDir, "marker.txt")), `stash not restored: ${result.stdout}${result.stderr}`);
  assert.equal(fs.readFileSync(path.join(fake.dataDir, "marker.txt"), "utf8"), "user-data");
  assert.ok(!fs.existsSync(fake.stashDir));
});

test("beforePack stashes an existing data dir", async () => {
  const fake = makeFakeProject();
  writeMarker(fake.dataDir, "user-data");
  await fake.beforePack();
  assert.ok(!fs.existsSync(fake.dataDir), "data dir should be stashed away");
  assert.equal(fs.readFileSync(path.join(fake.stashDir, "marker.txt"), "utf8"), "user-data");
});

test("beforePack restores a leftover stash AND stashes it again (no early return)", async () => {
  const fake = makeFakeProject();
  // Simulate a previous build that died after stashing: stash exists, data gone.
  writeMarker(fake.stashDir, "recovered");
  await fake.beforePack();
  // The data must end up STASHED (not restored-and-left): electron-builder
  // would wipe a restored data dir along with the appOutDir otherwise.
  assert.ok(!fs.existsSync(fake.dataDir), "data must not be left in place to be wiped");
  assert.equal(fs.readFileSync(path.join(fake.stashDir, "marker.txt"), "utf8"), "recovered");
});

test("beforePack with data + stale stash stashes data (old stash cleared)", async () => {
  const fake = makeFakeProject();
  writeMarker(fake.dataDir, "current");
  writeMarker(fake.stashDir, "stale");
  await fake.beforePack();
  assert.ok(!fs.existsSync(fake.dataDir));
  assert.equal(fs.readFileSync(path.join(fake.stashDir, "marker.txt"), "utf8"), "current");
});

test("beforePack without data or stash is a no-op", async () => {
  const fake = makeFakeProject();
  await fake.beforePack();
  assert.ok(!fs.existsSync(fake.dataDir));
  assert.ok(!fs.existsSync(fake.stashDir));
});

test("afterPack restores the stash even when icon patching fails", async () => {
  const fake = makeFakeProject();
  writeMarker(fake.stashDir, "keep-me");
  // Exe exists but assets/app-icon.ico does not -> the hook throws mid-way.
  fs.writeFileSync(path.join(fake.appOutDir, "TestApp.exe"), "MZ-fake");
  await assert.rejects(() => fake.afterPack(afterPackContext(fake)), /icon file not found/);
  assert.equal(fs.readFileSync(path.join(fake.dataDir, "marker.txt"), "utf8"), "keep-me");
  assert.ok(!fs.existsSync(fake.stashDir), "stash must be consumed by the restore");
});

test("afterPack restores the stash when the exe is missing (early return path)", async () => {
  const fake = makeFakeProject();
  writeMarker(fake.stashDir, "keep-me-too");
  await fake.afterPack(afterPackContext(fake)); // warns and returns, must not throw
  assert.equal(fs.readFileSync(path.join(fake.dataDir, "marker.txt"), "utf8"), "keep-me-too");
});

test("afterPack on non-win32 leaves everything untouched", async () => {
  const fake = makeFakeProject();
  writeMarker(fake.stashDir, "untouched");
  const context = afterPackContext(fake);
  context.electronPlatformName = "linux";
  await fake.afterPack(context);
  assert.ok(fs.existsSync(fake.stashDir));
  assert.ok(!fs.existsSync(fake.dataDir));
});

// ---------------------------------------------------------------------------
// Static assertions on the hook sources and electron/main.js.
// ---------------------------------------------------------------------------

test("static: before-pack aborts the build when the stash fails", () => {
  const src = fs.readFileSync(path.join(REPO, "scripts", "before-pack.js"), "utf8");
  assert.match(src, /throw new Error\(`preserve-userdata: stash failed/);
  assert.ok(!/console\.warn\(`preserve-userdata: stash failed/.test(src), "stash failure must not be a warning");
  // The restore-leftover branch must fall through, not return.
  const branch = src.slice(src.indexOf("restored leftover stash"), src.indexOf("restored leftover stash") + 200);
  assert.ok(!branch.includes("return;"), "restore branch must fall through to the stash flow");
});

test("static: afterpack restores first and re-guarantees it in finally", () => {
  const src = fs.readFileSync(path.join(REPO, "scripts", "afterpack-icon.js"), "utf8");
  const tryIndex = src.indexOf("try {");
  const firstRestore = src.indexOf("restoreUserData(context);");
  // macOS also reads productFilename for its bundle audit. Only the
  // Windows executable is part of the icon patching sequence.
  const iconWork = src.indexOf("const productName = context.packager.appInfo.productFilename;");
  const finallyIndex = src.indexOf("} finally {");
  assert.ok(tryIndex > 0 && firstRestore > tryIndex && firstRestore < iconWork, "restore must run before icon work");
  assert.ok(finallyIndex > iconWork, "finally block must follow the icon work");
  assert.match(src.slice(finallyIndex), /restoreUserData\(context\);/);
});

test("static: main.js portable HF cache, window-state migration, probe cleanup", () => {
  const src = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");
  assert.match(src, /if \(app\.isPackaged\) \{\s*\/\/ Portable mode[\s\S]*?path\.join\(process\.env\.APP_DATA_DIR, "\.hf-cache"\)/);
  assert.match(src, /process\.env\.PYANNOTE_CACHE = path\.join\(hfCacheDir, "hub"\);/);
  // Dev path keeps the home-dir default.
  assert.match(src, /\} else \{\s*process\.env\.HF_HOME \|\|= path\.join\(app\.getPath\("home"\)/);
  // window-state.json moved to APP_DATA_DIR with a legacy fallback read.
  assert.match(src, /let windowStatePath = legacyWindowStatePath;/);
  assert.match(src, /windowStatePath = path\.join\(process\.env\.APP_DATA_DIR, "window-state\.json"\);/);
  assert.match(src, /readWindowStateFile\(legacyWindowStatePath\)/);
  // Probe failure removes the (possibly just-created) empty dir.
  assert.match(src, /fs\.rmdirSync\(dir\);/);
});

test("static: main.js close handler retries a transient null and hides instead of quitting", () => {
  const src = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");
  const closeBlock = src.slice(src.indexOf('mainWindow.on("close"'));
  assert.match(closeBlock, /setTimeout\(resolve, 1500\)/);
  // Two null outcomes: after the retry, still-null hides to tray (no destroy).
  const nullBranches = closeBlock.split("active === null").length - 1;
  assert.ok(nullBranches >= 2, "expected a null check before AND after the retry");
  assert.match(closeBlock, /Still unreachable: hide to the tray[\s\S]*?win\.hide\(\);\s*startTaskPolling\(\);/);
});

test("static: tray quit also persists the window state", () => {
  const src = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");
  const forceQuit = src.slice(src.indexOf("function forceQuit()"), src.indexOf("function createTray()"));
  assert.match(forceQuit, /saveWindowState\(mainWindow\);/);
});

test("release scripts pin the bundled Python and disable implicit uploads", () => {
  const src = fs.readFileSync(path.join(REPO, "scripts", "prepare-runtime.js"), "utf8");
  assert.match(src, /verifyArchive\(archive, digest\)/);
  assert.doesNotMatch(src, /uv.*pip.*install|requirements-asr|findPython|os\.homedir/);
  const pkg = JSON.parse(fs.readFileSync(path.join(REPO, "package.json"), "utf8"));
  for (const [name, command] of Object.entries(pkg.scripts)) {
    if (name.startsWith("dist:")) {
      assert.match(command, /^npm run prepare:runtime(?: -- --arm64)? && electron-builder .* --publish never/);
      if (name === "dist:mac") assert.match(command, /prepare:runtime -- --arm64/);
    }
  }
  const mac = pkg.build.mac;
  assert.deepEqual(mac.target, [{ target: "dmg", arch: ["arm64"] }]);
  assert.equal(mac.identity, "-");
  assert.ok(fs.existsSync(path.join(REPO, mac.icon)), "mac icon file exists");
  // Windows packaging is untouched.
  assert.deepEqual(pkg.build.win.target, ["portable"]);
});
