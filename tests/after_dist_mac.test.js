// npm run dist:mac delivers the DMG. electron-builder also leaves the
// unpacked app in release/mac-arm64, which macOS registers as a second
// AI字幕工坊 (two entries under Open With; launching it rebuilds the Python
// environments, whose interpreter lives inside the running app). The build
// now unregisters and removes it; Windows' win-unpacked (the portable app)
// is never touched.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const REPO = path.join(__dirname, "..");

function makeRelease() {
  const release = fs.mkdtempSync(path.join(os.tmpdir(), "after-dist-mac-"));
  fs.mkdirSync(path.join(release, "mac-arm64", "AI字幕工坊.app", "Contents"), { recursive: true });
  fs.writeFileSync(path.join(release, "AI字幕工坊-0.1.0-arm64.dmg"), "dmg");
  fs.mkdirSync(path.join(release, "win-unpacked", "data"), { recursive: true });
  return release;
}

test("the unpacked Mac app is unregistered and removed; the DMG and win-unpacked stay", () => {
  const { removeUnpackedMacApps } = require("../scripts/after-dist-mac.js");
  const release = makeRelease();
  const calls = [];
  const removed = removeUnpackedMacApps(release, { env: {}, spawnSync: (command, args) => calls.push([command, ...args]) });
  assert.deepEqual(removed, [path.join(release, "mac-arm64")]);
  assert.equal(fs.existsSync(path.join(release, "mac-arm64")), false);
  assert.equal(fs.existsSync(path.join(release, "AI字幕工坊-0.1.0-arm64.dmg")), true);
  assert.equal(fs.existsSync(path.join(release, "win-unpacked", "data")), true);
  assert.equal(calls.length, 1);
  assert.match(calls[0][0], /lsregister$/);
  assert.deepEqual(calls[0].slice(1), ["-u", path.join(release, "mac-arm64", "AI字幕工坊.app")]);
});

test("KEEP_MAC_UNPACKED=1 keeps it for packaged-app tests", () => {
  const { removeUnpackedMacApps } = require("../scripts/after-dist-mac.js");
  const release = makeRelease();
  const removed = removeUnpackedMacApps(release, { env: { KEEP_MAC_UNPACKED: "1" }, spawnSync: () => assert.fail("no lsregister") });
  assert.deepEqual(removed, []);
  assert.equal(fs.existsSync(path.join(release, "mac-arm64", "AI字幕工坊.app")), true);
});

test("dist:mac runs the cleanup after electron-builder; the Windows scripts do not", () => {
  const scripts = JSON.parse(fs.readFileSync(path.join(REPO, "package.json"), "utf8")).scripts;
  assert.match(scripts["dist:mac"], /electron-builder --mac dmg --arm64 --publish never && node scripts\/after-dist-mac\.js$/);
  for (const [name, command] of Object.entries(scripts)) {
    if (name.startsWith("dist:win")) {
      assert.doesNotMatch(command, /after-dist-mac/);
    }
  }
});
