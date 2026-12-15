// Runs after `npm run dist:mac`. The DMG is the deliverable; electron-builder
// also leaves the unpacked app in release/mac-arm64, which macOS registers as
// a second AI字幕工坊: two entries under Open With, and launching it rebuilds
// the Python environments (their interpreter lives inside the running app).
// Unregister and remove it. KEEP_MAC_UNPACKED=1 keeps it for packaged-app
// tests. Windows' win-unpacked (the portable app) is not touched.
const childProcess = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const LSREGISTER = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister";

function removeUnpackedMacApps(releaseDir, { env = process.env, spawnSync = childProcess.spawnSync } = {}) {
  if (env.KEEP_MAC_UNPACKED === "1") {
    return [];
  }
  const removed = [];
  for (const entry of fs.readdirSync(releaseDir, { withFileTypes: true })) {
    // electron-builder names them mac, mac-arm64, mac-universal.
    if (!entry.isDirectory() || !/^mac(-[a-z0-9]+)?$/.test(entry.name)) {
      continue;
    }
    const dir = path.join(releaseDir, entry.name);
    for (const app of fs.readdirSync(dir).filter((name) => name.endsWith(".app"))) {
      spawnSync(LSREGISTER, ["-u", path.join(dir, app)], { stdio: "ignore" });
    }
    fs.rmSync(dir, { recursive: true, force: true });
    removed.push(dir);
  }
  return removed;
}

module.exports = { removeUnpackedMacApps };

if (require.main === module) {
  for (const dir of removeUnpackedMacApps(path.join(__dirname, "..", "release"))) {
    console.log(`after-dist-mac: removed the unpacked app ${path.relative(path.join(__dirname, ".."), dir)} (the DMG is the deliverable; KEEP_MAC_UNPACKED=1 keeps it)`);
  }
}
