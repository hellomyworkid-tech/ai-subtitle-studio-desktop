// macOS desktop fixes found by the 2026-10-14 audit: export result links for
// POSIX paths, Dock click restoring a hidden window, and the cache cleanup
// no longer overwriting the FFmpeg status badge.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const REPO = path.join(__dirname, "..");
const APP_SOURCE = fs.readFileSync(path.join(REPO, "app.js"), "utf8");
const MAIN_SOURCE = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");

function extractFunction(name) {
  const match = APP_SOURCE.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  assert.ok(match, `${name} not found in app.js`);
  return match[0];
}

test("an export in a custom folder is a local path on macOS too, never a served link", () => {
  const isAbsoluteLocalPath = new Function(`${extractFunction("isAbsoluteLocalPath")}; return isAbsoluteLocalPath;`)();
  // Served from the data dir: relative, becomes a token link.
  assert.equal(isAbsoluteLocalPath("data/exports/E01.hard-subtitle.mp4"), false);
  // A POSIX export must be displayed as text, never as a URL to a host.
  assert.equal(isAbsoluteLocalPath("/Users/example-user/Desktop/sample.hard-subtitle.mp4"), true);
  assert.equal(isAbsoluteLocalPath("C:\\Videos\\E01.hard-subtitle.mp4"), true);
  assert.equal(isAbsoluteLocalPath("\\\\nas\\share\\E01.mp4"), true);
});

test("macOS: clicking the Dock icon brings back a window hidden to the tray", () => {
  assert.match(MAIN_SOURCE, /app\.on\("activate", \(\) => \{\s*showMainWindow\(\);/);
});

test("cache cleanup never writes the cache size into the FFmpeg status badge", () => {
  assert.doesNotMatch(APP_SOURCE, /runtimeStatus\.textContent = result\.cache/);
  // Cleaning every temp file also drops the jobs: the open one goes with them.
  const cleanupHandler = APP_SOURCE.match(/body: JSON\.stringify\(\{ mode: "all-temp" \}\)[\s\S]*?renderRecentJobs\(\[\]\);/)[0];
  assert.match(cleanupHandler, /resetCurrentJobAfterDelete\(\)/);
});
