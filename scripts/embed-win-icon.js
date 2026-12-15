const { spawnSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
const productName = pkg.build && pkg.build.productName ? pkg.build.productName : "AI Subtitle Studio";
const iconPath = path.join(root, "assets", "app-icon.ico");

function walk(dir, predicate, results = []) {
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(fullPath, predicate, results);
    } else if (predicate(fullPath)) {
      results.push(fullPath);
    }
  }
  return results;
}

function findRcedits() {
  const cached = walk(
    path.join(root, ".electron-builder-cache", "winCodeSign"),
    (file) => path.basename(file).toLowerCase() === "rcedit-x64.exe"
  );

  const candidates = [
    process.env.RCEDIT_PATH,
    ...cached,
    path.join(root, "node_modules", "electron-winstaller", "vendor", "rcedit.exe"),
  ].filter(Boolean);

  return candidates.filter((candidate, index) => {
    return fs.existsSync(candidate) && candidates.indexOf(candidate) === index;
  });
}

// Patch a single exe's icon + version strings with rcedit. Returns true on
// success; tries every known rcedit copy before giving up.
function patchExecutable(rcedits, target, options = {}) {
  const name = options.productName || productName;
  const icon = options.iconPath || iconPath;
  // Older rcedit builds use ANSI file APIs. Keep the real name in the
  // version strings, but give the tool only ASCII relative paths. Work
  // on a copy so even a partially failed edit leaves the original intact.
  const staging = fs.mkdtempSync(path.join(path.dirname(target), ".icon-"));
  const staged = path.join(staging, "app.exe");
  try {
    fs.copyFileSync(icon, path.join(staging, "icon.ico"));
    for (const rcedit of rcedits) {
      fs.copyFileSync(target, staged);
      const result = spawnSync(path.resolve(rcedit), [
        "app.exe", "--set-icon", "icon.ico",
        "--set-version-string", "FileDescription", name,
        "--set-version-string", "ProductName", name,
        "--set-version-string", "InternalName", name,
        "--set-version-string", "OriginalFilename", `${name}.exe`
      ], { cwd: staging, stdio: "inherit" });
      if (result.status === 0) {
        fs.renameSync(staged, target);
        return true;
      }
    }
    return false;
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

// Match distributable exes that are safe to patch with rcedit.
// rcedit rewrites the PE headers and DROPS overlay/appended data. NSIS
// installers ("… Setup …") and electron-builder portable wrappers keep their
// entire payload in the overlay, so patching them truncates the package to a
// ~74KB stub (observed: "AI字幕工坊 Setup 0.1.0.exe" 5.3GB -> 74KB).
// Only plain Electron exes (the win-unpacked inner exe) are safe to patch.
function findTargets() {
  const releaseDir = path.join(root, "release");
  const prefix = productName.toLowerCase();
  return walk(releaseDir, (file) => {
    const base = path.basename(file).toLowerCase();
    if (!base.startsWith(prefix) || !base.endsWith(".exe")) {
      return false;
    }
    if (base.includes("setup") || base.includes("unins")) {
      return false;
    }
    return file.toLowerCase().includes("win-unpacked");
  });
}

function main() {
  const rcedits = findRcedits();
  const targets = findTargets();

  if (!fs.existsSync(iconPath)) {
    console.error(`Icon file not found: ${iconPath}`);
    return 1;
  }

  if (rcedits.length === 0) {
    console.warn("rcedit not found; skipped embedding Windows exe icon.");
    return 0;
  }

  if (targets.length === 0) {
    console.warn("No packaged Windows exe found; skipped embedding icon.");
    return 0;
  }

  for (const target of targets) {
    if (!patchExecutable(rcedits, target)) {
      return 1;
    }
    console.log(`Embedded Windows icon: ${path.relative(root, target)}`);
  }
  return 0;
}

// Runs after electron-builder in every dist:win* script: restore the data
// stash kept out of distributable packages (nsis/portable) by the afterPack
// hook, so the user's win-unpacked/data always comes back afterwards — also
// when main() stops early (no rcedit, no exe, missing icon).
function restoreUserdataStash() {
  try {
    const stash = path.join(root, "release", ".userdata-stash");
    const dataDir = path.join(root, "release", "win-unpacked", "data");
    if (fs.existsSync(stash) && !fs.existsSync(dataDir)) {
      fs.mkdirSync(path.dirname(dataDir), { recursive: true });
      fs.renameSync(stash, dataDir);
      console.log("preserve-userdata: restored release/win-unpacked/data after packaging");
    }
  } catch (error) {
    console.warn(`preserve-userdata: post-build restore failed: ${error.message}`);
  }
}

if (require.main === module) {
  let exitCode = 1;
  try {
    exitCode = main();
  } finally {
    restoreUserdataStash();
  }
  process.exitCode = exitCode;
}

module.exports = { findRcedits, patchExecutable, walk };
