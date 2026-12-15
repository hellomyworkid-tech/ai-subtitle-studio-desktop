// electron-builder afterPack hook: patch the freshly built win-unpacked exe
// with the app icon and version strings before electron-builder wraps it into
// the portable / NSIS targets (build.win.signAndEditExecutable is false, so
// electron-builder itself leaves the stock Electron icon in place).
const fs = require("fs");
const path = require("path");
const { findRcedits, patchExecutable } = require("./embed-win-icon");

// Restore the portable data dir stashed by scripts/before-pack.js (the build
// wipes appOutDir; user data must survive rebuilds). Idempotent: the rename
// only happens while a stash exists and no data dir is in the way.
// IMPORTANT: skipped for distributable targets (nsis/portable) — the user's
// own data (jobs, transcripts, API keys) must never ship inside an installer.
// In that case the stash is restored later by scripts/embed-win-icon.js,
// which runs after electron-builder has finished packaging.
function restoreUserData(context) {
  const stash = path.join(context.packager.projectDir, "release", ".userdata-stash");
  const dataDir = path.join(context.appOutDir, "data");
  try {
    if (fs.existsSync(stash) && !fs.existsSync(dataDir)) {
      fs.renameSync(stash, dataDir);
      console.log("preserve-userdata: restored release/win-unpacked/data");
    }
  } catch (error) {
    console.warn(`preserve-userdata: restore failed: ${error.message}`);
  }
}

function isDirOnlyBuild(context) {
  const names = (context.targets || []).map((target) => String(target && target.name));
  return names.length > 0 && names.every((name) => name === "dir");
}

module.exports = async function afterPack(context) {
  const platform = context.electronPlatformName;
  // Directory-only Windows builds deliberately restore existing portable
  // data. They are local workspaces, never installer inputs.
  if (platform === "darwin" || (platform === "win32" && !isDirOnlyBuild(context))) {
    const { auditBundle } = require("../tools/audit-bundle.cjs");
    const folder = platform === "darwin"
      ? path.join(context.appOutDir, context.packager.appInfo.productFilename + ".app")
      : context.appOutDir;
    console.log("Bundle audit passed:", auditBundle(folder, platform), "files");
  }
  if (platform !== "win32") {
    return;
  }

  try {
    // Data restore comes FIRST on dir builds: whatever happens to the icon
    // patching below, the user data is already back in place. Distributable
    // targets keep the data stashed OUT of the package (privacy).
    if (isDirOnlyBuild(context)) {
      restoreUserData(context);
    } else {
      console.log("preserve-userdata: distributable target, data kept out of the package");
    }

    const productName = context.packager.appInfo.productFilename;
    const target = path.join(context.appOutDir, `${productName}.exe`);
    if (!fs.existsSync(target)) {
      console.warn(`afterPack icon: exe not found, skipped: ${target}`);
      return;
    }

    const iconPath = path.join(context.packager.projectDir, "assets", "app-icon.ico");
    if (!fs.existsSync(iconPath)) {
      throw new Error(`afterPack icon: icon file not found: ${iconPath}`);
    }

    const rcedits = findRcedits();
    if (rcedits.length === 0) {
      console.warn("afterPack icon: rcedit not found; skipped embedding Windows exe icon.");
      return;
    }

    if (!patchExecutable(rcedits, target, { productName, iconPath })) {
      throw new Error(`afterPack icon: rcedit failed for ${target}`);
    }
    console.log(`afterPack icon: embedded icon into ${target}`);
  } finally {
    // Belt and braces: if anything above threw before the first restore ran,
    // try once more — losing user data is worse than a failed build. This is
    // a no-op when the restore already succeeded or was intentionally skipped.
    if (isDirOnlyBuild(context)) {
      restoreUserData(context);
    }
  }
};
