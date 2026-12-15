// electron-builder wipes the whole appOutDir at the start of every build.
// The app keeps user data (jobs/models/logs/settings) next to the exe in
// portable installs, i.e. release/win-unpacked/data — stash it before packing
// and let the afterPack hook (afterpack-icon.js) restore it afterwards, so
// rebuilding never destroys user data. Renames are same-volume metadata ops.
const fs = require("node:fs");
const path = require("node:path");

const STASH = path.join(__dirname, "..", "release", ".userdata-stash");
const DATA = path.join(__dirname, "..", "release", "win-unpacked", "data");

module.exports = async function beforePack() {
  try {
    if (!fs.existsSync(DATA) && fs.existsSync(STASH)) {
      // A previous build died after stashing — bring the data back first,
      // then FALL THROUGH to stash it again below. Returning here would let
      // electron-builder wipe the just-restored data with the appOutDir.
      fs.renameSync(STASH, DATA);
      console.log("preserve-userdata: restored leftover stash from a failed build");
    }
    if (fs.existsSync(DATA)) {
      // Clear any stale stash first so the rename cannot fail or mix contents.
      fs.rmSync(STASH, { recursive: true, force: true });
      fs.renameSync(DATA, STASH);
      console.log("preserve-userdata: stashed release/win-unpacked/data");
    }
  } catch (error) {
    // Abort the build: packing on after a failed stash would destroy the
    // user data along with the wiped appOutDir — worse than no build.
    throw new Error(`preserve-userdata: stash failed: ${error.message}`);
  }
};
