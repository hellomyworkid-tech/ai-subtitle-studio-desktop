// Subtitle files the OS hands to the app: Finder "Open With" / double-click
// arrive as macOS open-file events; on Windows (and in dev) the path is a
// command-line argument, and a second launch forwards its argv to the
// running instance. Only existing .srt/.ass/.ssa files are accepted.
const fs = require("node:fs");
const path = require("node:path");

const OPENABLE_SUBTITLE_EXTENSIONS = new Set([".srt", ".ass", ".ssa"]);

function isOpenableSubtitlePath(filePath) {
  if (typeof filePath !== "string" || !OPENABLE_SUBTITLE_EXTENSIONS.has(path.extname(filePath).toLowerCase())) {
    return false;
  }
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

// argv[0] is the executable; Chromium switches start with "-"; in dev the
// app directory (".") comes first. Relative paths resolve against the
// launching process's working directory.
function subtitlePathsFromArgv(argv, cwd = process.cwd()) {
  return (Array.isArray(argv) ? argv.slice(1) : [])
    .filter((arg) => typeof arg === "string" && arg && !arg.startsWith("-"))
    .map((arg) => path.resolve(cwd || process.cwd(), arg))
    .filter(isOpenableSubtitlePath);
}

module.exports = {
  OPENABLE_SUBTITLE_EXTENSIONS,
  isOpenableSubtitlePath,
  subtitlePathsFromArgv
};
