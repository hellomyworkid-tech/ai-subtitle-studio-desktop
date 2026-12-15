// Inspect the unpacked distribution before making an installer. Never print
// matching data, local paths or the contents of a secret in the build log.
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");

function auditBundle(directory, platform, roots = [os.homedir(), os.tmpdir(), path.resolve(__dirname, "..")]) {
  const root = fs.realpathSync(directory);
  const mac = platform === "darwin";
  const resources = mac ? "Contents/Resources/" : "resources/";
  const markers = new Set(["/.local/share/uv/"]);
  for (const value of roots) {
    if (!value || value === path.parse(value).root) continue;
    const prefix = path.resolve(value) + path.sep;
    if (prefix === "/tmp/" || prefix === "/private/tmp/") continue;
    markers.add(prefix);
    markers.add(prefix.replaceAll("\\", "/"));
    markers.add(prefix.replaceAll("\\", "\\\\"));
  }
  const patterns = [...markers].flatMap(s => [Buffer.from(s), Buffer.from(s, "utf16le")]);
  const overlap = Math.max(...patterns.map(p => p.length)) - 1;
  const buffer = Buffer.allocUnsafe(512 * 1024 + overlap);
  let files = 0;
  function scan(file) {
    const fd = fs.openSync(file, "r");
    try {
      let carry = 0;
      for (;;) {
        const n = fs.readSync(fd, buffer, carry, buffer.length - carry, null);
        if (!n) break;
        const block = buffer.subarray(0, carry + n);
        if (patterns.some(p => block.includes(p))) throw new Error("Bundle contains a local build or user path");
        carry = Math.min(block.length, overlap);
        block.copy(buffer, 0, block.length - carry);
      }
    } finally {
      fs.closeSync(fd);
    }
  }
  function walk(dir) {
    for (const item of fs.readdirSync(dir, { withFileTypes: true })) {
      const file = path.join(dir, item.name);
      const name = path.relative(root, file).split(path.sep).join("/");
      if (/^(\.env(?:\..*)?|\.git|\.DS_Store|\.venv|\.hf-cache|__pycache__|cookies\.txt|(?:model-settings|app-settings|window-state)\.json|protected-terms\.(?:txt|json))$/i.test(item.name)
        || /\.(?:py[co]|log|p12|pfx|key|srt|ass|vtt|mkv|mp4|wmv|gguf)$/i.test(item.name)
        || (mac && /\.dll$/i.test(name))
        || /^data(?:\/|$)/i.test(name)
        || (name.startsWith(resources + "app/data/") && !item.isDirectory() && item.name !== ".keep")) {
        throw new Error("Unexpected user data, cache or platform file in bundle");
      }
      if (item.isSymbolicLink()) {
        if (path.isAbsolute(fs.readlinkSync(file)) || !fs.realpathSync(file).startsWith(root + path.sep)) {
          throw new Error("Bundle symlink escapes the application");
        }
      } else if (item.isDirectory()) {
        walk(file);
      } else if (item.isFile()) {
        if (item.name === ".keep" && (fs.statSync(file).size > 2 || fs.readFileSync(file, "utf8").trim())) throw new Error("Nonempty bundle placeholder");
        scan(file);
        files++;
      } else {
        throw new Error("Unsupported entry in bundle");
      }
    }
  }
  walk(root);
  for (const name of ["licenses/Electron.txt", "licenses/LICENSES.chromium.html", "licenses/npm-runtime.txt",
    "app/LICENSE", "app/NOTICE.md", "app/licenses/Feather-MIT.txt", "app/licenses/Python-runtime.txt", "app/licenses/VideoCaptioner-GPL-3.0.txt",
    "app/.uv-python/python/" + (mac ? "lib/python3.12/LICENSE.txt" : "LICENSE.txt")]) {
    const file = path.join(root, resources, name);
    if (!fs.existsSync(file) || !fs.statSync(file).isFile() || !fs.statSync(file).size) {
      throw new Error("Missing bundle notice: " + name);
    }
  }
  return files;
}

module.exports = { auditBundle };
if (require.main === module) {
  if (!process.argv[2]) throw new Error("Provide a .app or win-unpacked directory.");
  const dir = path.resolve(process.argv[2]);
  console.log("Bundle audit passed:", auditBundle(dir, dir.endsWith(".app") ? "darwin" : "win32"), "files");
}
