// Obtain a byte-for-byte pinned Python distribution instead of packaging
// an interpreter modified by uv on the developer's machine.
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const root = path.join(__dirname, "..");
const version = "3.12.16";
const build = "20261211";
const runtimes = {
  "darwin-arm64": ["aarch64-apple-darwin", "3bd0bed8be496ce15ab7cd4e6d0426a43d72c238c3e101a618f078b8204ce937"],
  "darwin-x64": ["x86_64-apple-darwin", "d09ad35535460dab4e0138ff7773c6d28694efa012898b5ae82d278e9d6f157d"],
  "win32-x64": ["x86_64-pc-windows-msvc", "7e10570ab4d0c7b21560f86ddf8b2214f4192a9ec4428c57b8250adab68755cd"]
};

function verifyArchive(archive, expected) {
  if (crypto.createHash("sha256").update(fs.readFileSync(archive)).digest("hex") !== expected) {
    throw new Error("Unexpected Python runtime checksum. The existing installation was not changed.");
  }
}

function cleanRuntime(dir, base = dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const file = path.join(dir, entry.name);
    if (entry.isSymbolicLink()) {
      const link = fs.readlinkSync(file);
      if (path.isAbsolute(link) || !fs.realpathSync(file).startsWith(fs.realpathSync(base) + path.sep)) {
        throw new Error("Python runtime contains a link outside its directory.");
      }
    } else if (entry.name === "__pycache__" || /\.py[co]$/i.test(entry.name)) {
      fs.rmSync(file, { recursive: true, force: true });
    } else if (entry.isDirectory()) {
      cleanRuntime(file, base);
    }
  }
}

function prepareRuntime() {
  const platform = process.platform + "-" + (process.argv.includes("--arm64") ? "arm64" : process.arch);
  if (platform !== process.platform + "-" + process.arch) throw new Error("Use a native " + platform + " build host to validate Python.");
  const entry = runtimes[platform];
  if (!entry) throw new Error("No verified Python build for " + platform);
  const [target, digest] = entry;
  const notices = fs.readFileSync(path.join(root, "licenses/Python-runtime.txt"), "utf8");
  if (!notices.includes("cpython-" + version + "+" + build + "-" + target + "-")) {
    throw new Error("Refresh the Python dependency notices for the selected build.");
  }
  const filename = "cpython-" + version + "%2B" + build + "-" + target + "-install_only_stripped.tar.gz";
  const url = "https://github.com/astral-sh/python-build-standalone/releases/download/" + build + "/" + filename;
  const dist = path.join(root, "dist", require("../package.json").build.productName);
  fs.mkdirSync(dist, { recursive: true });
  const temp = fs.mkdtempSync(path.join(dist, ".prepare-"));
  const archive = path.join(temp, "python.tar.gz");
  const output = path.join(dist, ".uv-python");
  const previous = path.join(temp, "previous");
  const staging = path.join(temp, "runtime");
  const win = process.platform === "win32";
  const command = name => win ? path.join(process.env.SystemRoot, "System32", name + ".exe") : "/usr/bin/" + name;
  let installed = false;
  try {
    if (process.env.SUBTITLE_PYTHON_ARCHIVE) {
      fs.copyFileSync(path.resolve(process.env.SUBTITLE_PYTHON_ARCHIVE), archive);
    } else {
      execFileSync(command("curl"), ["-q", "--proto", "=https", "--proto-redir", "=https", "-fsSL", "--retry", "2", "--max-time", "600", "-o", path.basename(archive), url], { cwd: temp, stdio: "inherit" });
    }
    verifyArchive(archive, digest);
    fs.mkdirSync(staging);
    // Windows tar can replace non-ASCII arguments with question marks.
    // Let the OS set the Unicode working directory and pass only basenames.
    execFileSync(command("tar"), ["-xzf", path.basename(archive), "-C", path.basename(staging)], { cwd: temp, stdio: "inherit" });
    const distPython = path.join(staging, "python");
    cleanRuntime(distPython);
    const executable = path.join(distPython, win ? "python.exe" : "bin/python3");
    execFileSync(executable, ["-I", "-B", "-c", "import ssl,sys,venv; assert sys.version.split()[0] == '" + version + "'"], { stdio: "inherit" });
    if (fs.existsSync(output)) fs.renameSync(output, previous);
    try {
      fs.renameSync(staging, output);
      installed = true;
    } catch (error) {
      if (fs.existsSync(previous)) fs.renameSync(previous, output);
      throw error;
    }
    console.log("Verified portable Python " + version + " for " + platform);
  } finally {
    // If the OS blocked a rollback, preserve the old tree for recovery.
    if (!fs.existsSync(previous) || installed) fs.rmSync(temp, { recursive: true, force: true });
  }
}

if (require.main === module) {
  require("electron"); // Electron 45 installs its verified binary on first use.
  require("../tools/prepare-licenses.cjs").prepareLicenses();
  prepareRuntime();
}
module.exports = { verifyArchive, cleanRuntime, prepareRuntime };
