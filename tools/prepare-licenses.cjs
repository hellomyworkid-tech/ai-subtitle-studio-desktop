// Materialize the notices from the exact runtime versions being packaged.
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname, "..");
const pkg = require("../package.json");
const lock = require("../package-lock.json");
const output = path.join(root, "dist", pkg.build.productName, "licenses");

function runtimeNotices() {
  const sections = [];
  for (const [dir, entry] of Object.entries(lock.packages)) {
    if (!dir || entry.dev) continue;
    const installed = path.join(root, dir);
    if (entry.optional && !fs.existsSync(installed)) continue;
    const actual = JSON.parse(fs.readFileSync(path.join(installed, "package.json"), "utf8"));
    if (actual.version !== entry.version) throw new Error("Version mismatch for " + dir);
    const names = fs.readdirSync(installed).filter(name => /^(?:licen[cs]e|copying|notice|copyright)(?:\..*)?$/i.test(name));
    const texts = names.sort().map(name => fs.readFileSync(path.join(installed, name), "utf8").trim());
    if (!texts.length) throw new Error("Missing notice for " + dir);
    sections.push(actual.name + " " + actual.version + " (" + entry.license + ")\n\n" + texts.join("\n\n"));
  }
  if (!sections.length) return "No separate production npm packages are bundled. See the Electron and Chromium notices.\n";
  return sections.join("\n\n" + "-".repeat(64) + "\n\n") + "\n";
}

function prepareLicenses() {
  const dist = path.join(root, "node_modules", "electron", "dist");
  const version = fs.readFileSync(path.join(dist, "version"), "utf8").trim().replace(/^v/, "");
  if (version !== lock.packages["node_modules/electron"].version) throw new Error("Electron binary version mismatch");
  fs.mkdirSync(output, { recursive: true });
  fs.writeFileSync(path.join(output, "npm-runtime.txt"), runtimeNotices());
  fs.copyFileSync(path.join(dist, "LICENSE"), path.join(output, "Electron.txt"));
  fs.copyFileSync(path.join(dist, "LICENSES.chromium.html"), path.join(output, "LICENSES.chromium.html"));
  console.log("Prepared Electron, Chromium and npm runtime notices.");
}

if (require.main === module) prepareLicenses();
module.exports = { runtimeNotices, prepareLicenses };
