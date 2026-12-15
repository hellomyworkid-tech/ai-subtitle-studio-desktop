const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const crypto = require("node:crypto");
const { cleanRuntime, verifyArchive } = require("../scripts/prepare-runtime");
const { auditBundle } = require("../tools/audit-bundle.cjs");

function fixture(t, mac = true) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bundle-check-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const resources = mac ? "Contents/Resources/" : "resources/";
  function add(name, data = "notice") {
    const file = path.join(dir, resources, name);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, data);
    return file;
  }
  for (const file of ["licenses/Electron.txt", "licenses/LICENSES.chromium.html", "licenses/npm-runtime.txt",
    "app/LICENSE", "app/NOTICE.md", "app/licenses/Feather-MIT.txt", "app/licenses/Python-runtime.txt", "app/licenses/VideoCaptioner-GPL-3.0.txt",
    "app/.uv-python/python/" + (mac ? "lib/python3.12/LICENSE.txt" : "LICENSE.txt")]) add(file);
  return { dir, add };
}

test("a corrupted runtime cannot pass the pinned SHA-256 check", t => {
  const archive = fixture(t).add("archive", "original");
  const hash = crypto.createHash("sha256").update("original").digest("hex");
  verifyArchive(archive, hash);
  fs.appendFileSync(archive, "!");
  assert.throws(() => verifyArchive(archive, hash), /checksum/);
});

test("runtime cleanup removes bytecode and rejects an external link without following it",
  { skip: process.platform === "win32" }, t => {
    const { dir, add } = fixture(t);
    const outside = add("secret");
    const file = add("stage/__pycache__/test.pyc");
    const stage = path.join(dir, "Contents/Resources/stage");
    fs.symlinkSync("../secret", path.join(stage, "link"));
    assert.throws(() => cleanRuntime(stage), /outside/);
    assert.throws(() => auditBundle(stage, "darwin"), /escapes/);
    assert.equal(fs.readFileSync(outside, "utf8"), "notice");
    fs.unlinkSync(path.join(stage, "link"));
    cleanRuntime(stage);
    assert.equal(fs.existsSync(file), false);
  });

test("bundle scanner detects local paths across chunk boundaries, including UTF-16", t => {
  const { dir, add } = fixture(t);
  const home = path.join(dir, "fictional");
  for (const encoding of ["utf8", "utf16le"]) {
    add("app/blob", Buffer.concat([Buffer.alloc(512 * 1024 - 3), Buffer.from(home + path.sep, encoding)]));
    assert.throws(() => auditBundle(dir, "darwin", [home]), /local build or user path/);
  }
});

test("Mac distribution accepts blank placeholders and blocks data, secrets, DLLs and missing notices", t => {
  const { dir, add } = fixture(t);
  add("app/data/jobs/.keep", "\n");
  assert.equal(auditBundle(dir, "darwin"), 10);
  for (const name of ["app/data/jobs/saved.json", "app/assets/tool.dll", "app/.env.local", "app/settings/model-settings.json"]) {
    const file = add(name);
    assert.throws(() => auditBundle(dir, "darwin"), /Unexpected/);
    fs.unlinkSync(file);
  }
  for (const name of ["app/LICENSE", "app/NOTICE.md", "app/licenses/Feather-MIT.txt", "app/licenses/Python-runtime.txt", "app/licenses/VideoCaptioner-GPL-3.0.txt"]) {
    add(name, "");
    assert.throws(() => auditBundle(dir, "darwin"), /Missing bundle notice/);
    add(name);
  }
});

test("Windows permits a runtime DLL but rejects portable user data in installers", t => {
  const { dir, add } = fixture(t, false);
  add("app/.uv-python/python/python312.dll");
  assert.equal(auditBundle(dir, "win32"), 10);
  fs.mkdirSync(path.join(dir, "data"));
  assert.throws(() => auditBundle(dir, "win32"), /Unexpected/);
});
