"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { createHash } = require("node:crypto");
const { wheelPlan, wheelStatus, fetchWheels, hasPinnedRuntime, funAsrPackagePlan } = require("../electron/speaker-runtime");

function temporary(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-pytorch-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test("Windows wheels are pinned to matching builds and include sizes above 2 GiB", t => {
  for (const [key, build] of [["cu121", "2.5.1+cu121"], ["cu128", "2.7.1+cu128"], ["cpu", "2.5.1+cpu"], ["funasr", "2.8.0+cpu"]]) {
    const plan = wheelPlan(key, temporary(t));
    for (const [index, file] of plan.entries()) {
      const expected = (index ? "torchaudio-" : "torch-") + build + "-cp312-cp312-win_amd64.whl";
      assert.equal(path.basename(file.destPath), expected);
      assert.ok(file.httpsOnly && file.urls.every(u => u.startsWith("https://") && decodeURIComponent(u).endsWith(expected)));
      assert.match(file.sha256, /^[a-f0-9]{64}$/);
    }
    if (key === "cu121") assert.equal(wheelStatus(plan).totalBytes, 2453463384);
    if (key.startsWith("cu")) assert.ok(wheelStatus(plan).totalBytes > 2 ** 31);
  }
});

test("a clean FunASR install can resume the large PyPI packages without replacing a working stack", t => {
  const dir = temporary(t);
  const python = path.join(dir, "Scripts", "python.exe");
  const site = path.join(dir, "Lib", "site-packages");
  fs.mkdirSync(site, { recursive: true });
  const plan = funAsrPackagePlan(python, dir);
  assert.equal(wheelStatus(plan).totalBytes, 132942853);
  for (const file of plan) {
    assert.equal(new URL(file.urls[0]).hostname, "files.pythonhosted.org");
    assert.ok(file.httpsOnly && file.urls[0].endsWith("/" + path.basename(file.destPath)));
    assert.match(file.sha256, /^[a-f0-9]{64}$/);
  }
  fs.mkdirSync(path.join(site, "numpy-2.2.0.dist-info"));
  assert.deepEqual(funAsrPackagePlan(python, dir), []);
});

test("the wheel path only applies to Win x64 Python 3.12 virtual environments", t => {
  const dir = temporary(t);
  const python = path.join(dir, "Scripts", "python.exe");
  const cfg = path.join(dir, "pyvenv.cfg");
  assert.equal(hasPinnedRuntime(python, "win32", "x64"), false);
  fs.writeFileSync(cfg, "version_info = 3.12.10\n");
  assert.equal(hasPinnedRuntime(python, "win32", "x64"), true);
  assert.equal(hasPinnedRuntime(python, "darwin", "x64"), false);
  assert.equal(hasPinnedRuntime(python, "win32", "arm64"), false);
  fs.writeFileSync(cfg, "version = 3.11.10\n");
  assert.equal(hasPinnedRuntime(python, "win32", "x64"), false);
});

test("resume skips verified wheels, counts saved bytes, and never trusts an equal-size corrupt archive", async t => {
  const dir = temporary(t);
  const plan = ["abc", "defg"].map((data, i) => ({
    destPath: path.join(dir, i + ".whl"), bytes: data.length, sha256: createHash("sha256").update(data).digest("hex")
  }));
  fs.writeFileSync(plan[0].destPath, "abc");
  fs.writeFileSync(plan[1].destPath + ".part", "de");
  assert.deepEqual(wheelStatus(plan), { partialBytes: 5, totalBytes: 7 });
  const calls = [];
  await fetchWheels(plan, (file, offset, total) => calls.push([offset, total]));
  assert.deepEqual(calls, [[3, 7]]);
  fs.writeFileSync(plan[0].destPath, "xxx");
  fs.writeFileSync(plan[1].destPath, "defg");
  await fetchWheels(plan, (file, offset, total) => calls.push([offset, total]));
  assert.deepEqual(calls, [[3, 7], [0, 7]]);
  await assert.rejects(fetchWheels(plan, () => assert.fail("aborted"), AbortSignal.abort()), /abort/i);
});
