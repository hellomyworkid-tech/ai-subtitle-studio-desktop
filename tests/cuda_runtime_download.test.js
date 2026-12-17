const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const { Readable } = require("node:stream");
const path = require("node:path");
const os = require("node:os");
const fs = require("node:fs");
const crypto = require("node:crypto");
const cuda = require("../electron/cuda-runtime");

const root = fs.mkdtempSync(path.join(os.tmpdir(), "studio-cuda-"));
process.env.APP_DATA_DIR = root;
process.env.SUBTITLE_NO_LISTEN = "1";
const { handleInstallCuda, handleCancelTask, handleTaskStatus } = require("../server");
test.after(() => fs.rmSync(root, { recursive: true, force: true }));

const makeDir = () => fs.mkdtempSync(path.join(root, "transfer-"));
const packages = ["first", "second"].map(label => ({
  url: `https://fixture.invalid/${label}.whl`, label, size: 6,
  sha256: crypto.createHash("sha256").update("abcdef").digest("hex")
}));
function stream(text, offset = 0) {
  const headers = offset ? { "content-range": `bytes ${offset}-5/6` } : {};
  return Object.assign(Readable.from([Buffer.from(text)]), { statusCode: offset ? 206 : 200, headers });
}
const sleep = async () => {};

test("each wheel resumes from disk, progress counts committed bytes and verified wheels are reused", async () => {
  const dir = makeDir();
  const calls = [], updates = [];
  const options = { packages, sleep, onProgress: p => updates.push(p), request(url, offset) {
    calls.push([path.basename(url), offset]);
    return stream(offset ? "def" : "abc", offset);
  }};
  const files = await cuda.downloadWheels(dir, options);
  assert.deepEqual(calls, [["first.whl", 0], ["first.whl", 3], ["second.whl", 0], ["second.whl", 3]]);
  assert.deepEqual(updates.filter(p => p.phase === "retry").map(p => p.bytes), [3, 9]);
  assert.equal(updates.at(-1).percent, 100);
  assert.equal(updates.at(-1).retries, 2);
  await cuda.downloadWheels(dir, options);
  assert.equal(calls.length, 4);
  fs.writeFileSync(files[1], "xxxxxx"); // same size, wrong digest
  await cuda.downloadWheels(dir, options);
  assert.deepEqual(calls.slice(4), [["second.whl", 0], ["second.whl", 3]]);
  assert.equal(fs.readFileSync(files[1], "utf8"), "abcdef");
});

test("an interrupted retry preserves the partial file and a fresh invocation continues", async () => {
  const dir = makeDir();
  const controller = new AbortController();
  const options = { packages: packages.slice(0, 1), request: () => stream("abc"), signal: controller.signal,
    onProgress(p) { if (p.phase === "retry") controller.abort(); } };
  await assert.rejects(cuda.downloadWheels(dir, options), { name: "AbortError" });
  assert.equal(cuda.cachedProgress(dir, packages).bytes, 3);
  const files = await cuda.downloadWheels(dir, { packages: options.packages, request(url, offset) {
    assert.equal(offset, 3);
    return stream("def", offset);
  } });
  assert.equal(fs.readFileSync(files[0], "utf8"), "abcdef");
});

test("a server ignoring Range or returning the wrong slice cannot overwrite a saved prefix", async () => {
  const dir = makeDir();
  const file = path.join(dir, "first.whl.part");
  fs.writeFileSync(file, "abc");
  for (const reply of [stream("abcdef"), stream("ef", 4)]) {
    await assert.rejects(cuda.downloadWheels(dir, { packages, request: () => reply }), /范围不符/);
    assert.equal(fs.readFileSync(file, "utf8"), "abc");
  }
});

test("retries are bounded with no progress and a bad checksum never reaches installation", async () => {
  const dir = makeDir();
  let requests = 0;
  await assert.rejects(cuda.downloadWheels(dir, { packages, sleep, request() {
    requests++;
    throw Object.assign(new Error("secret"), { code: "ECONNRESET" });
  } }), /连续 5 次/);
  assert.equal(requests, 5);
  await assert.rejects(cuda.downloadWheels(dir, { packages, request: () => stream("ghijkl") }), /校验失败/);
  assert.deepEqual(fs.readdirSync(dir), []);
});

function response() {
  return Object.assign(new EventEmitter(), {
    writeHead(code) { this.status = code; },
    end(text) { this.payload = JSON.parse(text); this.writableEnded = true; }
  });
}
function status(id) {
  const res = response();
  handleTaskStatus(id, res);
  return res.payload;
}
function services(dir) {
  return { useWheels: true, dir, python: () => "env/python", probe: () => ({ hasNvidiaGpu: true }),
    install: () => assert.fail("cannot install an incomplete download") };
}

test("CUDA pause and stop address only this task and wait for transfer shutdown", async t => {
  t.mock.method(cuda, "downloadWheels", async (_, { signal, onProgress }) => {
    onProgress({ phase: "download", bytes: 3, totalBytes: 12, label: "1/2 first", percent: 25 });
    await new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
  });
  for (const action of ["pause", "stop"]) {
    const taskId = "cuda-" + action;
    const res = response();
    const req = { headers: { "x-task-id": taskId } };
    const opts = services(makeDir());
    const job = handleInstallCuda(req, res, opts);
    assert.equal(status(taskId).progress.percent, 25);
    const second = response();
    await handleInstallCuda(req, second, opts);
    assert.equal(second.status, 409);
    const stopped = response();
    await handleCancelTask(Readable.from([Buffer.from(JSON.stringify({ taskId, cudaAction: action }))]), stopped);
    assert.equal(stopped.status, 200);
    await job;
    const expected = action === "stop" ? "stopped" : "paused";
    assert.equal(res.payload.phase, expected);
    assert.equal(status(taskId).progress.terminal, expected);
  }
});

test("offline installation is locked against interruptions and failed installs preserve verified wheels", async t => {
  const dir = makeDir();
  const file = path.join(dir, "first.whl");
  fs.writeFileSync(file, "abc");
  t.mock.method(cuda, "downloadWheels", async () => [file]);
  const taskId = "cuda-offline";
  const req = { headers: { "x-task-id": taskId } };
  let installed = false;
  let fail = true;
  const opts = { ...services(dir), probe: () => ({ hasNvidiaGpu: true, cudaRuntimeReady: installed }),
    async install(py, files, options) {
      assert.equal(options.localOnly, true);
      assert.deepEqual(files, [file]);
      assert.equal(status(taskId).progress.phase, "install");
      const stop = response();
      await handleCancelTask(Readable.from([Buffer.from(JSON.stringify({ taskId, cudaAction: "pause" }))]), stop);
      assert.equal(stop.status, 409);
      if (fail) throw new Error("uv repeated log\nDownloading repeated log");
      installed = true;
    }
  };
  const first = response();
  await handleInstallCuda(req, first, opts);
  assert.equal(first.status, 500);
  assert.doesNotMatch(first.payload.error, /repeated log/);
  assert.equal(fs.existsSync(file), true);
  fail = false;
  const second = response();
  await handleInstallCuda(req, second, opts);
  assert.equal(second.status, 200);
  assert.equal(status(taskId).progress.phase, "done");
  assert.equal(fs.existsSync(file), false);
});
