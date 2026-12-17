const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");
const test = require("node:test");
const { setTimeout: wait } = require("node:timers/promises");
const { downloadVerifiedFile } = require("../electron/resumable-download");

const root = fs.mkdtempSync(path.join(os.tmpdir(), "studio-download-"));
process.env.APP_DATA_DIR = root;
process.env.SUBTITLE_NO_LISTEN = "1";
const { handleCancelTask, handleTaskStatus, runDownloadTask, taskDownloader } = require("../server");
test.after(() => fs.rmSync(root, { recursive: true, force: true }));

function response() {
  return {
    writeHead(code) { this.status = code; },
    end(text) { this.payload = JSON.parse(text); }
  };
}
const hash = data => crypto.createHash("sha256").update(data).digest("hex");

async function serve(t, handler) {
  const server = http.createServer(handler);
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  return "http://127.0.0.1:" + server.address().port + "/model";
}

test("more than 40 TLS interruptions with progress stay on the same source and produce concise logs", async () => {
  const data = crypto.randomBytes(65);
  const logs = [];
  const destPath = path.join(root, "tls");
  let calls = 0;
  await downloadVerifiedFile({
    urls: ["https://first.invalid/a?secret=abc", "https://second.invalid/a"],
    destPath, bytes: data.length, sha256: hash(data), log: line => logs.push(line),
    async fetchPart(url, file, { onData }) {
      assert.equal(new URL(url).hostname, "first.invalid");
      fs.appendFileSync(file, data.subarray(calls, calls + 1));
      onData(1);
      if (++calls < data.length) throw new Error("OPENSSL_internal:BAD_DECRYPT:\nprivate diagnostic");
    }
  });
  assert.deepEqual(fs.readFileSync(destPath), data);
  assert.equal(calls, 65);
  assert.equal(logs.length, 2);
  assert.match(logs[0], /TLS 传输中断/);
  assert.match(logs[1], /64 次/);
  assert.doesNotMatch(logs.join(""), /OPENSSL|private|secret|\n/);
});

test("a broken connection resumes from disk, also for an archive without a preconfigured size", { timeout: 8000 }, async t => {
  const data = crypto.randomBytes(512 * 1024);
  const destPath = path.join(root, "archive");
  const offsets = [];
  const url = await serve(t, (req, res) => {
    const start = Number(req.headers.range?.match(/\d+/)?.[0] || 0);
    offsets.push(start);
    if (!start) {
      res.writeHead(200, { "Content-Length": data.length });
      res.write(data.subarray(0, 131072));
      setTimeout(() => res.destroy(), 60);
      return;
    }
    res.writeHead(206, { "Content-Range": "bytes " + start + "-" + (data.length - 1) + "/" + data.length });
    res.end(data.subarray(start));
  });
  await downloadVerifiedFile({ urls: [url], destPath, sha256: hash(data) });
  assert.deepEqual(offsets, [0, 131072]);
  assert.deepEqual(fs.readFileSync(destPath), data);
});

test("an invalid range cannot overwrite or extend an existing prefix and stalled requests are bounded", async t => {
  let calls = 0;
  const url = await serve(t, (_, res) => {
    calls++;
    res.writeHead(206, { "Content-Range": "bytes 0-2/6" });
    res.end("abc");
  });
  const destPath = path.join(root, "invalid");
  fs.writeFileSync(destPath + ".part", "abc");
  await assert.rejects(downloadVerifiedFile({
    urls: [url], destPath, bytes: 6, sha256: hash("abcdef")
  }), /断点位置不正确.*保留/);
  assert.equal(calls, 3);
  assert.equal(fs.readFileSync(destPath + ".part", "utf8"), "abc");
});

test("settings pause and dock stop abort an idle HTTP stream, release the file, then resume and verify", { timeout: 8000 }, async t => {
  const offsets = [];
  const data = crypto.randomBytes(512 * 1024);
  const destPath = path.join(root, "idle");
  const url = await serve(t, (req, res) => {
    const start = Number(req.headers.range?.match(/\d+/)?.[0] || 0);
    offsets.push(start);
    const headers = { "Content-Length": data.length - start };
    if (start) headers["Content-Range"] = "bytes " + start + "-" + (data.length - 1) + "/" + data.length;
    res.writeHead(start ? 206 : 200, headers);
    if (offsets.length < 3) res.write(data.subarray(start, start + 16384));
    else res.end(data.subarray(start));
  });
  async function handler(req, res) {
    await taskDownloader(req.headers["x-task-id"], "测试模型")({
      urls: [url], destPath, sha256: hash(data), bytes: data.length
    });
    res.end(JSON.stringify({ ok: true }));
  }
  for (const [index, action] of ["pause", "stop", "complete"].entries()) {
    const taskId = "transfer-" + index;
    const res = response();
    const job = runDownloadTask({ headers: { "x-task-id": taskId } }, res, handler);
    if (action !== "complete") {
      for (let tick = 0; tick < 150; tick++) {
        if (fs.statSync(destPath + ".part", { throwIfNoEntry: false })?.size === (index + 1) * 16384) break;
        await wait(10);
      }
      const cancelled = response();
      const cancel = () => handleCancelTask(Readable.from([Buffer.from(JSON.stringify({ taskId, downloadAction: action }))]), cancelled);
      await cancel();
      assert.equal(cancelled.status, 200);
      await job;
      assert.equal(res.payload.phase, action === "pause" ? "paused" : "stopped");
      assert.equal(res.payload.progress.bytes, (index + 1) * 16384);
      const status = response();
      handleTaskStatus(taskId, status);
      assert.doesNotMatch(status.payload.logs.join("\n"), /失败|Error/);
      assert.equal(fs.statSync(destPath + ".part").size, (index + 1) * 16384);
      await cancel();
      assert.equal(cancelled.status, 409);
    } else {
      await job;
      assert.equal(res.payload.ok, true);
    }
  }
  assert.deepEqual(offsets, [0, 16384, 32768]);
  assert.deepEqual(fs.readFileSync(destPath), data);
});
