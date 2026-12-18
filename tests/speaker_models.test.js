"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const crypto = require("node:crypto");
const path = require("node:path");
const os = require("node:os");
const https = require("node:https");
const { EventEmitter } = require("node:events");
const { Readable } = require("node:stream");
const { createSpeakerModels, SPEAKER_CATALOG } = require("../electron/speaker-models");
const { downloadVerifiedFile } = require("../electron/resumable-download");

const hash = value => crypto.createHash("sha256").update(value).digest("hex");
const revision = "a".repeat(40);
const repo = "pyannote/demo";
const group = {
  repo, revision, label: "sample",
  files: [["config.yaml", 3, hash("abc")], ["model.bin", 8, hash("12345678")]]
};

function fixture(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "studio-speaker-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const paths = { modelDir: path.join(root, "models"), hfCache: path.join(root, "hf"), msCache: path.join(root, "ms") };
  const hf = path.join(paths.hfCache, "models--pyannote--demo");
  const options = { ...paths, writeAtomic: fs.writeFileSync,
    catalog: { pyannote: [group], funasr: [{ ...group, repo: "damo/cam" }] } };
  return { ...paths, hf, snapshot: path.join(hf, "snapshots", revision), ref: path.join(hf, "refs", "main"),
    options, models: createSpeakerModels(options) };
}

function save(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, value);
}

test("both catalogs pin complete audio components, including lazy CAM++ dependencies", () => {
  assert.deepEqual(SPEAKER_CATALOG.funasr.map(x => x.files.length), [2, 3, 3, 4]);
  assert.deepEqual(SPEAKER_CATALOG.pyannote.map(x => x.files.length), [1, 2, 2]);
  for (const groups of Object.values(SPEAKER_CATALOG)) {
    for (const { files } of groups) for (const [name, size, digest] of files) {
      assert.equal(name, path.basename(name));
      assert.ok(size > 0);
      assert.match(digest, /^[0-9a-f]{64}$/);
    }
  }
});

test("pyannote checks a single revision, repairs missing refs offline and detects damaged weights", async t => {
  const { models, snapshot, ref, hf } = fixture(t);
  save(path.join(snapshot, "config.yaml"), "abc");
  save(path.join(hf, "snapshots", "b".repeat(40), "model.bin"), "12345678");
  save(ref, "b".repeat(40));
  assert.equal((await models.inspect("pyannote")).status.ready, false);
  save(path.join(snapshot, "model.bin"), "12345678");
  const initial = (await models.inspect("pyannote")).status;
  assert.equal(initial.needsToken, false);
  assert.equal(initial.ready, false);
  const options = { getToken: () => assert.fail("unexpected token lookup"), transfer: () => assert.fail("unexpected download") };
  await models.prepare("pyannote", options);
  assert.equal(fs.readFileSync(ref,"utf8"), revision);
  assert.equal((await models.inspect("pyannote")).status.ready, true);
  await models.prepare("pyannote", options);
  save(path.join(snapshot, "model.bin"), "broken!!");
  assert.equal((await models.inspect("pyannote")).status.ready, false);
  await assert.rejects(models.prepare("pyannote", { getToken: async () => "" }), /HF Token/);
  await assert.rejects(models.inspect("../unexpected"), /引擎/);
});

test("a stopped model bundle resumes the missing bytes and commits refs only after verification", async t => {
  const { models, snapshot, ref } = fixture(t);
  let calls = 0;
  const getToken = async () => "temporary-fixture";
  await assert.rejects(models.prepare("pyannote", { getToken, transfer: async (label, offset, total, file) => {
    assert.equal(file.hfToken, "temporary-fixture");
    assert.equal(new URL(file.urls[0]).origin, "https://huggingface.co");
    assert.equal(total, 11);
    calls++;
    if (!offset) return save(file.destPath, "abc");
    save(file.destPath + ".part", "123");
    throw new Error("stopped");
  }}), /stopped/);
  assert.equal(fs.existsSync(ref), false);
  assert.equal(calls, 2);
  const { status } = await models.inspect("pyannote");
  assert.equal(status.partialBytes, 3);
  assert.equal(status.bytes, 3);
  assert.equal(status.ready, false);
  const { dirs } = await models.prepare("pyannote", { getToken, transfer: (label, offset, total, file) => {
    assert.equal(offset, 3);
    return downloadVerifiedFile({ ...file, fetchPart: async (_url, dest) => {
      assert.equal(fs.readFileSync(dest, "utf8"), "123");
      fs.appendFileSync(dest, "45678");
    }});
  }});
  assert.deepEqual(dirs, [snapshot]);
  assert.equal((await models.inspect("pyannote")).status.ready, true);
});

test("a desktop install reuses a complete legacy HF cache for inference without changing either cache", async t => {
  const { options, snapshot, ref, hfCache, modelDir } = fixture(t);
  save(path.join(snapshot, "config.yaml"), "abc");
  save(path.join(snapshot, "model.bin"), "12345678");
  save(ref, revision);
  const models = createSpeakerModels({ ...options, hfCache: modelDir, hfFallbacks: [hfCache] });
  assert.equal((await models.inspect("pyannote")).status.ready, true);
  const { hub } = await models.prepare("pyannote", { getToken: () => assert.fail("unexpected token lookup") });
  assert.equal(hub, hfCache);
  assert.equal(fs.existsSync(modelDir), false);
  fs.unlinkSync(ref);
  assert.equal((await models.inspect("pyannote")).status.ready, false);
});

test("CAM++ uses existing ModelScope files without credentials or a network request", async t => {
  const { models, msCache } = fixture(t);
  const existing = path.join(msCache, "models/damo/cam");
  save(path.join(existing, "model.bin"), "12345678");
  assert.equal((await models.inspect("funasr")).status.ready, false);
  save(path.join(existing, "config.yaml"), "abc");
  const { dirs } = await models.prepare("funasr", {
    getToken: () => assert.fail("CAM++ has no HF token"),
    transfer: () => assert.fail("unexpected download")
  });
  assert.deepEqual(dirs, [existing]);
});

test("HF redirects strip authorization, including any return trip from the CDN", async t => {
  const { modelDir } = fixture(t);
  const requests = [];
  t.mock.method(https, "get", (url, { headers }, callback) => {
    const request = new EventEmitter();
    requests.push([url.hostname, headers.Authorization]);
    const redirects = ["https://cdn.invalid/weights","https://huggingface.co/return"];
    const location = redirects[requests.length - 1];
    const response = Readable.from(location ? [] : [Buffer.from("abc")]);
    response.statusCode = location ? 302 : 200;
    response.headers = location ? { location } : { "content-length": "3" };
    response.setTimeout = () => {};
    queueMicrotask(() => callback(response));
    return request;
  });
  await downloadVerifiedFile({ urls: ["https://huggingface.co/demo"], destPath: path.join(modelDir, "model"),
    bytes: 3, sha256: hash("abc"), httpsOnly: true, hfToken: "fixture" });
  assert.deepEqual(requests, [["huggingface.co", "Bearer fixture"], ["cdn.invalid", undefined], ["huggingface.co", undefined]]);
});

test("denied HF access fails once without echoing the token", async t => {
  const { modelDir } = fixture(t);
  let attempts = 0;
  await assert.rejects(downloadVerifiedFile({
    urls: ["https://huggingface.co/demo"], destPath: path.join(modelDir, "model"),
    bytes: 3, sha256: hash("abc"), hfToken: "temporary-fixture",
    fetchPart: async () => { attempts++; throw new Error("HTTP 403"); }
  }), error => /拒绝访问/.test(error.message) && !error.message.includes("temporary-fixture"));
  assert.equal(attempts, 1);
});
