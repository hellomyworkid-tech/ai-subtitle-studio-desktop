// Local LLM files are multi-GB downloads from sources that may be slow or
// blocked (huggingface.co from China, GitHub behind proxies). The downloader
// resumes from <file>.part, also across sources, and only keeps a file whose
// size and SHA-256 match the pinned values.
const test = require("node:test");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");

const localLlm = require("../local-llm.js");

const PAYLOAD = crypto.randomBytes(300 * 1024);
const SHA256 = crypto.createHash("sha256").update(PAYLOAD).digest("hex");

function startFileServer({ honorRange = true } = {}) {
  const ranges = [];
  const server = http.createServer((req, res) => {
    if (req.url === "/redirect") {
      res.writeHead(302, { Location: "/file" });
      res.end();
      return;
    }
    const match = /bytes=(\d+)-/.exec(req.headers.range || "");
    ranges.push(match ? Number(match[1]) : null);
    if (match && honorRange) {
      const start = Number(match[1]);
      res.writeHead(206, { "Content-Length": PAYLOAD.length - start, "Content-Range": `bytes ${start}-${PAYLOAD.length - 1}/${PAYLOAD.length}` });
      res.end(PAYLOAD.subarray(start));
      return;
    }
    res.writeHead(200, { "Content-Length": PAYLOAD.length });
    res.end(PAYLOAD);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve({ server, ranges, base: `http://127.0.0.1:${server.address().port}` })));
}

function tempDest() {
  return path.join(fs.mkdtempSync(path.join(os.tmpdir(), "local-llm-dl-")), "model.gguf");
}

test("a partial download resumes with a Range request and is verified before the rename", async () => {
  const { server, ranges, base } = await startFileServer();
  const destPath = tempDest();
  fs.writeFileSync(`${destPath}.part`, PAYLOAD.subarray(0, 100 * 1024));
  const progress = [];
  await localLlm.downloadVerifiedFile({
    urls: [`${base}/redirect`],
    destPath,
    bytes: PAYLOAD.length,
    sha256: SHA256,
    onProgress: (received) => progress.push(received)
  });
  server.close();
  assert.deepEqual(ranges, [100 * 1024]);
  assert.ok(fs.readFileSync(destPath).equals(PAYLOAD));
  assert.equal(fs.existsSync(`${destPath}.part`), false);
  assert.equal(progress.at(-1), PAYLOAD.length);
  assert.ok(progress[0] > 100 * 1024, "progress continues from the resumed offset");
});

test("a source that fails is skipped and the next source finishes the file", async () => {
  const { server, base } = await startFileServer();
  const closed = http.createServer();
  await new Promise((resolve) => closed.listen(0, "127.0.0.1", resolve));
  const deadUrl = `http://127.0.0.1:${closed.address().port}/file`;
  closed.close();
  const destPath = tempDest();
  const logs = [];
  await localLlm.downloadVerifiedFile({ urls: [deadUrl, `${base}/file`], destPath, bytes: PAYLOAD.length, sha256: SHA256, log: (line) => logs.push(line) });
  server.close();
  assert.ok(fs.readFileSync(destPath).equals(PAYLOAD));
  assert.match(logs.join("\n"), /换下一个源继续/);
});

test("a server that ignores Range restarts the file from zero instead of appending", async () => {
  const { server, base } = await startFileServer({ honorRange: false });
  const destPath = tempDest();
  fs.writeFileSync(`${destPath}.part`, PAYLOAD.subarray(0, 50 * 1024));
  await localLlm.downloadVerifiedFile({ urls: [`${base}/file`], destPath, bytes: PAYLOAD.length, sha256: SHA256 });
  server.close();
  assert.ok(fs.readFileSync(destPath).equals(PAYLOAD));
});

test("a wrong hash deletes the part file and fails", async () => {
  const { server, base } = await startFileServer();
  const destPath = tempDest();
  await assert.rejects(
    localLlm.downloadVerifiedFile({ urls: [`${base}/file`], destPath, bytes: PAYLOAD.length, sha256: "0".repeat(64) }),
    /SHA-256/
  );
  server.close();
  assert.equal(fs.existsSync(destPath), false);
  assert.equal(fs.existsSync(`${destPath}.part`), false);
});

test("model sources: HF_ENDPOINT first, then Hugging Face, its CN mirror and ModelScope", () => {
  const model = { repo: "org/Model-GGUF", file: "m.gguf", modelscopeRepo: "Org/Model-GGUF" };
  assert.deepEqual(localLlm.modelDownloadUrls(model, { HF_ENDPOINT: "https://example.org/" }), [
    "https://example.org/org/Model-GGUF/resolve/main/m.gguf",
    "https://huggingface.co/org/Model-GGUF/resolve/main/m.gguf",
    "https://hf-mirror.com/org/Model-GGUF/resolve/main/m.gguf",
    "https://modelscope.cn/models/Org/Model-GGUF/resolve/master/m.gguf"
  ]);
});

test("the llama.cpp build comes from GitHub, then the same proxies the XXL engine uses", () => {
  const urls = localLlm.runtimeDownloadUrls({ file: "llama-b1-bin-macos-arm64.tar.gz" });
  assert.match(urls[0], /^https:\/\/github\.com\/ggml-org\/llama\.cpp\/releases\/download\/b\d+\/llama-b1-bin-macos-arm64\.tar\.gz$/);
  assert.equal(urls[1], `https://ghproxy.net/${urls[0]}`);
});

test("every catalog model and runtime asset is pinned by size and SHA-256", () => {
  assert.ok(localLlm.LOCAL_LLM_MODELS.length > 0);
  for (const model of [...localLlm.LOCAL_LLM_MODELS, ...Object.values(localLlm.LLAMA_CPP_ASSETS)]) {
    assert.ok(Number.isInteger(model.bytes) && model.bytes > 1e6, `${model.id || model.file} size`);
    assert.match(model.sha256, /^[0-9a-f]{64}$/, `${model.id || model.file} sha256`);
  }
  assert.ok(localLlm.getLocalLlmModel(localLlm.defaultLocalLlmModelId()), "a recommended default exists");
});

test("renameWithRetry recovers from transient Windows Defender EPERM/EBUSY locks", async () => {
  assert.equal(typeof localLlm.renameWithRetry, "function");
  let attempts = 0;
  await localLlm.renameWithRetry("a.part", "a.gguf", {
    delayMs: 1,
    renameSync: () => {
      attempts += 1;
      if (attempts < 3) {
        const err = new Error("busy");
        err.code = attempts === 1 ? "EPERM" : "EBUSY";
        throw err;
      }
    }
  });
  assert.equal(attempts, 3);
});

test("the server log callback reports the model size before the first download", async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "local-llm-log-"));
  try {
    const logs = [];
    const result = await localLlm.downloadLocalLlmModel({
      dataDir, modelId: "hy-mt2-7b", log: line => logs.push(line),
      download: async ({ bytes }) => {
        assert.match(logs[0], /Hy-MT2 7B.*4\.62 GB/);
        return bytes;
      }
    });
    assert.equal(result, localLlm.getLocalLlmModel("hy-mt2-7b").bytes);
  } finally {
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test("installLlamaCppRuntime awaits an async Windows zip extractor", async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "local-llm-async-zip-"));
  const savedEnv = process.env.LLAMA_SERVER_PATH;
  delete process.env.LLAMA_SERVER_PATH;
  let asyncCompleted = false;
  try {
    const asset = localLlm.getLlamaCppAsset();
    if (!asset || !asset.file.endsWith(".zip")) {
      return;
    }
    const logs = [];
    const binary = await localLlm.installLlamaCppRuntime({
      dataDir,
      log: line => logs.push(line),
      download: async ({ destPath }) => {
        assert.match(logs[0], /llama\.cpp.*\d+ MB/);
        fs.mkdirSync(path.dirname(destPath), { recursive: true });
        fs.writeFileSync(destPath, "fake-zip");
        return destPath;
      },
      extractZip: async (_archive, destDir) => {
        await new Promise((resolve) => setTimeout(resolve, 25));
        fs.mkdirSync(destDir, { recursive: true });
        fs.writeFileSync(path.join(destDir, "llama-server.exe"), "MZ");
        asyncCompleted = true;
      }
    });
    assert.equal(asyncCompleted, true, "installLlamaCppRuntime must await async extractZip before renaming");
    assert.ok(fs.existsSync(binary));
  } finally {
    if (savedEnv !== undefined) process.env.LLAMA_SERVER_PATH = savedEnv;
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
