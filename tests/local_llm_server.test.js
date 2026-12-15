// The local provider runs llama-server for the chosen model: started on
// demand on a loopback port with a random API key (passed by environment,
// not on the command line), reused while the model stays the same, replaced
// when the model changes, stopped when idle and killed outright when the
// app exits (it would otherwise keep gigabytes of memory).
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const MODEL_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "local-llm-models-"));
const LOG_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "local-llm-logs-"));
const FAKE = path.join(__dirname, "fixtures", "fake-llama-server.js");
process.env.LOCAL_LLM_MODEL_DIR = MODEL_DIR;
process.env.LLAMA_SERVER_PATH = FAKE;

const localLlm = require("../local-llm.js");

// A sparse file of the pinned size counts as downloaded.
function placeModel(modelId) {
  const model = localLlm.getLocalLlmModel(modelId);
  const file = path.join(MODEL_DIR, model.file);
  fs.closeSync(fs.openSync(file, "w"));
  fs.truncateSync(file, model.bytes);
  return model;
}

function fakeSpawn(record, env = {}) {
  return (binary, args, options) => {
    record.push({ binary, args, env: options.env });
    return childProcess.spawn(process.execPath, [FAKE, ...args], { ...options, env: { ...options.env, ...env } });
  };
}

async function health(baseUrl) {
  const response = await fetch(baseUrl.replace(/\/v1$/, "/health"));
  return response.json();
}

test.after(() => localLlm.stopLocalLlmServer({ force: true }));

test("starts llama-server once per model; the API key travels by environment", async () => {
  placeModel("hy-mt2-1.8b");
  const spawned = [];
  const options = { dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-1.8b", spawn: fakeSpawn(spawned) };
  const first = await localLlm.ensureLocalLlmServer(options);
  const second = await localLlm.ensureLocalLlmServer(options);
  assert.equal(spawned.length, 1);
  assert.deepEqual(second, first);
  assert.match(first.baseUrl, /^http:\/\/127\.0\.0\.1:\d+\/v1$/);
  assert.match(first.apiKey, /^[0-9a-f]{32}$/);
  const args = spawned[0].args;
  assert.equal(args[args.indexOf("--host") + 1], "127.0.0.1");
  assert.ok(args.includes("--no-webui"));
  assert.ok(!args.join(" ").includes(first.apiKey), "the key is not visible in the process list");
  assert.equal(spawned[0].env.LLAMA_API_KEY, first.apiKey);
  assert.equal((await health(first.baseUrl)).apiKey, first.apiKey);
  assert.deepEqual(localLlm.localLlmServerStatus(), { running: true, modelId: "hy-mt2-1.8b" });
});

test("switching models stops the running server and starts the new model", async () => {
  placeModel("hy-mt2-7b");
  const spawned = [];
  const killed = [];
  const info = await localLlm.ensureLocalLlmServer({
    dataDir: os.tmpdir(),
    logDir: LOG_DIR,
    modelId: "hy-mt2-7b",
    spawn: fakeSpawn(spawned),
    killTree: (child) => {
      killed.push(child.pid);
      child.kill("SIGTERM");
    }
  });
  assert.equal(spawned.length, 1);
  assert.equal(killed.length, 1, "the 1.8B server was stopped first");
  assert.ok(spawned[0].args.includes(path.join(MODEL_DIR, localLlm.getLocalLlmModel("hy-mt2-7b").file)));
  assert.deepEqual(localLlm.localLlmServerStatus(), { running: true, modelId: "hy-mt2-7b" });
  assert.equal((await health(info.baseUrl)).status, "ok");
});

test("waits while the model loads (503) and reports a server that exits before it is ready", async () => {
  placeModel("hy-mt2-1.8b");
  const slow = await localLlm.ensureLocalLlmServer({
    dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-1.8b", spawn: fakeSpawn([], { FAKE_LLAMA_DELAY_MS: "600" })
  });
  assert.equal((await health(slow.baseUrl)).status, "ok");
  localLlm.stopLocalLlmServer({ force: true });
  await assert.rejects(
    localLlm.ensureLocalLlmServer({ dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-1.8b", spawn: fakeSpawn([], { FAKE_LLAMA_EXIT: "1" }) }),
    (error) => /本地模型启动失败/.test(error.message) && /failed to load model/.test(error.message)
  );
  assert.equal(localLlm.localLlmServerStatus().running, false);
});

test("a model that is not downloaded is reported with where to download it", async () => {
  fs.rmSync(path.join(MODEL_DIR, localLlm.getLocalLlmModel("hy-mt2-30b-a3b").file), { force: true });
  await assert.rejects(
    localLlm.ensureLocalLlmServer({ dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-30b-a3b", spawn: fakeSpawn([]) }),
    /还没有下载，请在大模型设置里点「下载模型」/
  );
});

test("an idle server stops by itself; app exit kills it outright", async () => {
  placeModel("hy-mt2-1.8b");
  const spawned = [];
  await localLlm.ensureLocalLlmServer({ dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-1.8b", spawn: fakeSpawn(spawned), idleMs: 200 });
  await new Promise((resolve) => setTimeout(resolve, 700));
  assert.equal(localLlm.localLlmServerStatus().running, false, "stopped after the idle period");

  const exitSpawned = [];
  const info = await localLlm.ensureLocalLlmServer({ dataDir: os.tmpdir(), logDir: LOG_DIR, modelId: "hy-mt2-1.8b", spawn: fakeSpawn(exitSpawned) });
  assert.equal(localLlm.stopLocalLlmServer({ force: true }), true);
  await new Promise((resolve) => setTimeout(resolve, 200));
  await assert.rejects(fetch(info.baseUrl.replace(/\/v1$/, "/health")), "the process is gone");
});

test("server.js stops the local model with the tracked processes (app exit, signals)", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const body = source.slice(source.indexOf("function killAllTrackedProcesses("), source.indexOf("function countActiveTaskProcesses("));
  assert.match(body, /localLlm\.stopLocalLlmServer\(\{ force: true \}\)/);
});

test("force stop terminates llama-server synchronously on Windows without relying on an async killTree", { skip: process.platform !== "win32" && "Windows only" }, async (t) => {
  placeModel("hy-mt2-1.8b");
  const spawnedChildren = [];
  let killTreeCalls = 0;
  const trackingSpawn = (binary, args, options) => {
    const child = childProcess.spawn(process.execPath, [FAKE, ...args], options);
    spawnedChildren.push(child);
    return child;
  };
  t.after(() => {
    for (const child of spawnedChildren) {
      try {
        child.kill();
      } catch {}
    }
  });
  const info = await localLlm.ensureLocalLlmServer({
    dataDir: os.tmpdir(),
    logDir: LOG_DIR,
    modelId: "hy-mt2-1.8b",
    spawn: trackingSpawn,
    // Simulate an async killTree that has not finished yet when Electron exits.
    killTree: () => {
      killTreeCalls += 1;
    }
  });
  assert.equal(localLlm.stopLocalLlmServer({ force: true }), true);
  assert.equal(killTreeCalls, 0, "Windows force-exit should synchronously taskkill instead of delegating to async killTree");
  await assert.rejects(fetch(info.baseUrl.replace(/\/v1$/, "/health")), "the server must already be dead on return");
});
