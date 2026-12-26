const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const resources = require("../electron/model-resources");
const GiB = 1024 ** 3;

test("macOS estimates reclaimable pages without counting overlapping categories twice", () => {
  const report = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" +
    "Pages free: 20.\nPages inactive: 30.\nPages speculative: 5.\nPages purgeable: 14.\nFile-backed pages: 29.";
  assert.equal(resources.macAvailable(report), 55 * 16384);
  assert.ok(Number.isNaN(resources.macAvailable("unavailable")));
});

test("cold start budgets for model weights and runtime pressure only limits new requests", () => {
  for (const [remaining, expected] of [[-1, 1], [3.99, 1], [4, 2], [7.99, 2], [8, 4], [32, 4]]) {
    assert.equal(resources.parallelLimit((remaining + 18) * GiB, 18 * GiB), expected);
    assert.equal(resources.parallelLimit(remaining * GiB), expected);
  }
});

test("llama reports offloaded layers and buffer sizes rather than installed accelerators", () => {
  const log = "Metal : device detected\nload_tensors: offloaded 29/33 layers to GPU\n" +
    "load_tensors: Metal_Mapped model buffer size = 128.50 MiB\nllama_context: CPU compute buffer size = 1.50 MiB\n";
  const data = resources.parseLlamaStartup(log);
  assert.equal(data.device, resources.metalName);
  assert.deepEqual(data.layers, { gpu: 29, total: 33 });
  assert.equal(data.bufferBytes, 130 * 1024 ** 2);
  assert.equal(resources.parseLlamaStartup(log.replace("29/33", "0/33")).device, "CPU");
  assert.equal(resources.parseLlamaStartup("Metal : device detected").device, "");
  assert.equal(resources.parseLlamaStartup("", true).device, "CPU");
  assert.equal(resources.parseLlamaStartup("CUDA0 KV buffer size = 640.00 MiB").device, "CUDA");
});

test("live ASR processes, including concurrent jobs, become history on exit; never return private fields", async () => {
  const a = new EventEmitter();
  const b = new EventEmitter();
  b.stderr = new EventEmitter();
  const info = resources.monitor(a, { name: "Cohere", apiKey: "private" });
  resources.readCohere(info, "cohere_v2: encoder backend: MTL0");
  resources.readCohere(info, "crispasr: transcribed 10s audio in 2s (5.0x realtime)");
  resources.monitorPython(b, { name: "Whisper" });
  b.stderr.emit("data", '{"event":"asr-progress","detail":"private device=');
  b.stderr.emit("data", 'cuda","duration":8}\n');
  const state = await resources.recognitionStatus();
  assert.equal(state.active.length, 2);
  assert.equal(state.active[0].device, resources.metalName);
  assert.equal(state.active[1].device, "CUDA");
  assert.doesNotMatch(JSON.stringify(state), /private|pid/);
  a.emit("close", 0);
  const remaining = await resources.recognitionStatus();
  assert.equal(remaining.active.length, 1);
  assert.equal(remaining.recent.speed, 5);
  assert.equal(remaining.recent.success, true);
  b.emit("error", Error("not launched"));
  b.emit("close", 0);
  const done = await resources.recognitionStatus();
  assert.equal(done.active.length, 0);
  assert.equal(done.recent.success, false);
});
test("speaker separation can overlap ASR without replacing its speed or fallback history", async () => {
  const speaker = new EventEmitter();
  speaker.stderr = new EventEmitter();
  resources.monitorPython(speaker, { name: "pyannote", speaker: true });
  speaker.stderr.emit("data", '{"event":"model-device","device":"mps"}\n');
  const child = new EventEmitter();
  const engine = resources.monitor(child, { name: "Cohere" });
  resources.readCohere(engine, "cohere: backend: CPU");
  assert.equal(engine.cpuFallback, false);
  resources.readCohere(engine, "cohere_v2: encoder backend CPU", true);
  resources.readCohere(engine, "crispasr: transcribed 12s audio in 6s (2.0x realtime)");
  const state = await resources.recognitionStatus();
  assert.equal(state.active[0].cpuFallback, true);
  assert.equal(state.active[1].device, "MPS");
  child.emit("close", 0);
  speaker.stderr.emit("data", '{"event":"model-device","device":"cpu","fallback":true}\n');
  assert.equal((await resources.recognitionStatus()).active[0].cpuFallback, true);
  speaker.emit("close", 0);
  const history = await resources.recognitionStatus();
  assert.equal(history.recent.name, "Cohere");
  assert.equal(history.recent.speed, 2);
  assert.equal(history.active.length, 0);
});
