// faster-whisper-XXL bundles its own CUDA runtime, so it runs on the GPU
// whenever an NVIDIA GPU is present — independent of the app-level CUDA
// runtime the built-in engine needs.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-xxl-device-test-"));

const { resolveXxlDevice, getXxlRuntimeError, normalizeAsrConfig } = require("../server.js");

const GPU_WITHOUT_APP_CUDA = { hasNvidiaGpu: true, cudaInstalled: false, cudaRuntimeReady: false };
const NO_GPU = { hasNvidiaGpu: false, cudaInstalled: false, cudaRuntimeReady: false };

test("resolveXxlDevice: auto uses CUDA on any NVIDIA GPU, even without the app-level CUDA runtime", () => {
  assert.equal(resolveXxlDevice({ requestedDevice: "auto", device: "cpu" }, GPU_WITHOUT_APP_CUDA), "cuda");
  assert.equal(resolveXxlDevice({ requestedDevice: "auto", device: "cpu" }, NO_GPU), "cpu");
  assert.equal(resolveXxlDevice({ requestedDevice: "cpu", device: "cpu" }, GPU_WITHOUT_APP_CUDA), "cpu", "an explicit CPU choice wins");
  assert.equal(resolveXxlDevice({ requestedDevice: "cuda", device: "cuda" }, GPU_WITHOUT_APP_CUDA), "cuda");
});

test("getXxlRuntimeError: an explicit CUDA request only needs a GPU", () => {
  assert.equal(getXxlRuntimeError({ requestedDevice: "cuda" }, GPU_WITHOUT_APP_CUDA), "");
  assert.match(getXxlRuntimeError({ requestedDevice: "cuda" }, NO_GPU), /no NVIDIA GPU/);
  assert.equal(getXxlRuntimeError({ requestedDevice: "auto" }, NO_GPU), "");
});

test("normalizeAsrConfig keeps the user's device choice next to the resolved device", () => {
  assert.equal(normalizeAsrConfig({ device: "cpu" }).requestedDevice, "cpu");
  assert.equal(normalizeAsrConfig({ device: "cuda" }).requestedDevice, "cuda");
  assert.equal(normalizeAsrConfig({}).requestedDevice, process.env.ASR_DEVICE || "auto");
});

test("handleTranscribeLocked wires XXL to its own device and keeps the built-in engine safe", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const handler = source.match(/async function handleTranscribeLocked\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(handler, /resolveXxlAsr\(asrConfig\) \? getXxlRuntimeError\(asrConfig\) : getAsrRuntimeError\(asrConfig\)/);
  assert.match(handler, /const xxlDevice = resolveXxlDevice\(asrConfig\);/);
  assert.match(handler, /asrConfig: \{ \.\.\.asrConfig, language: xxlLanguage, device: xxlDevice \}/);
  // The built-in fallback never runs CUDA without the app-level runtime.
  assert.match(handler, /backend === "mlx" \? "mlx" : getAsrRuntimeError\(asrConfig\) \? "cpu" : asrConfig\.device;/);
  assert.match(handler, /const device = builtinDeviceFor\(backend\);[\s\S]*?buildBuiltinTranscribeArgs\(\{[\s\S]*?\bdevice,/);
});
