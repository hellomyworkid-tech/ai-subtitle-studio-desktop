"use strict";

// Only sample child processes launched by this instance. No command lines,
// local paths, prompt text or process identifiers belong in the status API.
const os = require("node:os");
const fs = require("node:fs");
const { execFile } = require("node:child_process");
const { childEnvironment } = require("./privacy");
const GiB = 1024 ** 3;
const chip = process.platform === "darwin" ? os.cpus()[0]?.model?.match(/Apple M\d+(?: (?:Max|Pro|Ultra))?/i)?.[0] : "";
const metalName = chip ? chip + " · Metal" : "Metal";

function run(file, args) {
  return new Promise(resolve => {
    execFile(file, args, { timeout: 1500, windowsHide: true, env: childEnvironment(), maxBuffer: 128 * 1024 },
      (error, output) => resolve(error ? "" : output));
  }).catch(() => ""); // Sandboxes may deny spawning a process synchronously.
}

function macAvailable(report) {
  const page = Number(report.match(/page size of (\d+) bytes/)?.[1]);
  const pages = name => Number(report.match(new RegExp("Pages " + name + ":\\s+(\\d+)"))?.[1]);
  // Inactive pages can often be reclaimed. Purgeable and file-backed
  // categories overlap these counts, so never add them a second time.
  return page * (pages("free") + pages("inactive") + (pages("speculative") || 0));
}

let memorySnapshot;
let sampledAt = 0;
function memory() {
  if (memorySnapshot && Date.now() - sampledAt < 2000) return memorySnapshot;
  sampledAt = Date.now();
  memorySnapshot = (async () => {
    const total = os.totalmem();
    const mac = process.platform === "darwin";
    const estimate = mac && macAvailable(await run("/usr/bin/vm_stat", []));
    const available = Number.isFinite(estimate) ? estimate : os.freemem();
    return { total, available: Math.min(total, Math.max(0, available)), estimated: mac };
  })();
  return memorySnapshot;
}

// Budget the weights only on cold start. Once loaded, their cost already
// influences system availability. Leave headroom for other apps and KV.
function parallelLimit(available, weights = 0) {
  const remaining = (available - weights) / GiB;
  if (remaining >= 8) return 4;
  if (remaining >= 4) return 2;
  return 1;
}

async function residentBytes(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return null;
  let kb;
  if (process.platform === "win32") {
    const result = await run(require("node:path").join(process.env.SystemRoot || "C:\\Windows", "System32", "tasklist.exe"), ["/FI", "PID eq " + pid, "/FO", "CSV", "/NH"]);
    const match = result.trim().match(/,"([\d.,\s]+)\s*K"$/i);
    kb = Number(match?.[1].replace(/\D/g, ""));
  } else {
    const result = await run(process.platform === "darwin" ? "/bin/ps" : "/usr/bin/ps", ["-p", String(pid), "-o", "rss="]);
    kb = Number(result.trim());
  }
  return kb > 0 && Number.isFinite(kb) ? kb * 1024 : null;
}

function parseLlamaStartup(text, cpuOnly = false) {
  let bytes = 0;
  let gpu = "";
  let layers = null;
  for (const line of text.split(/\r?\n/)) {
    const count = line.match(/offloaded (\d+)\/(\d+) layers to GPU/i);
    if (count) layers = { gpu: Number(count[1]), total: Number(count[2]) };
    const buffer = line.match(/(\S+)\s+(?:model|compute|KV|output) buffer size\s*=\s*([\d.]+) MiB/i);
    if (!buffer || !(Number(buffer[2]) > 0)) continue;
    bytes += Number(buffer[2]) * 1024 ** 2;
    if (/^(metal|mtl)/i.test(buffer[1])) gpu = metalName;
    if (/^cuda/i.test(buffer[1])) gpu = "CUDA";
    if (/^vulkan/i.test(buffer[1])) gpu = "Vulkan";
  }
  const device = cpuOnly || layers?.gpu === 0 ? "CPU" : gpu || (layers?.gpu > 0 ? "GPU" : "");
  return { device, layers, bufferBytes: Math.round(bytes) || null };
}

function llamaStartup(file, cpuOnly) {
  let fd;
  try {
    fd = fs.openSync(file, "r");
    const buffer = Buffer.alloc(512 * 1024);
    const length = fs.readSync(fd, buffer, 0, buffer.length, 0);
    return parseLlamaStartup(buffer.toString("utf8", 0, length), cpuOnly);
  } catch {
    return parseLlamaStartup("", cpuOnly);
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
  }
}

const live = new Map();
let recent = null;
function monitor(child, { name, device = "", weights = null, seconds = 0, speaker = false }) {
  const item = { name, device, weights, speaker, startedAt: Date.now(), speed: null };
  live.set(child, item);
  const finish = (code) => {
    if (!live.delete(child)) return;
    if (speaker) return; // Keep the last speech recognition result when a parallel speaker job exits.
    const elapsed = (Date.now() - item.startedAt) / 1000;
    const duration = item.duration || seconds;
    if (code === 0 && !item.speed && duration > 0 && elapsed > 0) item.speed = duration / elapsed;
    recent = { ...item, finishedAt: Date.now(), success: code === 0 };
  };
  child.once("close", finish);
  child.once("error", () => finish(null));
  return item;
}

function monitorPython(child, options) {
  const item = monitor(child, options);
  let carry = "";
  child.stderr.on("data", data => {
    const lines = (carry + data.toString()).split(/\r?\n/);
    carry = lines.pop().slice(-2048);
    for (const line of lines) {
      if (!line.includes("asr-progress") && !line.includes("model-device")) continue;
      let event;
      try { event = JSON.parse(line); } catch { continue; }
      const detail = event.event === "model-device" ? "device=" + event.device
        : event.event === "asr-progress" ? event.detail : "";
      const device = /\bdevice=(cpu|cuda|mlx|mps)\b/i.exec(detail)?.[1].toLowerCase();
      if (device) {
        if (device === "cpu" && (event.fallback === true || (item.device && item.device !== "CPU"))) item.cpuFallback = true;
        item.device = device === "mlx" ? metalName + " / MLX" : device.toUpperCase();
      }
      if (Number.isFinite(event.duration) && event.duration > 0) item.duration = event.duration;
    }
  });
}

function readCohere(item, line, allowCpuFallback = false) {
  if (!item) return;
  const backend = line.match(/^cohere(?:_v2)?:\s+(?:encoder\b.*?\b)?backend[:\s]+(\w+)/i)?.[1];
  if (/^CPU$/i.test(backend)) {
    item.device = "CPU";
    item.cpuFallback = allowCpuFallback;
  }
  if (/^(MTL|Metal)/i.test(backend)) item.device = metalName;
  if (/^Vulkan/i.test(backend)) item.device = "Vulkan";
  if (/^CUDA/i.test(backend)) item.device = "CUDA";
  const rate = line.match(/([\d.]+)x realtime/i);
  if (Number(rate?.[1]) > 0) item.speed = Number(rate[1]);
}

async function recognitionStatus() {
  const list = await Promise.all([...live].map(async ([child, item]) => {
    const rss = await residentBytes(child.pid);
    if (!live.has(child)) return null;
    return { ...item, rss };
  }));
  return { active: list.filter(Boolean).sort((a, b) => Number(a.speaker) - Number(b.speaker)), recent };
}

module.exports = { memory, macAvailable, parallelLimit, residentBytes, parseLlamaStartup, llamaStartup,
  monitor, monitorPython, readCohere, recognitionStatus, metalName };
