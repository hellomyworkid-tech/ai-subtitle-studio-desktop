// Local LLM runtime: a pinned llama.cpp build (llama-server) and GGUF models,
// both downloaded on demand into the data dir, so correction and translation
// can run on this machine without a paid cloud API. server.js wires this in
// as the "local" provider: ensureLocalLlmServer() starts llama-server for the
// chosen model on a loopback port and the existing OpenAI-compatible request
// path talks to it. One server runs at a time; it stops after a idle period
// and when the app exits.
const { childEnvironment } = require("./electron/privacy");
const resources = require("./electron/model-resources");
const childProcess = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const { sha256File, downloadVerifiedFile, renameWithRetry, formatDownloadSize } = require("./electron/resumable-download");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");

// llama.cpp is pinned so every install runs the build the app was tested
// with. macOS gets the Metal build; Windows gets the Vulkan build, which runs
// on NVIDIA, AMD and Intel GPUs alike and is small (the CUDA build plus its
// runtime is ~600 MB). Without a usable GPU llama.cpp falls back to the CPU.
const LLAMA_CPP_BUILD = "b12020";
const LLAMA_CPP_ASSETS = {
  "darwin-arm64": {
    file: `llama-${LLAMA_CPP_BUILD}-bin-macos-arm64.tar.gz`,
    bytes: 16509249,
    sha256: "b630ebd5da34b02e86f7294dd5743aba842a0a02cb023130debd64599721c541"
  },
  "darwin-x64": {
    file: `llama-${LLAMA_CPP_BUILD}-bin-macos-x64.tar.gz`,
    bytes: 12248997,
    sha256: "774fba46a668cf6c94eb8d515b2dfb5897878ab6da08943585f487a1dd1aa6a0"
  },
  "win32-x64": {
    file: `llama-${LLAMA_CPP_BUILD}-bin-win-vulkan-x64.zip`,
    bytes: 37515077,
    sha256: "aa3452dfa16cdf7d902b44e5445e43e13023c64fb179ca7a13d60611d4371691"
  }
};

// Models are GGUF files pinned by size and SHA-256, so any of the sources may
// serve them: Hugging Face, its CN mirror, and ModelScope (fast in China).
// `protocol` picks the request format: "hy-mt" models are translation-only
// and get Hy-MT2's own prompt templates; "chat" models are general
// instruction models that also handle correction and the other LLM steps.
//
// All three are Tencent's Hy-MT2 translation models (Apache-2.0, 33
// languages). Larger variants generally improve translation quality, while
// the smaller variants need less memory.
const LOCAL_LLM_MODELS = [
  {
    id: "hy-mt2-7b",
    label: "Hy-MT2 7B（标准）",
    description: "腾讯混元翻译模型，质量和速度均衡。",
    memoryHint: "建议 16GB 以上内存",
    repo: "tencent/Hy-MT2-7B-GGUF",
    modelscopeRepo: "Tencent-Hunyuan/Hy-MT2-7B-GGUF",
    file: "Hy-MT2-7B-Q4_K_M.gguf",
    bytes: 4624648896,
    sha256: "9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b",
    memoryGb: 8,
    protocol: "hy-mt",
    glossary: true
  },
  {
    id: "hy-mt2-30b-a3b",
    label: "Hy-MT2 30B-A3B（高质量）",
    description: "同系列的大模型，译文最接近云端，速度和 7B 相近。",
    memoryHint: "需要 32GB 以上内存（Windows 为显存加内存）",
    repo: "tencent/Hy-MT2-30B-A3B-GGUF",
    file: "Hy-MT2-30B-A3B-Q4_K_M.gguf",
    bytes: 18236702880,
    sha256: "bb44b11bb0f7cd3d1321645b41e911cd3de2e473731227fc6bf37aa18b543f88",
    memoryGb: 24,
    protocol: "hy-mt",
    glossary: true
  },
  {
    id: "hy-mt2-1.8b",
    label: "Hy-MT2 1.8B（轻量）",
    description: "小模型，译文错误明显多一些。",
    memoryHint: "8GB 内存的电脑也能用",
    repo: "tencent/Hy-MT2-1.8B-GGUF",
    modelscopeRepo: "Tencent-Hunyuan/Hy-MT2-1.8B-GGUF",
    file: "Hy-MT2-1.8B-Q8_0.gguf",
    bytes: 1908528192,
    sha256: "5c3fe0b1408a5ceb0143184ef247b11b579c525f4b02b060e6c851bb76fef1a4",
    memoryGb: 4,
    protocol: "hy-mt",
    glossary: false,
    inlineData: false
  }
];

const DEFAULT_IDLE_MS = 10 * 60 * 1000;
const SERVER_START_TIMEOUT_MS = 3 * 60 * 1000;
const GITHUB_MIRROR_PREFIXES = ["", "https://ghproxy.net/", "https://gh-proxy.com/"];

function platformKey(platform = process.platform, arch = process.arch) {
  return `${platform}-${arch}`;
}

function getLlamaCppAsset(platform = process.platform, arch = process.arch) {
  return LLAMA_CPP_ASSETS[platformKey(platform, arch)] || null;
}

function getLocalLlmModel(modelId) {
  return LOCAL_LLM_MODELS.find((model) => model.id === modelId) || null;
}

// The suggestion for this machine: 30B-A3B where the GPU shares a large
// memory (Apple Silicon with 32 GB+), 1.8B below 12 GB, 7B otherwise. On
// Windows the 30B model needs VRAM plus RAM offload, so it is never the
// default there; users can still pick it.
function recommendedLocalLlmModelId({ totalMemoryBytes = os.totalmem(), platform = process.platform, arch = process.arch } = {}) {
  const gb = totalMemoryBytes / 1024 ** 3;
  if (platform === "darwin" && arch === "arm64" && gb >= 30) {
    return "hy-mt2-30b-a3b";
  }
  return gb < 12 ? "hy-mt2-1.8b" : "hy-mt2-7b";
}

function defaultLocalLlmModelId() {
  return recommendedLocalLlmModelId();
}

function runtimeDir(dataDir) {
  return path.join(dataDir, "bin", "llama.cpp", LLAMA_CPP_BUILD);
}

function localModelsDir(dataDir) {
  return process.env.LOCAL_LLM_MODEL_DIR || path.join(dataDir, "models", "llm");
}

function localModelPath(dataDir, model) {
  return path.join(localModelsDir(dataDir), model.file);
}

function serverBinaryName(platform = process.platform) {
  return platform === "win32" ? "llama-server.exe" : "llama-server";
}

// The archives nest the binaries one directory deep on macOS and not at all
// on Windows; search instead of hard-coding either layout.
function findFileRecursive(dir, name, depth = 3) {
  if (!fs.existsSync(dir)) {
    return "";
  }
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === name) {
      return full;
    }
  }
  if (depth <= 0) {
    return "";
  }
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      const found = findFileRecursive(path.join(dir, entry.name), name, depth - 1);
      if (found) {
        return found;
      }
    }
  }
  return "";
}

function findLlamaServer(dataDir, platform = process.platform) {
  if (process.env.LLAMA_SERVER_PATH && fs.existsSync(process.env.LLAMA_SERVER_PATH)) {
    return process.env.LLAMA_SERVER_PATH;
  }
  return findFileRecursive(runtimeDir(dataDir), serverBinaryName(platform));
}

function runtimeStatus(dataDir) {
  const asset = getLlamaCppAsset();
  const binary = findLlamaServer(dataDir);
  return {
    supported: Boolean(asset),
    installed: Boolean(binary),
    build: LLAMA_CPP_BUILD,
    path: binary,
    downloadBytes: asset ? asset.bytes : 0
  };
}

function listLocalLlmModels(dataDir) {
  return LOCAL_LLM_MODELS.map((model) => {
    const file = localModelPath(dataDir, model);
    const partial = `${file}.part`;
    return {
      id: model.id,
      label: model.label,
      description: model.description,
      memoryHint: model.memoryHint,
      bytes: model.bytes,
      memoryGb: model.memoryGb,
      protocol: model.protocol,
      recommended: model.id === recommendedLocalLlmModelId(),
      downloaded: isModelFileComplete(file, model),
      partialBytes: fs.existsSync(partial) ? fs.statSync(partial).size : 0
    };
  });
}

function isModelFileComplete(file, model) {
  try {
    return fs.statSync(file).size === model.bytes;
  } catch {
    return false;
  }
}

function modelDownloadUrls(model, env = process.env) {
  const urls = [];
  const custom = String(env.HF_ENDPOINT || "").trim().replace(/\/$/, "");
  for (const endpoint of [custom, "https://huggingface.co", "https://hf-mirror.com"].filter(Boolean)) {
    const url = `${endpoint}/${model.repo}/resolve/main/${model.file}`;
    if (!urls.includes(url)) {
      urls.push(url);
    }
  }
  if (model.modelscopeRepo) {
    urls.push(`https://modelscope.cn/models/${model.modelscopeRepo}/resolve/master/${model.file}`);
  }
  return urls;
}

function runtimeDownloadUrls(asset) {
  const url = `https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_BUILD}/${asset.file}`;
  return GITHUB_MIRROR_PREFIXES.map((prefix) => `${prefix}${url}`);
}

function extractTarGz(archive, destDir) {
  fs.mkdirSync(destDir, { recursive: true });
  const result = childProcess.spawnSync("tar", ["-xzf", archive, "-C", destDir], { encoding: "utf8" });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`tar failed: ${String(result.stderr || "").trim() || `exit ${result.status}`}`);
  }
}

// Downloads, verifies and unpacks the llama.cpp build for this platform.
// `extractZip` is the asynchronous Windows ZIP extractor in server.js.
async function installLlamaCppRuntime({ dataDir, onProgress, isCancelled, log, extractZip, download = downloadVerifiedFile }) {
  const asset = getLlamaCppAsset();
  if (!asset) {
    throw new Error(`本地模型暂不支持这个平台（${platformKey()}）。`);
  }
  const existing = findLlamaServer(dataDir);
  if (existing) {
    return existing;
  }
  const target = runtimeDir(dataDir);
  const archive = path.join(path.dirname(target), asset.file);
  log?.(`下载推理引擎 llama.cpp ${LLAMA_CPP_BUILD}（${formatDownloadSize(asset.bytes)}）……`);
  await download({ urls: runtimeDownloadUrls(asset), destPath: archive, bytes: asset.bytes, sha256: asset.sha256, onProgress, isCancelled, log });
  const staging = `${target}.extracting`;
  fs.rmSync(staging, { recursive: true, force: true });
  if (asset.file.endsWith(".zip")) {
    await extractZip(archive, staging);
  } else {
    extractTarGz(archive, staging);
  }
  fs.rmSync(target, { recursive: true, force: true });
  await renameWithRetry(staging, target);
  fs.rmSync(archive, { force: true });
  const binary = findLlamaServer(dataDir);
  if (!binary) {
    throw new Error("推理引擎解压后没有找到 llama-server。");
  }
  if (process.platform !== "win32") {
    fs.chmodSync(binary, 0o755);
  }
  return binary;
}

async function downloadLocalLlmModel({ dataDir, modelId, onProgress, isCancelled, log, download = downloadVerifiedFile }) {
  const model = getLocalLlmModel(modelId);
  if (!model) {
    throw new Error(`未知的本地模型：${modelId}`);
  }
  const destPath = localModelPath(dataDir, model);
  if (isModelFileComplete(destPath, model)) {
    return destPath;
  }
  log?.(`下载本地模型 ${model.label}（${formatDownloadSize(model.bytes)}）……`);
  return download({ urls: modelDownloadUrls(model), destPath, bytes: model.bytes, sha256: model.sha256, onProgress, isCancelled, log });
}

function deleteLocalLlmModel({ dataDir, modelId }) {
  const model = getLocalLlmModel(modelId);
  if (!model) {
    throw new Error(`未知的本地模型：${modelId}`);
  }
  if (modelBusy(modelId)) throw Object.assign(new Error("本地模型正在使用，无法删除。"), { statusCode: 409 });
  if (serverState.child && serverState.modelId === modelId) {
    stopLocalLlmServer();
  }
  const file = localModelPath(dataDir, model);
  fs.rmSync(file, { force: true });
  fs.rmSync(`${file}.part`, { force: true });
}

// ---- llama-server lifecycle ------------------------------------------------

const serverState = {
  child: null,
  modelId: "",
  port: 0,
  apiKey: "",
  parallel: 0,
  starting: null,
  stopVersion: 0,
  cpuFallback: false,
  speed: null,
  telemetry: null,
  lastUsedAt: 0,
  idleTimer: null,
  killTree: null
};

// Hold a lease across the whole task, including glossary, batch gaps and review.
// The server may be resident and idle between tasks without holding a lease.
let leasedModel = "";
let leases = 0;
let activeRequests = 0;
const waiters = [];
let lastRun = null;

function modelBusy(modelId) {
  if (modelId && leasedModel && modelId !== leasedModel && modelId !== serverState.modelId) return false;
  return Boolean(serverState.starting || leases || activeRequests || waiters.length);
}

function holdModel(modelId) {
  if (leasedModel && leasedModel !== modelId) {
    throw Object.assign(new Error("本地模型正在执行任务，请等任务结束后再切换模型。"), { statusCode: 409 });
  }
  leasedModel = modelId;
  leases++;
  return () => {
    if (--leases === 0) leasedModel = "";
    touchLocalLlmServer();
  };
}

function unloadModel(modelId) {
  if (modelBusy()) throw Object.assign(new Error("模型正在加载或执行任务，暂时无法卸载。"), { statusCode: 409 });
  if (!modelId || modelId !== serverState.modelId || !isServerAlive()) {
    throw Object.assign(new Error("模型状态已变化，请刷新后再试。"), { statusCode: 409 });
  }
  return stopLocalLlmServer();
}

function refreshLimit(available) {
  return Math.min(serverState.parallel, resources.parallelLimit(available));
}

// The loaded server has a fixed slot count. Throttle only new requests,
// including requests from other tasks. Never interrupt a running generation.
async function runRequest(config, request, cancelled) {
  if (!isServerAlive() || config.baseUrl !== serverInfo().baseUrl) return request();
  const child = serverState.child;
  while (true) {
    const { available } = await resources.memory();
    if (cancelled?.()) throw new Error("Translation was cancelled.");
    if (serverState.child !== child || !isServerAlive()) throw new Error("本地模型已停止。");
    if (activeRequests < refreshLimit(available)) break;
    await new Promise(resolve => waiters.push(resolve));
  }
  activeRequests++;
  touchLocalLlmServer();
  try {
    const result = await request();
    const speed = Number(result?.timings?.predicted_per_second);
    if (serverState.child === child && speed > 0 && Number.isFinite(speed)) {
      serverState.speed = speed;
    }
    return result;
  } finally {
    activeRequests--;
    touchLocalLlmServer();
    for (const resume of waiters.splice(0)) resume();
  }
}

async function modelStatus() {
  const mem = await resources.memory();
  const child = serverState.child;
  const rss = child ? await resources.residentBytes(child.pid) : null;
  const running = isServerAlive();
  const model = getLocalLlmModel(serverState.modelId || leasedModel);
  return {
    state: serverState.starting ? "loading" : !running ? "idle" : modelBusy() ? "busy" : "ready",
    ...(model && (running || serverState.starting) ? {
      name: model.label.split("（")[0], id: model.id, weights: model.bytes,
      rss: serverState.child === child ? rss : null,
      ...(running && !serverState.starting ? {
        ...serverState.telemetry, speed: serverState.speed,
        cpuFallback: serverState.cpuFallback, slots: serverState.parallel,
        limit: refreshLimit(mem.available), activeRequests, lastUsedAt: serverState.lastUsedAt
      } : {})
    } : {}),
    recent: lastRun
  };
}

function rememberServer() {
  if (serverState.telemetry) {
    lastRun = { name: getLocalLlmModel(serverState.modelId)?.label.split("（")[0],
      device: serverState.telemetry.device, cpuFallback: serverState.cpuFallback,
      speed: serverState.speed, finishedAt: Date.now() };
  }
  serverState.telemetry = null;
  serverState.speed = null;
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.unref();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

function buildServerArgs(model, modelPath, port, parallel) {
  // One KV pool shared by all slots: a long correction prompt can use more
  // than its share while the other slots are idle.
  const contextTokens = (model.contextPerSlot || 4096) * parallel;
  return [
    "-m", modelPath,
    "--host", "127.0.0.1",
    "--port", String(port),
    "-c", String(contextTokens),
    "-np", String(parallel),
    "-kvu",
    "--no-webui", "--verbosity", "4",
    ...(model.reasoning === false ? ["--reasoning", "off"] : [])
  ];
}

function serverInfo() {
  return {
    baseUrl: `http://127.0.0.1:${serverState.port}/v1`,
    apiKey: serverState.apiKey,
    modelId: serverState.modelId,
    parallel: serverState.parallel,
    cpuFallback: serverState.cpuFallback
  };
}

function isServerAlive() {
  return Boolean(serverState.child && serverState.child.exitCode === null && serverState.child.signalCode === null);
}

function touchLocalLlmServer() {
  serverState.lastUsedAt = Date.now();
}

function tailFile(file, lines = 8) {
  try {
    return fs.readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean).slice(-lines).join("\n");
  } catch {
    return "";
  }
}

// Only retry a failed Metal initialization. A model error, cancellation,
// timeout or a generic mention of Metal is not evidence of device failure.
function failedMetalInit(logPath) {
  return /\bggml_(?:metal_init|backend_metal_device_init_backend):\s*(?:error:\s*)?failed to (?:create command queue|allocate context)\b/i.test(tailFile(logPath, 48));
}

async function waitForHealth(port, child, logPath, { timeoutMs = SERVER_START_TIMEOUT_MS, fetchImpl = fetch } = {}) {
  let spawnError;
  child.once("error", error => { spawnError = error; });
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (spawnError) throw spawnError;
    if (child.exitCode !== null || child.signalCode !== null) {
      throw new Error(`本地模型启动失败（llama-server 已退出）。\n${tailFile(logPath)}`);
    }
    try {
      const response = await fetchImpl(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) });
      if (response.ok) {
        return;
      }
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error(`本地模型在 ${Math.round(timeoutMs / 1000)} 秒内没有就绪。\n${tailFile(logPath)}`);
}

// Starts (or reuses) llama-server for `modelId`. Concurrent callers share one
// start; switching models stops the old server first.
async function ensureLocalLlmServer({ dataDir, logDir, modelId, log, parallel, spawn = childProcess.spawn, killTree, idleMs = DEFAULT_IDLE_MS, platform = process.platform }) {
  while (serverState.starting) {
    await serverState.starting.catch(() => {});
  }
  if (isServerAlive() && serverState.modelId === modelId) {
    touchLocalLlmServer();
    return serverInfo();
  }
  const model = getLocalLlmModel(modelId);
  if (!model) {
    throw new Error(`未知的本地模型：${modelId}`);
  }
  const modelPath = localModelPath(dataDir, model);
  if (!isModelFileComplete(modelPath, model)) {
    throw new Error(`本地模型「${model.label}」还没有下载，请在大模型设置里点「下载模型」。`);
  }
  const binary = findLlamaServer(dataDir);
  if (!binary) {
    throw new Error("本地模型的推理引擎还没有安装，请在大模型设置里点「安装引擎」。");
  }
  serverState.starting = (async () => {
    stopLocalLlmServer({ fallbackKillTree: killTree });
    const version = serverState.stopVersion;
    const { available } = await resources.memory();
    parallel ??= resources.parallelLimit(available, model.bytes);
    log?.(`本地翻译并发上限 ${parallel} 路，启动前可用内存约 ${(available / 1024 ** 3).toFixed(1)} GiB。`);
    fs.mkdirSync(logDir, { recursive: true });
    log?.(`启动本地模型 ${model.label}（llama.cpp ${LLAMA_CPP_BUILD}）……`);
    const startedAt = Date.now();
    for (const cpuOnly of [false, true]) {
      const port = await getFreePort();
      if (version !== serverState.stopVersion) throw new Error("本地模型启动已取消。");
      const apiKey = crypto.randomBytes(16).toString("hex");
      const args = buildServerArgs(model, modelPath, port, parallel);
      if (cpuOnly) args.push("--device", "none", "-ngl", "0", "-nkvo", "--fit", "off");
      const logPath = path.join(logDir, cpuOnly ? "llama-server-cpu.log" : "llama-server.log");
      const logFd = fs.openSync(logPath, "w");
      let child;
      try {
        child = spawn(binary, args, {
          cwd: path.dirname(binary),
          env: { ...childEnvironment(), LLAMA_API_KEY: apiKey },
          stdio: ["ignore", logFd, logFd],
          windowsHide: true,
          detached: process.platform !== "win32"
        });
      } finally {
        fs.closeSync(logFd);
      }
      Object.assign(serverState, { child, modelId, port, apiKey, parallel, cpuFallback: cpuOnly, killTree: killTree || null });
      child.on("exit", () => {
        if (serverState.child === child) {
          rememberServer();
          Object.assign(serverState, { child: null, modelId: "", port: 0, cpuFallback: false, killTree: null });
        }
      });
      try {
        await waitForHealth(port, child, logPath);
        if (version !== serverState.stopVersion || !isServerAlive()) throw new Error("本地模型启动已停止。");
        serverState.telemetry = resources.llamaStartup(logPath, cpuOnly);
        log?.(`本地推理设备 · ${serverState.telemetry.device || "引擎未报告"}`);
        break;
      } catch (error) {
        if (!cpuOnly && platform === "darwin" && version === serverState.stopVersion &&
            child.exitCode > 0 && failedMetalInit(logPath)) {
          log?.("本地翻译模型的 Metal 初始化失败，正在改用 CPU 重试。");
          continue;
        }
        const stopped = version !== serverState.stopVersion;
        stopLocalLlmServer();
        if (cpuOnly && !stopped) {
          throw new Error(`Metal 初始化失败，切换到 CPU 后仍无法启动。\n${error.message}`, { cause: error });
        }
        throw error;
      }
    }
    log?.(`本地模型已就绪（${serverState.cpuFallback ? "CPU，" : ""}${((Date.now() - startedAt) / 1000).toFixed(1)} 秒，${parallel} 路并行）。`);
    touchLocalLlmServer();
    scheduleIdleStop(idleMs);
  })();
  try {
    await serverState.starting;
  } finally {
    serverState.starting = null;
  }
  return serverInfo();
}

function scheduleIdleStop(idleMs) {
  clearInterval(serverState.idleTimer);
  serverState.idleTimer = setInterval(() => {
    if (!modelBusy() && isServerAlive() && Date.now() - serverState.lastUsedAt > idleMs) {
      stopLocalLlmServer();
    }
  }, Math.min(idleMs, 30 * 1000));
  serverState.idleTimer.unref?.();
}

// force: the app is exiting and cannot wait for a graceful shutdown, so the
// server (which has no state to save) is killed outright; otherwise it may
// outlive the app holding gigabytes of memory.
function stopLocalLlmServer({ force = false, fallbackKillTree } = {}) {
  rememberServer();
  serverState.stopVersion++;
  serverState.cpuFallback = false;
  clearInterval(serverState.idleTimer);
  serverState.idleTimer = null;
  const child = serverState.child;
  // A replacement may supply a tree killer for an unmanaged child. Never
  // let a previous child's callback outlive the process it belongs to.
  const killTree = serverState.killTree || fallbackKillTree;
  Object.assign(serverState, { child: null, modelId: "", port: 0, killTree: null });
  if (!child || child.exitCode !== null) {
    return false;
  }
  if (force && process.platform !== "win32") {
    try {
      process.kill(-child.pid, "SIGKILL");
    } catch {
      try {
        child.kill("SIGKILL");
      } catch {}
    }
    return true;
  }
  if (force && process.platform === "win32" && Number.isInteger(child.pid) && child.pid > 0) {
    // App exit cannot wait for an async taskkill spawn: terminate the tree
    // synchronously so llama-server.exe never stays behind holding gigabytes
    // of VRAM/RAM.
    try {
      const result = childProcess.spawnSync("taskkill", ["/pid", String(child.pid), "/T", "/F"], {
        windowsHide: true,
        stdio: "ignore",
        timeout: 3000
      });
      if (!result.error) {
        return true;
      }
    } catch {}
    try {
      child.kill();
    } catch {}
    return true;
  }
  if (killTree) {
    killTree(child);
  } else {
    try {
      child.kill("SIGTERM");
    } catch {}
  }
  return true;
}

function localLlmServerStatus() {
  return { running: isServerAlive(), modelId: isServerAlive() ? serverState.modelId : "" };
}

module.exports = {
  sha256File,
  LLAMA_CPP_BUILD,
  LLAMA_CPP_ASSETS,
  LOCAL_LLM_MODELS,
  getLlamaCppAsset,
  getLocalLlmModel,
  recommendedLocalLlmModelId,
  defaultLocalLlmModelId,
  runtimeStatus,
  listLocalLlmModels,
  modelDownloadUrls,
  runtimeDownloadUrls,
  downloadVerifiedFile,
  renameWithRetry,
  installLlamaCppRuntime,
  downloadLocalLlmModel,
  deleteLocalLlmModel,
  buildServerArgs,
  ensureLocalLlmServer,
  holdModel, runRequest, unloadModel, modelStatus,
  stopLocalLlmServer,
  touchLocalLlmServer,
  localLlmServerStatus,
  localModelPath,
  findLlamaServer
};
