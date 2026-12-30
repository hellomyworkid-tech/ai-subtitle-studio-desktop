// Cohere Transcribe 2.0 local ASR via CrispASR (GGUF): zero-PyTorch,
// low-VRAM native binary + quantized GGUF models, downloaded on demand into
// the data dir. Mirrors local-llm.js's pinned-asset architecture.
//
// Pipeline guarantees (verified empirically on real ja/en drama/action audio):
// 1. Abutting <=28s natural-pause energy-valley windowing via `--vad-import`
//    (skips only dead digital silence so BGM-buried shouts survive, avoids
//    runtime Silero downloads, and prevents long-context greedy loops).
// 2. Always reads `-ojf` JSON (never `-osrt`/`--split-on-punct`) and
//    reconciles `transcription[].text` against `transcription[].words` so the
//    1,299-char CJK CTC alignment tokenizer never drops Kanji/Hanzi.
// 3. Clamps leading subword CTC drift, collapses runaway repetition loops,
//    aggregates CJK subwords with `Intl.Segmenter`, and builds timed cues +
//    synchronized `ai-subtitle-studio.transcript.v1` sidecar words.
// 4. Aliases non-ASCII Windows paths via hardlinks inside an ASCII temp dir
//    so `crispasr.exe` works cleanly under `%APPDATA%\AI字幕工坊` and on
//    Unicode video/audio filenames across any Windows locale.
const { childEnvironment } = require("./electron/privacy");
const childProcess = require("node:child_process");
const dialogueReview = require("./electron/dialogue-review");
const fs = require("node:fs");
const { downloadVerifiedFile, renameWithRetry, formatDownloadSize } = require("./electron/resumable-download");
const os = require("node:os");
const path = require("node:path");

const CRISPASR_VERSION = "v0.8.57";
const CRISPASR_REPO = "CrispStrobe/CrispASR";

const CRISPASR_ASSETS = {
  "win32-x64": {
    vulkan: {
      variant: "vulkan",
      file: "crispasr-windows-x86_64-vulkan.zip",
      bytes: 38090665,
      sha256: "71170db79c9d0e42f1d652a98eabca19198e5eaceb517201437c9d28a38db568"
    },
    cpu: {
      variant: "cpu",
      file: "crispasr-windows-x86_64-cpu.zip",
      bytes: 9898428,
      sha256: "08beddf6eb2fed9e4c099211945e0ddb591c16b8825edee46b664a2b2d04807e"
    }
  },
  "darwin-arm64": {
    default: {
      variant: "default",
      file: "crispasr-macos-arm64.tar.gz",
      bytes: 19327460,
      sha256: "b66466005a270ed7b1a2cb43c98e8815d6de74fbe0e9f4b735dc7a102494e02a"
    }
  },
  "darwin-x64": {
    default: {
      variant: "default",
      file: "crispasr-macos-x86_64.tar.gz",
      bytes: 19919125,
      sha256: "28702f6b1f13306506a534049d7ee792fabd0ee6bef3f0e90860af4d9dd28759"
    }
  }
};

// Pinned GGUF checkpoints of Cohere Transcribe 2.0 (Apache-2.0, 14 languages).
// Every model is verified by exact byte length and SHA-256 so Hugging Face,
// hf-mirror, custom HF_ENDPOINT, and future ModelScope mirrors are all safe.
const COHERE_GGUF_MODELS = [
  {
    id: "cohere-2-q5_k",
    label: "Cohere Transcribe 2.0 Q5_K（推荐，高准）",
    description: "14 语高准确率模型（日/英/中/韩/欧），GPU 约 40-55x 实时。",
    memoryHint: "约 1.52 GB；建议 ≥4GB 独显或 Apple Silicon（峰值显存约 2.1-2.6 GB）",
    repo: "cstr/cohere-transcribe-2.0-GGUF",
    modelscopeRepo: "",
    file: "cohere-transcribe-2-q5_k.gguf",
    bytes: 1517371360,
    sha256: "f13ebce25f139a2cff7055b185a54238bc63f47f849ca41cedc5592a9761bb41",
    memoryGb: 4
  },
  {
    id: "cohere-2-q4_k",
    label: "Cohere Transcribe 2.0 Q4_K（均衡 / 核显）",
    description: "体积更小、显存占用更低，适合核显（Intel Arc / AMD）或低显存显卡。",
    memoryHint: "约 1.25 GB；适合核显 / 4GB 显卡或 8GB+ 内存",
    repo: "cstr/cohere-transcribe-2.0-GGUF",
    modelscopeRepo: "",
    file: "cohere-transcribe-2-q4_k.gguf",
    bytes: 1251917792,
    sha256: "1d20179c4e6a1025b88be8b688e0fd3889064d81e78ba035c5dc9d1e1a722960",
    memoryGb: 3
  },
  {
    id: "cohere-2-nano-q8_0",
    label: "Cohere Transcribe 2.0 Nano Q8_0（纯 CPU 极速）",
    description: "轻量版 14 语模型，纯 CPU 约 18x 实时，准确率略低于 2.0 标准版。",
    memoryHint: "约 504 MB；无独显/核显的电脑也能流畅运行",
    repo: "cstr/cohere-transcribe-2.0-nano-GGUF",
    modelscopeRepo: "",
    file: "cohere-transcribe-2-nano-q8_0.gguf",
    bytes: 504498240,
    sha256: "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037",
    memoryGb: 2
  }
];

const COHERE_SUPPORTED_LANGUAGES = new Set([
  "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
]);

const GITHUB_MIRROR_PREFIXES = ["", "https://ghproxy.net/", "https://gh-proxy.com/"];
const UNUSED_WINDOWS_VULKAN_FILES = new Set(["whisper.dll", "crispasr-quantize.exe"]);

const diagnosticsCache = new Map();
const pendingDiagnostics = new Map();

function platformKey(platform = process.platform, arch = process.arch) {
  return `${platform}-${arch}`;
}

function getCrispAsrAssetMap(platform = process.platform, arch = process.arch) {
  return CRISPASR_ASSETS[platformKey(platform, arch)] || null;
}

function getCrispAsrAssetSpecs(platform = process.platform, arch = process.arch) {
  const map = getCrispAsrAssetMap(platform, arch);
  return map ? Object.values(map) : [];
}

function getCrispAsrModel(modelId) {
  return COHERE_GGUF_MODELS.find((model) => model.id === modelId) || null;
}

function normalizeCohereLanguage(language) {
  const raw = String(language || "").trim().toLowerCase();
  if (!raw || raw === "auto") {
    return "";
  }
  const base = raw.split(/[-_]/)[0];
  return COHERE_SUPPORTED_LANGUAGES.has(base) ? base : "";
}

function isCohereLanguageSupported(language) {
  const raw = String(language || "").trim().toLowerCase();
  if (!raw || raw === "auto") {
    return true;
  }
  const base = raw.split(/[-_]/)[0];
  return COHERE_SUPPORTED_LANGUAGES.has(base);
}

function recommendedCrispAsrModelId({
  devices = null,
  totalMemoryBytes = os.totalmem(),
  platform = process.platform,
  arch = process.arch
} = {}) {
  if (platform === "darwin" && arch === "arm64") {
    return "cohere-2-q5_k";
  }
  if (Array.isArray(devices) && devices.length > 0) {
    const hasDiscrete = devices.some((d) => d.backend === "vulkan" && d.uma === false);
    if (hasDiscrete) {
      return "cohere-2-q5_k";
    }
    const hasIntegrated = devices.some((d) => d.backend === "vulkan" && d.uma === true);
    if (hasIntegrated) {
      return "cohere-2-q4_k";
    }
  }
  const gb = totalMemoryBytes / 1024 ** 3;
  if (gb < 10) {
    return "cohere-2-nano-q8_0";
  }
  return "cohere-2-q5_k";
}

function defaultCrispAsrModelId() {
  return recommendedCrispAsrModelId();
}

function runtimeBaseDir(dataDir) {
  return path.join(dataDir, "bin", "crispasr", CRISPASR_VERSION);
}

function runtimeVariantDir(dataDir, variant) {
  return path.join(runtimeBaseDir(dataDir), variant);
}

function modelsDir(dataDir) {
  return process.env.CRISPASR_MODEL_DIR || path.join(dataDir, "models", "cohere-asr");
}

function modelFilePath(dataDir, model) {
  return path.join(modelsDir(dataDir), model.file);
}

function binaryName(platform = process.platform) {
  return platform === "win32" ? "crispasr.exe" : "crispasr";
}

function findFileRecursive(dir, name, depth = 3) {
  if (!dir || !fs.existsSync(dir)) {
    return "";
  }
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name.toLowerCase() === name.toLowerCase()) {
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

function findCrispAsrBinaries(dataDir, platform = process.platform) {
  const exe = binaryName(platform);
  if (platform === "win32") {
    const envVulkan = process.env.CRISPASR_VULKAN_PATH || process.env.CRISPASR_BIN_PATH || "";
    const envCpu = process.env.CRISPASR_CPU_PATH || "";
    const vulkan =
      (envVulkan && fs.existsSync(envVulkan) ? envVulkan : "") ||
      findFileRecursive(runtimeVariantDir(dataDir, "vulkan"), exe);
    const cpu =
      (envCpu && fs.existsSync(envCpu) ? envCpu : "") ||
      findFileRecursive(runtimeVariantDir(dataDir, "cpu"), exe);
    return { vulkan, cpu, default: "", primary: vulkan || cpu };
  }
  const envBin = process.env.CRISPASR_BIN_PATH || "";
  const def =
    (envBin && fs.existsSync(envBin) ? envBin : "") ||
    findFileRecursive(runtimeVariantDir(dataDir, "default"), exe);
  return { vulkan: "", cpu: "", default: def, primary: def };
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
  const url = `https://github.com/${CRISPASR_REPO}/releases/download/${CRISPASR_VERSION}/${asset.file}`;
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

function pruneUnusedFilesRecursive(dir, namesToRemove, depth = 3) {
  if (!dir || !fs.existsSync(dir)) {
    return;
  }
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && namesToRemove.has(entry.name.toLowerCase())) {
      try {
        fs.rmSync(full, { force: true });
      } catch {}
    } else if (entry.isDirectory() && depth > 0) {
      pruneUnusedFilesRecursive(full, namesToRemove, depth - 1);
    }
  }
}

async function installCrispAsrRuntime({
  dataDir,
  onProgress,
  isCancelled,
  log,
  extractZip,
  download = downloadVerifiedFile,
  platform = process.platform,
  arch = process.arch
}) {
  const specs = getCrispAsrAssetSpecs(platform, arch);
  if (specs.length === 0) {
    throw new Error(`Cohere Transcribe 2 暂不支持这个平台（${platformKey(platform, arch)}）。`);
  }
  const binaries = findCrispAsrBinaries(dataDir, platform);
  const missing = specs.filter((spec) => !binaries[spec.variant]);
  if (missing.length === 0) {
    return binaries;
  }

  const totalBytes = missing.reduce((sum, spec) => sum + spec.bytes, 0);
  let completedBytes = 0;

  for (const spec of missing) {
    if (isCancelled && isCancelled()) {
      throw new Error("Download cancelled.");
    }
    const target = runtimeVariantDir(dataDir, spec.variant);
    const archive = path.join(runtimeBaseDir(dataDir), spec.file);
    log?.(`下载 CrispASR 推理引擎 ${CRISPASR_VERSION}（${spec.variant}，${formatDownloadSize(spec.bytes)}）……`);
    await download({
      urls: runtimeDownloadUrls(spec),
      destPath: archive,
      bytes: spec.bytes,
      sha256: spec.sha256,
      isCancelled,
      log,
      onProgress: (received) => {
        onProgress?.(completedBytes + received, totalBytes);
      }
    });
    completedBytes += spec.bytes;

    const staging = `${target}.extracting`;
    fs.rmSync(staging, { recursive: true, force: true });
    if (spec.file.endsWith(".zip")) {
      if (typeof extractZip !== "function") {
        throw new Error("缺少 Windows ZIP 解压器（extractZip）。");
      }
      await extractZip(archive, staging);
    } else {
      extractTarGz(archive, staging);
    }
    if (platform === "win32" && spec.variant === "vulkan") {
      pruneUnusedFilesRecursive(staging, UNUSED_WINDOWS_VULKAN_FILES);
    }
    fs.rmSync(target, { recursive: true, force: true });
    fs.mkdirSync(path.dirname(target), { recursive: true });
    await renameWithRetry(staging, target);
    fs.rmSync(archive, { force: true });

    const installedExe = findFileRecursive(target, binaryName(platform));
    if (!installedExe) {
      throw new Error(`CrispASR（${spec.variant}）解压后没有找到 ${binaryName(platform)}。`);
    }
    if (platform !== "win32") {
      fs.chmodSync(installedExe, 0o755);
    }
  }
  diagnosticsCache.clear();
  return findCrispAsrBinaries(dataDir, platform);
}

async function downloadCrispAsrModel({ dataDir, modelId, onProgress, isCancelled, log, download = downloadVerifiedFile }) {
  const model = getCrispAsrModel(modelId);
  if (!model) {
    throw new Error(`未知的 Cohere ASR 模型：${modelId}`);
  }
  const destPath = modelFilePath(dataDir, model);
  if (isModelFileComplete(destPath, model)) {
    return destPath;
  }
  log?.(`下载语音模型 ${model.label}（${formatDownloadSize(model.bytes)}）……`);
  return download({
    urls: modelDownloadUrls(model),
    destPath,
    bytes: model.bytes,
    sha256: model.sha256,
    onProgress,
    isCancelled,
    log
  });
}

function deleteCrispAsrModel({ dataDir, modelId }) {
  const model = getCrispAsrModel(modelId);
  if (!model) {
    throw new Error(`未知的 Cohere ASR 模型：${modelId}`);
  }
  const file = modelFilePath(dataDir, model);
  fs.rmSync(file, { force: true });
  fs.rmSync(`${file}.part`, { force: true });
}

// ---- Hardware / device probing ---------------------------------------------

function parseCrispAsrDiagnostics(output) {
  const text = String(output || "");
  const devices = [];
  const vulkanRegex = /ggml_vulkan:\s*(\d+)\s*=\s*([^|\r\n]+?)(?:\s*\|\s*([^\r\n]*))?$/gim;
  let match;
  while ((match = vulkanRegex.exec(text)) !== null) {
    const index = Number(match[1]);
    const name = String(match[2] || "").trim();
    const attrs = String(match[3] || "");
    const umaMatch = attrs.match(/\buma:\s*([01])/i);
    const uma = umaMatch ? umaMatch[1] === "1" : /intel|radeon\(tm\)\s*graphics|vega|iris|uhd|hd graphics/i.test(name);
    devices.push({
      backend: "vulkan",
      index,
      name,
      uma
    });
  }
  if (devices.length === 0) {
    const metalDescMatch = text.match(/\[\d+\]\s+gpu\s+name=MTL\d+\s+desc=([^\r\n]+?)(?:\s+mem=|\s+id=|$)/i);
    if (metalDescMatch) {
      devices.push({
        backend: "metal",
        index: 0,
        name: String(metalDescMatch[1] || "").trim() || "Apple Metal GPU",
        uma: true
      });
    } else if (/ggml_metal|metal\s+device|apple\s+m\d/i.test(text)) {
      devices.push({
        backend: "metal",
        index: 0,
        name: "Apple Metal GPU",
        uma: true
      });
    }
  }
  return devices;
}

function chooseBestVulkanDevice(devices) {
  if (!Array.isArray(devices) || devices.length === 0) {
    return null;
  }
  const vulkanDevices = devices.filter((d) => d.backend === "vulkan" && Number.isInteger(d.index));
  if (vulkanDevices.length === 0) {
    return null;
  }
  return vulkanDevices.find((d) => d.uma === false) || vulkanDevices[0];
}

function diagnosticsKey(binaryPath) {
  try {
    const stat = fs.statSync(binaryPath);
    return `${binaryPath}:${stat.size}:${stat.mtimeMs}`;
  } catch {
    return "";
  }
}

function diagnosticsOptions(binaryPath) {
  return { cwd: path.dirname(binaryPath), encoding: "utf8", windowsHide: true, timeout: 15000 };
}

// A cold Vulkan probe can take longer than the renderer's settings timeout.
// Share overlapping refreshes without blocking other local HTTP requests.
async function refreshCrispAsrDevices(binaryPath, { execFile = childProcess.execFile } = {}) {
  const key = diagnosticsKey(binaryPath);
  if (!key) return [];
  if (pendingDiagnostics.has(key)) return pendingDiagnostics.get(key);
  const pending = new Promise((resolve, reject) => {
    execFile(binaryPath, ["--diagnostics"], diagnosticsOptions(binaryPath), (error, stdout, stderr) => {
      if (error) return reject(error);
      resolve(parseCrispAsrDiagnostics(`${stdout || ""}\n${stderr || ""}`));
    });
  }).then(devices => {
    if (diagnosticsKey(binaryPath) === key) diagnosticsCache.set(key, devices);
    return devices;
  }).catch(() => {
    diagnosticsCache.delete(key);
    return [];
  }).finally(() => pendingDiagnostics.delete(key));
  pendingDiagnostics.set(key, pending);
  return pending;
}

function probeCrispAsrDevices(binaryPath, { spawnSync = childProcess.spawnSync, refresh = false } = {}) {
  const cacheKey = diagnosticsKey(binaryPath);
  if (!cacheKey) return [];
  if (refresh) diagnosticsCache.delete(cacheKey);
  if (diagnosticsCache.has(cacheKey)) {
    return diagnosticsCache.get(cacheKey);
  }
  try {
    const result = spawnSync(binaryPath, ["--diagnostics"], diagnosticsOptions(binaryPath));
    const combined = `${result.stdout || ""}\n${result.stderr || ""}`;
    const devices = parseCrispAsrDiagnostics(combined);
    diagnosticsCache.set(cacheKey, devices);
    return devices;
  } catch {
    return [];
  }
}

function runtimeStatus(dataDir, { probe = true, platform = process.platform, arch = process.arch, probeDevices = probeCrispAsrDevices } = {}) {
  const specs = getCrispAsrAssetSpecs(platform, arch);
  const binaries = findCrispAsrBinaries(dataDir, platform);
  const missingSpecs = specs.filter((spec) => !binaries[spec.variant]);
  const probeBin = platform === "win32" ? binaries.vulkan : binaries.default;
  // On macOS, `crispasr --diagnostics` compiles all 37 Metal shader libraries
  // on first run (~25-30 s), which would block the server event loop and time
  // out during status polling. Apple Silicon always runs on Metal (falling back
  // to CPU at transcribe time), so report Metal directly without probing.
  const devices =
    platform === "darwin"
      ? binaries.default
        ? [{ backend: "metal", index: 0, name: arch === "arm64" ? "Apple Silicon Metal GPU" : "Apple Metal GPU", uma: true }]
        : []
      : probe && probeBin
        ? probeDevices(probeBin)
        : [];
  const bestVulkan = chooseBestVulkanDevice(devices);
  return {
    supported: specs.length > 0,
    installed: Boolean(binaries.primary),
    allVariantsInstalled: specs.length > 0 && missingSpecs.length === 0,
    hasVulkan: Boolean(binaries.vulkan),
    hasCpu: Boolean(binaries.cpu),
    version: CRISPASR_VERSION,
    binaries,
    devices,
    preferredBackend:
      platform === "darwin"
        ? "metal"
        : bestVulkan && binaries.vulkan
          ? `vulkan:${bestVulkan.index}`
          : "cpu",
    downloadBytes: specs.reduce((sum, spec) => sum + spec.bytes, 0),
    missingDownloadBytes: missingSpecs.reduce((sum, spec) => sum + spec.bytes, 0)
  };
}

function listCrispAsrModels(dataDir, { devices = null } = {}) {
  const recommendedId = recommendedCrispAsrModelId({ devices });
  return COHERE_GGUF_MODELS.map((model) => {
    const file = modelFilePath(dataDir, model);
    const partial = `${file}.part`;
    return {
      id: model.id,
      label: model.label,
      description: model.description,
      memoryHint: model.memoryHint,
      bytes: model.bytes,
      memoryGb: model.memoryGb,
      recommended: model.id === recommendedId,
      downloaded: isModelFileComplete(file, model),
      partialBytes: fs.existsSync(partial) ? fs.statSync(partial).size : 0
    };
  });
}

// ---- Windows ASCII path safety ---------------------------------------------

function hasNonAscii(value) {
  return /[^\x00-\x7F]/.test(String(value || ""));
}

function getAsciiTempRoot() {
  const candidates = [
    os.tmpdir(),
    process.platform === "win32" ? path.join(process.env.SystemRoot || "C:\\Windows", "Temp") : "/tmp",
    process.platform === "win32" ? path.join(path.parse(os.tmpdir()).root || "C:\\", "Temp") : "/tmp"
  ];
  for (const dir of candidates) {
    if (!dir || hasNonAscii(dir)) {
      continue;
    }
    try {
      fs.mkdirSync(dir, { recursive: true });
      fs.accessSync(dir, fs.constants.W_OK);
      return dir;
    } catch {}
  }
  return os.tmpdir();
}

function createAsciiWorkDir(prefix = "crispasr-") {
  return fs.mkdtempSync(path.join(getAsciiTempRoot(), prefix));
}

function resolveWindowsShortPath(filePath) {
  if (process.platform !== "win32") {
    return "";
  }
  try {
    const result = childProcess.spawnSync(
      "cmd.exe",
      ["/d", "/c", `for %I in ("${filePath.replace(/"/g, "")}") do @echo %~sI`],
      { encoding: "utf8", windowsHide: true, timeout: 5000 }
    );
    const candidate = String(result.stdout || "").trim().split(/\r?\n/)[0]?.trim() || "";
    if (candidate && !hasNonAscii(candidate) && fs.existsSync(candidate)) {
      return candidate;
    }
  } catch {}
  return "";
}

function prepareAsciiPath(filePath, workDir, aliasName, { platform = process.platform, log } = {}) {
  if (platform !== "win32" || !hasNonAscii(filePath)) {
    return filePath;
  }
  const aliasPath = path.join(workDir, aliasName);
  try {
    fs.linkSync(filePath, aliasPath);
    return aliasPath;
  } catch {}
  const shortPath = resolveWindowsShortPath(filePath);
  if (shortPath) {
    return shortPath;
  }
  log?.(`路径包含非 ASCII 字符且无法创建硬链接，临时复制到 ASCII 工作目录：${aliasName}`);
  fs.copyFileSync(filePath, aliasPath);
  return aliasPath;
}

// ---- Pure-Node 16 kHz PCM abutting natural-pause windowing -----------------

function parseWavPcmHeader(fd) {
  const head = Buffer.alloc(64 * 1024);
  const bytesRead = fs.readSync(fd, head, 0, head.length, 0);
  if (bytesRead < 44 || head.toString("ascii", 0, 4) !== "RIFF" || head.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("Unsupported WAV header");
  }
  let offset = 12;
  let audioFormat = 1;
  let sampleRate = 16000;
  let channels = 1;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;
  while (offset + 8 <= bytesRead) {
    const chunkId = head.toString("ascii", offset, offset + 4);
    const chunkSize = head.readUInt32LE(offset + 4);
    if (chunkId === "fmt " && offset + 24 <= bytesRead) {
      audioFormat = head.readUInt16LE(offset + 8);
      channels = head.readUInt16LE(offset + 10);
      sampleRate = head.readUInt32LE(offset + 12);
      bitsPerSample = head.readUInt16LE(offset + 22);
    } else if (chunkId === "data") {
      dataOffset = offset + 8;
      dataSize = chunkSize;
      break;
    }
    offset += 8 + chunkSize + (chunkSize % 2);
  }
  if (dataOffset < 0 || audioFormat !== 1 || bitsPerSample !== 16 || sampleRate <= 0 || channels <= 0) {
    throw new Error(`Unsupported WAV format (fmt=${audioFormat}, bits=${bitsPerSample}, sr=${sampleRate}, ch=${channels})`);
  }
  return { sampleRate, channels, bitsPerSample, dataOffset, dataSize };
}

function buildAbuttingCrispVadJson(wavPath, options = {}) {
  const minWindowS = options.minWindowS ?? 14;
  const maxWindowS = options.maxWindowS ?? 28;
  const deadSilenceRms = options.deadSilenceRms ?? 0.0018;
  const frameMs = 50;

  const fd = fs.openSync(wavPath, "r");
  let header;
  const frameRms = [];
  let totalSamples = 0;
  try {
    header = parseWavPcmHeader(fd);
    const bytesPerSampleFrame = header.channels * 2;
    const fileSize = fs.fstatSync(fd).size;
    const remainingFileBytes = Math.max(0, fileSize - header.dataOffset);
    const actualDataBytes =
      header.dataSize === 0 || header.dataSize === 0xffffffff
        ? remainingFileBytes
        : Math.min(header.dataSize, remainingFileBytes);
    totalSamples = Math.floor(actualDataBytes / bytesPerSampleFrame);

    const samplesPerEnergyFrame = Math.max(1, Math.round((header.sampleRate * frameMs) / 1000));
    const chunkFrames = 200; // 10 seconds per read
    const buf = Buffer.alloc(chunkFrames * samplesPerEnergyFrame * bytesPerSampleFrame);
    let pos = header.dataOffset;
    const endPos = header.dataOffset + actualDataBytes;

    while (pos < endPos) {
      const toRead = Math.min(buf.length, endPos - pos);
      const n = fs.readSync(fd, buf, 0, toRead, pos);
      if (n <= 0) {
        break;
      }
      pos += n;
      const samplesRead = Math.floor(n / bytesPerSampleFrame);
      for (let s = 0; s < samplesRead; s += samplesPerEnergyFrame) {
        const endS = Math.min(samplesRead, s + samplesPerEnergyFrame);
        let sumSq = 0;
        let count = 0;
        for (let i = s; i < endS; i += 1) {
          let val = 0;
          for (let ch = 0; ch < header.channels; ch += 1) {
            val += buf.readInt16LE((i * header.channels + ch) * 2) / 32768.0;
          }
          val /= header.channels;
          sumSq += val * val;
          count += 1;
        }
        frameRms.push(count > 0 ? Math.sqrt(sumSq / count) : 0);
      }
    }
  } finally {
    fs.closeSync(fd);
  }

  const framesPerSec = 1000 / frameMs;
  const minFrames = Math.round(minWindowS * framesPerSec);
  const maxFrames = Math.round(maxWindowS * framesPerSec);
  const valleyRadius = 2; // 250ms smoothing window (5 frames)

  const slices = [];
  let cursor = 0;
  while (cursor < frameRms.length) {
    let endFrame;
    if (frameRms.length - cursor <= maxFrames) {
      endFrame = frameRms.length;
    } else {
      let bestFrame = cursor + maxFrames;
      let bestScore = Infinity;
      const searchStart = Math.min(frameRms.length - 1, cursor + minFrames);
      const searchEnd = Math.min(frameRms.length - 1, cursor + maxFrames);
      for (let f = searchStart; f <= searchEnd; f += 1) {
        let sum = 0;
        let cnt = 0;
        for (let k = Math.max(cursor, f - valleyRadius); k <= Math.min(frameRms.length - 1, f + valleyRadius); k += 1) {
          sum += frameRms[k];
          cnt += 1;
        }
        const avg = sum / Math.max(1, cnt);
        const target = cursor + Math.round(24 * framesPerSec);
        const tieBias = Math.abs(f - target) * 1e-6;
        if (avg + tieBias < bestScore) {
          bestScore = avg + tieBias;
          bestFrame = f;
        }
      }
      endFrame = Math.max(cursor + minFrames, bestFrame);
    }

    let maxRms = 0;
    for (let f = cursor; f < endFrame; f += 1) {
      if (frameRms[f] > maxRms) {
        maxRms = frameRms[f];
      }
    }
    const startSample = Math.round((cursor * frameMs * header.sampleRate) / 1000);
    const endSample = Math.min(totalSamples, Math.round((endFrame * frameMs * header.sampleRate) / 1000));
    if (maxRms >= deadSilenceRms && endSample > startSample) {
      slices.push({
        start: startSample,
        end: endSample,
        t0_cs: Math.round((startSample * 100) / header.sampleRate),
        t1_cs: Math.round((endSample * 100) / header.sampleRate)
      });
    }
    cursor = endFrame;
  }

  return {
    crispasr_vad: {
      version: 1,
      kind: "chunks",
      sample_rate: header.sampleRate,
      chunk_cs: Math.round(maxWindowS * 100),
      num_slices: slices.length,
      slices
    },
    durationSec: header.sampleRate > 0 ? totalSamples / header.sampleRate : 0
  };
}

// ---- Text-conserving reconciler, drift clamper & lexical sentence builder ---

const TERMINAL_PUNCT_RE = /[。！？!?…]+$/;
const CLAUSE_PUNCT_RE = /[、，,;：:]+$/;
const PURE_PUNCT_RE = /^[\s。、！？!?.,，；;：:…「」『』（）()\[\]"'“”‘’\-—–~〜・]+$/;
const LEADING_DEBRIS_RE = /^[\s。、！？!?.,，；;：:・]+/;
const STANDALONE_INTERJECTION_RE =
  /^(?:はい|いいえ|いえ|ええ|うん|あっ|えっ|え|どうぞ|おい|ね|ああ|はあ|はぁ|ふっ|フッ|さあ|嗯|啊|哦|唉|喂|好|是)[。！？!?…、ー]*$/;
const NON_STARTER_JA_RE =
  /^(?:[ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮー]+|っ[\u3041-\u3096]+|て|で|た|だ|な|に|の|を|は|が|も|と|へ|や|よ|ね|ぞ|さ|か|わ|ば|から|まで|けど|けれど|ので|のに|です|ます|ました|ません|でした|んだ|んです|んだよ|てる|ている|ちゃう|ちゃった|しまう|しまった|られる|させる|ない|なかった|そう|よう|らしい|みたい|さん|くん|ちゃん|様|先生|氏)[。、！？!?…]*$/;

function hasSegmentBoundaryAt(segmenter, text, offset) {
  if (offset <= 0 || offset >= text.length) {
    return true;
  }
  for (const seg of segmenter.segment(text)) {
    if (seg.index === offset) {
      return true;
    }
    if (seg.index > offset) {
      return false;
    }
  }
  return false;
}

// Mirror of clampLeadingTokenDrift: when CTC skips a missing Kanji right after
// a long silence (>= 1.2s), it can drag a trailing kana suffix (e.g. も from
// どうも) forward across the silence onto the missing Kanji's frames. Pull it
// back onto the preceding word only when ICU word segmentation confirms it
// belongs to the previous word (or is a non-starter directly before a dropped
// Kanji) and does NOT fuse with the following utterance (e.g. で+も -> でも).
function clampTrailingTokenDriftInPlace(units, isCjk) {
  if (!isCjk || units.length < 3) {
    return;
  }
  const hasKana = units.some((u) => /[\u3040-\u30ff]/.test(String(u.text || "")));
  if (!hasKana) {
    return;
  }
  const segmenter = new Intl.Segmenter("ja-JP", { granularity: "word" });
  for (let i = 1; i < units.length - 1; i += 1) {
    const prev = units[i - 1];
    const cur = units[i];
    const next = units[i + 1];
    if (cur.synthetic) {
      continue;
    }
    const gapBefore = cur.start - prev.end;
    const gapAfter = next.start - cur.end;
    if (gapBefore < 1.2 || gapAfter > 0.12) {
      continue;
    }
    const prevText = String(prev.text || "").trim();
    const curText = String(cur.text || "").trim();
    if (!prevText || !curText || TERMINAL_PUNCT_RE.test(prevText) || CLAUSE_PUNCT_RE.test(prevText)) {
      continue;
    }
    const compactLen = curText.replace(/[\s。、！？!?.,…]/g, "").length;
    if (
      compactLen === 0 ||
      compactLen > 2 ||
      TERMINAL_PUNCT_RE.test(curText) ||
      STANDALONE_INTERJECTION_RE.test(curText)
    ) {
      continue;
    }
    // Collect short contiguous context on both sides of the silence.
    let prevCtx = prevText;
    for (let k = i - 2; k >= 0 && prevCtx.length < 6; k -= 1) {
      if (units[k + 1].start - units[k].end >= 0.30 || TERMINAL_PUNCT_RE.test(String(units[k].text || "").trim())) {
        break;
      }
      prevCtx = String(units[k].text || "").trim() + prevCtx;
    }
    let nextCtx = String(next.text || "").trim();
    for (let k = i + 2; k < units.length && nextCtx.length < 6; k += 1) {
      if (units[k].start - units[k - 1].end >= 0.30) {
        break;
      }
      nextCtx += String(units[k].text || "").trim();
    }
    if (!nextCtx) {
      continue;
    }
    const mergesWithPrev = !hasSegmentBoundaryAt(segmenter, prevCtx + curText, prevCtx.length);
    const nonStarterBeforeDroppedKanji = Boolean(next.synthetic) && NON_STARTER_JA_RE.test(curText);
    const mergesWithNext = !hasSegmentBoundaryAt(segmenter, curText + nextCtx, curText.length);
    if ((!mergesWithPrev && !nonStarterBeforeDroppedKanji) || mergesWithNext) {
      continue;
    }
    const vacatedStart = cur.start;
    const vacatedEnd = cur.end;
    const origDur = Math.max(0.08, Math.min(0.24, vacatedEnd - vacatedStart));
    cur.start = Number(prev.end.toFixed(3));
    cur.end = Number(Math.min(vacatedStart, prev.end + origDur).toFixed(3));
    if (cur.end <= cur.start) {
      cur.end = Number((cur.start + 0.04).toFixed(3));
    }
    // If a zero-width synthetic missing-Kanji token sat right behind cur, hand
    // it the vacated acoustic span that cur had stolen.
    if (next.synthetic && next.end <= next.start && vacatedEnd > vacatedStart) {
      next.start = vacatedStart;
      next.end = vacatedEnd;
    }
  }
}

function inferLanguageFromText(text) {
  const sample = String(text || "");
  const kanaCount = (sample.match(/[\u3040-\u30ff]/g) || []).length;
  const hangulCount = (sample.match(/[\uac00-\ud7af]/g) || []).length;
  const hanCount = (sample.match(/[\u3400-\u4dbf\u4e00-\u9fff]/g) || []).length;
  const arabicCount = (sample.match(/[\u0600-\u06ff]/g) || []).length;
  const greekCount = (sample.match(/[\u0370-\u03ff]/g) || []).length;
  if (kanaCount >= 2 || (kanaCount > 0 && kanaCount >= hanCount * 0.05)) {
    return "ja";
  }
  if (hangulCount >= 2) {
    return "ko";
  }
  if (hanCount >= 2) {
    return "zh";
  }
  if (arabicCount >= 4) {
    return "ar";
  }
  if (greekCount >= 4) {
    return "el";
  }
  return "en";
}

function collapseRepetitionLoops(text) {
  // 1) Structural 1-4 char motif loop (>= 8 repeats -> keep 2)
  let out = String(text || "").replace(/([^\s]{1,4}?)\1{7,}/g, (_match, unit) => {
    if (PURE_PUNCT_RE.test(unit)) {
      return unit;
    }
    return unit + unit;
  });
  // 2) Structural longer phrase loop (5-48 chars repeated >= 3 times -> keep 2;
  //    preserves legitimate double emphasis while collapsing greedy loops).
  out = out.replace(/([^\r\n]{5,48}?)\1{2,}/g, (_match, unit) => {
    if (PURE_PUNCT_RE.test(unit)) {
      return unit;
    }
    return unit + unit;
  });
  // 3) Structural stuttering clause-tail collapse: after an autoregressive loop
  //    starts, decoders often decay into oscillating fragments sharing the same
  //    2-char stem (e.g. "無実の。無実の青年の。無実の。無実の。...").
  const clauses = [...out.matchAll(/[^。！？!?、，,\r\n]+[。！？!?、，,]*/g)];
  if (clauses.length < 4) {
    return out;
  }
  const cores = clauses.map(match => match[0].replace(/[\s。！？!?、，,.,…・]+/g, ""));
  let kept = "";
  let from = 0;
  for (let i = 0; i < cores.length;) {
    const stem = cores[i].slice(0, 2);
    let j = i + 1;
    while (stem.length === 2 && cores[i].length <= 16 && j < cores.length && cores[j].startsWith(stem) &&
      cores[j].length <= 16 && clauses[j].index === clauses[j - 1].index + clauses[j - 1][0].length) {
      j += 1;
    }
    if (j - i >= 4) {
      // A shared stem is common in real lists. Only suppress repeated cores
      // and their truncated prefixes inside a demonstrable decoder loop.
      const counts = new Map();
      for (const core of cores.slice(i, j)) counts.set(core, (counts.get(core) || 0) + 1);
      const repeated = [...counts.keys()].filter(core => counts.get(core) >= 2);
      const dominant = repeated.find(core => counts.get(core) >= 3 ||
        [...counts.keys()].every(other => core.startsWith(other)));
      if (dominant && cores.slice(Math.max(0, i - 8), i).filter(core => core === dominant).length >= 2 &&
          [...counts.keys()].every(core => dominant.startsWith(core))) {
        // The full phrase already appeared twice just before these fragments.
        // Keep only the onset of the stutter, as in the original loop repair.
        kept += out.slice(from, clauses[i + 1].index);
        from = clauses[j - 1].index + clauses[j - 1][0].length;
      } else if (dominant) {
        const seen = new Set();
        for (let k = i; k < j; k++) {
          if (seen.has(cores[k]) || (cores[k] !== dominant && dominant.startsWith(cores[k]))) {
            kept += out.slice(from, clauses[k].index);
            from = clauses[k].index + clauses[k][0].length;
          }
          seen.add(cores[k]);
        }
      }
    }
    i = j;
  }
  return kept + out.slice(from);
}

function buildProportionalFallbackUnits(cleanText, isCjk, segStart, segEnd) {
  const safeStart = Math.max(0, Number.isFinite(segStart) ? segStart : 0);
  const rawSpan = Math.max(0.08, (Number.isFinite(segEnd) ? segEnd : safeStart + 0.5) - safeStart);
  let pieces = [];
  if (isCjk) {
    const segmenter = new Intl.Segmenter("ja-JP", { granularity: "word" });
    for (const seg of segmenter.segment(cleanText)) {
      const part = seg.segment;
      if (!part) {
        continue;
      }
      if (pieces.length > 0 && PURE_PUNCT_RE.test(part)) {
        pieces[pieces.length - 1] += part;
      } else {
        pieces.push(part);
      }
    }
  } else {
    pieces = cleanText.split(/\s+/).filter(Boolean);
  }
  if (pieces.length === 0) {
    pieces = [cleanText];
  }
  const compactLen = cleanText.replace(/\s+/g, "").length;
  const maxReasonableDur = Math.max(2.5, compactLen * (isCjk ? 0.45 : 0.16));
  // When CTC alignment failed because a short interjection/laughter looped across
  // a 20s slice, clamp the collapsed stub instead of holding it on screen for 20s.
  const effectiveSpan =
    pieces.length <= 2 && compactLen <= 8 && rawSpan > maxReasonableDur
      ? Math.min(rawSpan, maxReasonableDur)
      : rawSpan;
  const weights = pieces.map((p) => Math.max(1, p.replace(/\s+/g, "").length));
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  let cursor = safeStart;
  const units = pieces.map((text, idx) => {
    const dur = (effectiveSpan * weights[idx]) / totalWeight;
    const start = cursor;
    const end = idx === pieces.length - 1 ? safeStart + effectiveSpan : start + dur;
    cursor = end;
    return { text, start, end };
  });
  return normalizePositiveUnitTimes(units);
}

function normalizePositiveUnitTimes(units) {
  const out = units.map((u) => ({
    text: String(u.text || ""),
    start: Number(u.start),
    end: Number(u.end)
  }));
  for (let i = 0; i < out.length; i += 1) {
    if (i > 0 && out[i].start < out[i - 1].start) {
      out[i].start = out[i - 1].start;
    }
    if (out[i].end <= out[i].start) {
      const nextStart = i + 1 < out.length ? out[i + 1].start : out[i].start + 0.08;
      const bump = Math.min(0.08, Math.max(0.01, nextStart - out[i].start));
      out[i].end = Number((out[i].start + bump).toFixed(3));
    }
    out[i].start = Number(out[i].start.toFixed(3));
    out[i].end = Number(out[i].end.toFixed(3));
  }
  return out;
}

function reconcileSegmentWords(rawText, rawWords, isCjk, fallbackOffsets = null) {
  const cleanText = collapseRepetitionLoops(String(rawText || "").trim());
  if (!cleanText) {
    return [];
  }
  const words = (Array.isArray(rawWords) ? rawWords : [])
    .map((w) => ({
      text: String(w.text || ""),
      start: Number(w.offsets ? w.offsets.from / 1000 : w.start),
      end: Number(w.offsets ? w.offsets.to / 1000 : w.end)
    }))
    .filter((w) => w.text && Number.isFinite(w.start) && Number.isFinite(w.end));

  if (words.length === 0) {
    const segStart = Number(fallbackOffsets ? fallbackOffsets.from / 1000 : 0);
    const segEnd = Number(fallbackOffsets ? fallbackOffsets.to / 1000 : segStart + 0.5);
    if (!Number.isFinite(segStart) || !Number.isFinite(segEnd)) {
      return [];
    }
    return buildProportionalFallbackUnits(cleanText, isCjk, segStart, segEnd);
  }

  const out = [];
  let pos = 0;
  const textLen = cleanText.length;

  for (let i = 0; i < words.length; i += 1) {
    const w = words[i];
    const needle = w.text;
    const searchLimit = Math.min(textLen, pos + Math.max(24, needle.length * 4));
    const slice = cleanText.slice(pos, searchLimit);
    let relIdx = slice.indexOf(needle);
    if (relIdx === -1 && needle.trim()) {
      relIdx = slice.toLowerCase().indexOf(needle.trim().toLowerCase());
    }
    if (relIdx === -1) {
      // Token belongs to collapsed repetition loop or normalization mismatch
      continue;
    }
    const found = pos + relIdx;
    const gapText = cleanText.slice(pos, found);
    pos = found + needle.length;

    if (gapText) {
      if (PURE_PUNCT_RE.test(gapText)) {
        const trimmed = isCjk ? gapText.trim() : gapText.replace(/^\s+/, "").replace(/\s+$/, "");
        if (trimmed && out.length > 0) {
          out[out.length - 1].text += trimmed;
        } else if (trimmed) {
          out.push({ text: trimmed, start: w.start, end: Math.max(w.start + 0.04, w.end) });
        }
      } else {
        // Gap contains Kanji / Hanzi dropped by the 1,299-char CTC alignment vocab
        const leadPunctMatch = gapText.match(/^[\s。、！？!?.,，；;：:…「」『』（）()]+/);
        let remain = gapText;
        if (leadPunctMatch && out.length > 0) {
          const lp = leadPunctMatch[0].trim();
          if (lp) {
            out[out.length - 1].text += lp;
          }
          remain = gapText.slice(leadPunctMatch[0].length);
        }
        const trimmedRemain = remain.trim();
        if (trimmedRemain) {
          const prev = out.length > 0 ? out[out.length - 1] : null;
          let gStart = prev ? prev.end : Math.max(0, w.start - 0.08);
          let gEnd = w.start;
          if (gEnd - gStart > 0.6) {
            gStart = Math.max(prev ? prev.end : 0, w.start - 0.08);
            gEnd = w.start;
          }
          if (gEnd <= gStart) {
            gStart = prev ? prev.end : w.start;
            gEnd = gStart;
          }
          out.push({ text: trimmedRemain, start: gStart, end: gEnd, synthetic: true });
        }
      }
    }

    out.push({ text: needle, start: w.start, end: Math.max(w.start, w.end) });
  }

  if (pos < textLen && out.length > 0) {
    const tail = cleanText.slice(pos).trim();
    if (tail) {
      out[out.length - 1].text += tail;
    }
  } else if (out.length === 0) {
    // All words failed to match (heavy normalization difference): keep whole text cleanly
    const first = words[0];
    const last = words[words.length - 1];
    return normalizePositiveUnitTimes([{ text: cleanText, start: first.start, end: Math.max(first.start + 0.08, last.end) }]);
  }

  // Pull back trailing kana suffixes dragged forward across a >= 1.2s silence
  // before zero-width synthetic missing-Kanji tokens merge into neighbors.
  clampTrailingTokenDriftInPlace(out, isCjk);

  // Merge zero-width synthetic missing-Kanji tokens cleanly into their immediate neighbor
  for (let i = 0; i < out.length; i += 1) {
    if (out[i].synthetic && out[i].end <= out[i].start) {
      if (i > 0 && out[i].start - out[i - 1].end < 0.05) {
        out[i - 1].text += out[i].text;
        out.splice(i, 1);
        i -= 1;
      } else if (i + 1 < out.length) {
        out[i + 1].text = out[i].text + out[i + 1].text;
        out.splice(i, 1);
        i -= 1;
      } else {
        out[i].end = out[i].start + 0.08;
      }
    }
  }

  return normalizePositiveUnitTimes(out);
}

function clampLeadingTokenDrift(units, isCjk) {
  if (!isCjk || units.length < 2) {
    return units;
  }
  const result = units.map((u) => ({ ...u }));
  for (let i = 0; i < result.length - 1; i += 1) {
    const cur = result[i];
    const next = result[i + 1];
    const prev = i > 0 ? result[i - 1] : null;
    const gapAfter = next.start - cur.end;
    const gapBefore = prev ? cur.start - prev.end : 999;
    const curText = cur.text.trim();
    const compactLen = curText.replace(/[\s。、！？!?.,…]/g, "").length;
    if (
      compactLen > 0 &&
      compactLen <= 2 &&
      !TERMINAL_PUNCT_RE.test(curText) &&
      !STANDALONE_INTERJECTION_RE.test(curText) &&
      gapAfter >= 1.2 &&
      (gapBefore >= 1.0 || (prev && TERMINAL_PUNCT_RE.test(prev.text.trim())))
    ) {
      const origDur = Math.max(0.08, Math.min(0.24, cur.end - cur.start));
      cur.end = Number(next.start.toFixed(3));
      cur.start = Number(Math.max(prev ? prev.end : 0, next.start - origDur).toFixed(3));
      if (cur.end <= cur.start) {
        cur.end = Number((cur.start + 0.04).toFixed(3));
      }
    }
  }
  return result;
}

function aggregateLexicalUnits(units, lang) {
  if (units.length === 0) {
    return [];
  }
  const isCjk = lang === "ja" || lang === "zh";
  if (!isCjk) {
    const merged = [];
    for (const u of units) {
      if (merged.length > 0 && PURE_PUNCT_RE.test(u.text)) {
        merged[merged.length - 1].text += u.text;
        merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, u.end);
      } else {
        merged.push({ ...u });
      }
    }
    return normalizePositiveUnitTimes(merged);
  }

  const segmenter = new Intl.Segmenter(lang === "zh" ? "zh-CN" : "ja-JP", { granularity: "word" });

  // Split into pause-free runs first (gap >= 0.30s or terminal punctuation breaks a run),
  // except keep a brief mid-word okurigana pause (< 0.60s) together when ICU
  // word segmentation fuses the two pieces into one lexical word (e.g. 行 + い、).
  const runs = [];
  let curRun = [];
  for (const u of units) {
    if (curRun.length > 0) {
      const prev = curRun[curRun.length - 1];
      const prevTrim = prev.text.trim();
      const gap = u.start - prev.end;
      const terminal = TERMINAL_PUNCT_RE.test(prevTrim);
      let shouldBreakRun = terminal || gap >= 0.30;
      if (
        !terminal &&
        gap >= 0.30 &&
        gap < 0.60 &&
        lang === "ja" &&
        !CLAUSE_PUNCT_RE.test(prevTrim) &&
        !hasSegmentBoundaryAt(segmenter, prevTrim + u.text.trim(), prevTrim.length)
      ) {
        shouldBreakRun = false;
      }
      if (shouldBreakRun) {
        runs.push(curRun);
        curRun = [];
      }
    }
    curRun.push(u);
  }
  if (curRun.length > 0) {
    runs.push(curRun);
  }

  const lexical = [];
  for (const run of runs) {
    let full = "";
    for (let i = 0; i < run.length; i += 1) {
      full += run[i].text;
    }

    const wordEnds = new Set();
    for (const seg of segmenter.segment(full)) {
      wordEnds.add(seg.index + seg.segment.length);
    }

    let buf = [];
    let charCursor = 0;
    for (let i = 0; i < run.length; i += 1) {
      const u = run[i];
      const uStartChar = charCursor;
      charCursor += u.text.length;

      if (buf.length > 0) {
        const prev = buf[buf.length - 1];
        const atLexicalBoundary = wordEnds.has(uStartChar);
        const prevEndsPunct = TERMINAL_PUNCT_RE.test(prev.text) || CLAUSE_PUNCT_RE.test(prev.text);
        const curIsPunct = PURE_PUNCT_RE.test(u.text);
        if (!curIsPunct && (prevEndsPunct || atLexicalBoundary)) {
          lexical.push({
            text: buf.map((x) => x.text).join(""),
            start: buf[0].start,
            end: buf[buf.length - 1].end
          });
          buf = [];
        }
      }
      buf.push(u);
    }
    if (buf.length > 0) {
      lexical.push({
        text: buf.map((x) => x.text).join(""),
        start: buf[0].start,
        end: buf[buf.length - 1].end
      });
    }
  }

  // Keep Japanese particles/auxiliaries attached to preceding lexical word when spoken together
  const cohesive = [];
  for (const w of lexical) {
    if (
      cohesive.length > 0 &&
      !TERMINAL_PUNCT_RE.test(cohesive[cohesive.length - 1].text) &&
      !CLAUSE_PUNCT_RE.test(cohesive[cohesive.length - 1].text) &&
      w.start - cohesive[cohesive.length - 1].end < 0.08 &&
      (PURE_PUNCT_RE.test(w.text) || (lang === "ja" && NON_STARTER_JA_RE.test(w.text)))
    ) {
      cohesive[cohesive.length - 1].text += w.text;
      cohesive[cohesive.length - 1].end = Math.max(cohesive[cohesive.length - 1].end, w.end);
    } else {
      cohesive.push({ ...w });
    }
  }
  return normalizePositiveUnitTimes(cohesive);
}

function measureWidth(text, isCjk) {
  return isCjk ? String(text || "").replace(/\s+/g, "").length : String(text || "").trim().length;
}

function joinWordsText(words, isCjk) {
  if (!isCjk) {
    return words.map((w) => String(w.text || "").trim()).filter(Boolean).join(" ");
  }
  let out = "";
  for (const w of words) {
    const t = String(w.text || "").trim();
    if (!t) {
      continue;
    }
    if (out && /[A-Za-z0-9]$/.test(out) && /^[A-Za-z0-9]/.test(t)) {
      out += " " + t;
    } else {
      out += t;
    }
  }
  return out;
}

function findBestSplitIndex(words, isCjk, maxWidth) {
  if (words.length < 2) {
    return -1;
  }
  const totalWidth = measureWidth(joinWordsText(words, isCjk), isCjk);
  const ideal = Math.min(maxWidth * 0.75, totalWidth / 2);
  let bestIdx = -1;
  let bestScore = -Infinity;
  let leftText = "";

  for (let i = 0; i < words.length - 1; i += 1) {
    leftText = leftText ? joinWordsText([{ text: leftText }, words[i]], isCjk) : words[i].text;
    const lw = measureWidth(leftText, isCjk);
    const rw = totalWidth - lw;
    if (lw < (isCjk ? 4 : 12) || rw < (isCjk ? 3 : 8)) {
      continue;
    }

    const gap = Math.max(0, words[i + 1].start - words[i].end);
    let score = 0;
    if (TERMINAL_PUNCT_RE.test(words[i].text)) {
      score += 100;
    } else if (CLAUSE_PUNCT_RE.test(words[i].text)) {
      score += 45;
    }
    score += Math.min(60, gap * 120);
    if (lw <= maxWidth) {
      score += 20;
    }
    score -= Math.abs(lw - ideal) * 0.5;

    if (score > bestScore) {
      bestScore = score;
      bestIdx = i + 1;
    }
  }
  return bestIdx;
}

function splitOverlongGroup(words, isCjk, maxWidth, maxDurS) {
  const txt = joinWordsText(words, isCjk);
  const dur = words[words.length - 1].end - words[0].start;
  if (words.length < 2 || (measureWidth(txt, isCjk) <= maxWidth && dur <= maxDurS)) {
    return [{ start: words[0].start, end: words[words.length - 1].end, text: txt, words }];
  }
  const idx = findBestSplitIndex(words, isCjk, maxWidth);
  if (idx <= 0 || idx >= words.length) {
    return [{ start: words[0].start, end: words[words.length - 1].end, text: txt, words }];
  }
  return [
    ...splitOverlongGroup(words.slice(0, idx), isCjk, maxWidth, maxDurS),
    ...splitOverlongGroup(words.slice(idx), isCjk, maxWidth, maxDurS)
  ];
}

// Strip stray leading punctuation debris (e.g. `・はい` -> `はい`) while
// keeping opening quotes/brackets and keeping `cue.words` 100% text-synced
// with `cue.text` (required by server.js speaker-turn word matching).
function sanitizeCueWords(words, isCjk) {
  const cleaned = words.map((w) => ({ ...w }));
  while (cleaned.length > 0) {
    const stripped = cleaned[0].text.replace(LEADING_DEBRIS_RE, "");
    if (!stripped) {
      cleaned.shift();
      continue;
    }
    cleaned[0].text = stripped;
    break;
  }
  const nonEmpty = cleaned.filter((w) => String(w.text || "").trim().length > 0);
  if (nonEmpty.length === 0) {
    return null;
  }
  const text = joinWordsText(nonEmpty, isCjk);
  if (!text || PURE_PUNCT_RE.test(text)) {
    return null;
  }
  const normWords = normalizePositiveUnitTimes(nonEmpty);
  const start = normWords[0].start;
  const end = Math.max(normWords[normWords.length - 1].end, Number((start + 0.08).toFixed(3)));
  return { start, end, text, words: normWords };
}

function buildTimedSentences(units, lang) {
  const isCjk = lang === "ja" || lang === "zh";
  const maxWidth = isCjk ? 30 : 84;
  const maxDurS = 7.0;
  const lexUnits = aggregateLexicalUnits(units, lang);
  if (lexUnits.length === 0) {
    return [];
  }

  const rawGroups = [];
  let buf = [];
  for (const u of lexUnits) {
    if (buf.length > 0) {
      const prev = buf[buf.length - 1];
      const gap = Math.max(0, u.start - prev.end);
      const bufWidth = measureWidth(joinWordsText(buf, isCjk), isCjk);
      const bufDur = prev.end - buf[0].start;
      const trailingNonStarter =
        lang === "ja" &&
        !TERMINAL_PUNCT_RE.test(prev.text) &&
        !CLAUSE_PUNCT_RE.test(prev.text) &&
        NON_STARTER_JA_RE.test(u.text) &&
        !STANDALONE_INTERJECTION_RE.test(u.text);
      const shouldBreak =
        TERMINAL_PUNCT_RE.test(prev.text) ||
        gap >= 0.45 ||
        (!trailingNonStarter && gap >= 0.22 && bufWidth >= (isCjk ? 8 : 28)) ||
        (!trailingNonStarter && gap >= 0.14 && bufWidth >= (isCjk ? 18 : 54)) ||
        (CLAUSE_PUNCT_RE.test(prev.text) && bufWidth >= (isCjk ? 16 : 48)) ||
        bufDur >= maxDurS;
      if (shouldBreak) {
        rawGroups.push(buf);
        buf = [];
      }
    }
    buf.push(u);
  }
  if (buf.length > 0) {
    rawGroups.push(buf);
  }

  const cues = [];
  for (const g of rawGroups) {
    cues.push(...splitOverlongGroup(g, isCjk, maxWidth, maxDurS));
  }

  // Merge tiny unpunctuated shards (matching server.js mergeTinyXxlFragments)
  const merged = [];
  for (const c of cues) {
    const prev = merged[merged.length - 1];
    if (prev) {
      const gap = c.start - prev.end;
      const pw = measureWidth(prev.text, isCjk);
      const cw = measureWidth(c.text, isCjk);
      const reply = STANDALONE_INTERJECTION_RE.test(c.text) || STANDALONE_INTERJECTION_RE.test(prev.text);
      if (
        !TERMINAL_PUNCT_RE.test(prev.text) &&
        !reply &&
        gap <= 0.16 &&
        Math.min(pw, cw) <= (isCjk ? 4 : 10) &&
        pw + cw <= maxWidth
      ) {
        const combWords = [...prev.words, ...c.words];
        merged[merged.length - 1] = {
          start: combWords[0].start,
          end: combWords[combWords.length - 1].end,
          text: joinWordsText(combWords, isCjk),
          words: combWords
        };
        continue;
      }
    }
    merged.push(c);
  }

  const sanitized = [];
  for (const c of merged) {
    const cleanCue = sanitizeCueWords(c.words, isCjk);
    if (cleanCue) {
      sanitized.push(cleanCue);
    }
  }
  return sanitized.map((c, idx) => ({ id: idx + 1, ...c }));
}

function reconcileCrispOutput(crispJson, requestedLanguage = "") {
  const segmentsIn = Array.isArray(crispJson?.transcription) ? crispJson.transcription : [];
  const rawJoined = segmentsIn.map((s) => String(s?.text || "")).join(" ");
  const normalizedLang = normalizeCohereLanguage(requestedLanguage);
  const effectiveLang = normalizedLang || inferLanguageFromText(rawJoined);
  const isCjk = effectiveLang === "ja" || effectiveLang === "zh";

  const allUnits = [];
  for (const seg of segmentsIn) {
    const rec = reconcileSegmentWords(seg?.text, seg?.words, isCjk, seg?.offsets || null);
    allUnits.push(...clampLeadingTokenDrift(rec, isCjk));
  }
  const builtCues = buildTimedSentences(allUnits, effectiveLang);
  const flatWords = [];
  const segments = builtCues.map((cue, index) => {
    const wordStart = flatWords.length;
    for (const w of cue.words) {
      flatWords.push({ text: w.text, start: w.start, end: w.end });
    }
    const wordEnd = flatWords.length;
    return {
      id: index + 1,
      start: cue.start,
      end: cue.end,
      text: cue.text,
      wordStart,
      wordEnd,
      words: cue.words
    };
  });
  return {
    language: effectiveLang,
    segments,
    words: flatWords
  };
}

// ---- SRT formatting & atomic file write ------------------------------------

function formatSrtTimestamp(seconds) {
  const totalMs = Math.max(0, Math.round(Number(seconds || 0) * 1000));
  const hours = Math.floor(totalMs / 3600000);
  const minutes = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

function formatSegmentsAsSrt(segments) {
  return segments
    .map((seg, index) => `${index + 1}\r\n${formatSrtTimestamp(seg.start)} --> ${formatSrtTimestamp(seg.end)}\r\n${seg.text}\r\n`)
    .join("\r\n");
}

function writeFileAtomicLocal(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tempPath = `${filePath}.tmp-${process.pid}-${Date.now()}`;
  fs.writeFileSync(tempPath, content, "utf8");
  fs.renameSync(tempPath, filePath);
}

// ---- Subprocess execution --------------------------------------------------

function spawnCrispAsr({ binary, args, onLog, trackProcess, isCancelled, gpuOnly = false, spawn = childProcess.spawn, platform = process.platform }) {
  return new Promise((resolve, reject) => {
    if (isCancelled && isCancelled()) {
      const err = new Error("Task cancelled.");
      err.cancelled = true;
      reject(err);
      return;
    }
    const child = spawn(binary, args, {
      env: childEnvironment(),
      cwd: path.dirname(binary),
      windowsHide: true,
      detached: platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"]
    });
    const untrack = trackProcess?.(child);
    let stdout = "";
    let stderr = "";
    let loggedMetalCompile = false;
    // The pinned engine can exit successfully on CPU even with --gpu-backend.
    // Keep the model's initialization verdict across chunks and log truncation.
    // CPU_REPACK and cpu_blas also occur in GPU runs.
    let cpuBackend = false;
    const pending = { stdout: "", stderr: "" };
    const readLines = (lines) => {
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        if (!cpuBackend && /^cohere(?:_v2)?:\s+(?:encoder\b.*?\b)?backend[:\s]+CPU\b/i.test(trimmed)) {
          cpuBackend = true;
          if (gpuOnly) child.kill?.("SIGTERM");
        }
        if (/pipeline cache created/i.test(trimmed)) {
          if (!loggedMetalCompile) {
            loggedMetalCompile = true;
            onLog?.("Cohere CrispASR: 首次初始化 Apple Metal 加速着色器缓存（约需 20–30 秒，后续秒开）……");
          }
          continue;
        }
        if (/step-graph cache ACTIVE/i.test(trimmed)) continue;
        if (/crispasr:|ggml_vulkan:|cohere|error|warn/i.test(trimmed)) onLog?.(trimmed);
      }
    };
    const handleChunk = (chunk, isErr) => {
      const text = chunk.toString("utf8");
      if (isErr) {
        stderr += text;
        if (stderr.length > 16000) {
          stderr = stderr.slice(-16000);
        }
      } else {
        stdout += text;
        if (stdout.length > 16000) {
          stdout = stdout.slice(-16000);
        }
      }
      const stream = isErr ? "stderr" : "stdout";
      const lines = (pending[stream] + text).split(/[\r\n]/);
      pending[stream] = lines.pop().slice(-16000);
      readLines(lines);
    };
    child.stdout?.on("data", (chunk) => handleChunk(chunk, false));
    child.stderr?.on("data", (chunk) => handleChunk(chunk, true));
    child.on("error", (error) => {
      untrack?.();
      reject(error);
    });
    child.on("close", (code, signal) => {
      untrack?.();
      readLines([pending.stdout, pending.stderr]);
      if (isCancelled && isCancelled()) {
        const err = new Error("Task cancelled.");
        err.cancelled = true;
        reject(err);
        return;
      }
      if (gpuOnly && cpuBackend) {
        reject(new Error("引擎实际使用了 CPU，已停止本次仅 GPU 识别。"));
        return;
      }
      if (code !== 0) {
        const tail = (stderr || stdout).split(/\r?\n/).filter(Boolean).slice(-6).join("\n");
        const err = new Error(`crispasr exited with code ${code}${signal ? ` (${signal})` : ""}${tail ? `\n${tail}` : ""}`);
        err.exitCode = code;
        err.stderr = stderr;
        reject(err);
        return;
      }
      resolve({ cpuBackend });
    });
  });
}

function defaultCpuThreads() {
  const cpus = Math.max(1, os.cpus().length);
  return Math.max(2, Math.min(8, Math.floor(cpus / 2) || cpus));
}

// One optional second pass, using the same decoder and timestamps. Never
// assign a result by position alone: engine versions may omit empty chunks.
function matchesCrispSlice(row, slice) {
  const { from, to } = row?.offsets || {};
  return slice && typeof row?.text === "string" && Number.isFinite(from) && Number.isFinite(to) &&
    to > from && from >= slice.t0_cs * 10 - 100 && to <= slice.t1_cs * 10 + 100;
}

function matchesCrispSlices(rows, slices) {
  return Array.isArray(rows) && rows.length === slices.length &&
    rows.every((row, index) => matchesCrispSlice(row, slices[index]));
}

// Sparse retries can omit silent halves. Match ordered results by absolute
// time, leaving gaps in place. Never pair across a gap or a duplicate.
function alignCrispRetries(rows, slices) {
  if (!Array.isArray(rows)) throw new Error("重试结果缺少时间窗列表");
  const aligned = Array(slices.length).fill(null);
  let index = 0;
  for (const row of rows) {
    const { from, to } = row?.offsets || {};
    if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) continue;
    let slot = index;
    while (slot < slices.length && to > slices[slot].t1_cs * 10 + 100) slot++;
    if (!matchesCrispSlice(row, slices[slot]) || matchesCrispSlice(row, slices[slot + 1])) continue;
    index = slot;
    // A third duplicate must not make an ambiguous slot valid again.
    aligned[index] = aligned[index] === null ? row : false;
  }
  return aligned;
}

function crispWindowContent(text) {
  const letters = value => value.replace(/[^\p{L}\p{N}]/gu, "");
  const clean = letters(collapseRepetitionLoops(text));
  return { clean, loop: letters(text).length > clean.length * 2 };
}

function planCrispRetries(rows, vad) {
  const selected = [];
  const slices = [];
  if (!matchesCrispSlices(rows, vad.slices)) return { selected, slices };
  vad.slices.forEach((slice, index) => {
    const duration = (slice.t1_cs - slice.t0_cs) / 100;
    if (duration < 8) return;
    const { clean, loop } = crispWindowContent(rows[index].text);
    if (!loop && clean.length >= duration * 0.8) return;
    const mid = Math.round((slice.t0_cs + slice.t1_cs) / 2);
    const sample = Math.round(mid * vad.sample_rate / 100);
    selected.push(index);
    slices.push({ ...slice, end: sample, t1_cs: mid }, { ...slice, start: sample, t0_cs: mid });
  });
  return { selected, slices };
}

// Compare a short, ordered sample of the original text. A longer unrelated
// hypothesis, even at the same timestamps, is not evidence of a recovery.
function keepsCrispContent(original, candidate) {
  const source = Array.from(original).slice(0, 256);
  const lengths = new Uint16Array(source.length + 1);
  for (const char of candidate) {
    let previous = 0;
    for (let i = 1; i <= source.length; i++) {
      const saved = lengths[i];
      lengths[i] = char === source[i - 1] ? previous + 1 : Math.max(saved, lengths[i - 1]);
      previous = saved;
    }
  }
  return lengths[source.length] >= source.length * 0.65;
}

function preferCrispRetry(original, parts, language) {
  const before = crispWindowContent(original.text);
  const after = parts.map(part => crispWindowContent(part.text));
  const combined = after.map(item => item.clean).join("");
  if (after.some(item => item.loop) || combined.length < 3 ||
      combined.length < (before.loop ? before.clean.length * 0.7 : before.clean.length + 2)) return false;
  if (after[0].clean && after[0].clean === after[1].clean) return false;
  // An English term inside a CJK sentence is different from a whole new
  // English-only half-window. Check the same half, not its neighbour.
  const cjk = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
  if (["ja", "zh", "ko"].includes(language) && !/[a-z]{4}/i.test(original.text) &&
      parts.some(part => /[a-z]{4}/i.test(part.text) && !cjk.test(part.text))) return false;
  if (!keepsCrispContent(before.clean, combined)) return false;
  // Timestamps inside a decoder loop are unreliable. Otherwise keep every
  // existing speech region, allowing small differences in CTC alignment.
  if (!before.loop && original.words?.length) {
    const voiced = parts.filter((part, i) => after[i].clean && part.words?.length);
    // With no extension at either edge, extra text may simply be lyrics
    // or background noise inside an already covered interval.
    if (!voiced.some(part => part.offsets.from <= original.offsets.from - 500 ||
        part.offsets.to >= original.offsets.to + 500)) return false;
    if (!original.words.every(word => voiced.some(part =>
      word.offsets?.from <= part.offsets.to + 350 && word.offsets?.to >= part.offsets.from - 350))) return false;
  }
  return true;
}

async function retryCrispWindows(rows, vad, language, attempt, workDir, hooks) {
  const { selected, slices } = planCrispRetries(rows, vad);
  if (!selected.length) return rows;
  const vadPath = path.join(workDir, "retry-vad.json");
  const prefix = path.join(workDir, "retry");
  const args = [...attempt.args];
  args[args.indexOf("--vad-import") + 1] = vadPath;
  args[args.indexOf("-of") + 1] = prefix;
  const start = Date.now();
  hooks.onProgress?.(80, `ASR: 正在重试 ${selected.length} 个低输出或复读片段……`);
  fs.writeFileSync(vadPath, JSON.stringify({ crispasr_vad: { ...vad, slices, num_slices: slices.length } }));
  const { cpuBackend } = await spawnCrispAsr({ ...hooks, binary: attempt.binary, args });
  if (cpuBackend && attempt.backend !== "cpu") hooks.onLog?.("Cohere 异常片段重试已回退到 CPU。");
  const retry = JSON.parse(fs.readFileSync(prefix + ".json", "utf8")).transcription;
  const aligned = alignCrispRetries(retry, slices);
  const effectiveLang = language || inferLanguageFromText(rows.map(row => row.text).join(" "));
  const replacements = new Map();
  selected.forEach((index, k) => {
    const parts = aligned.slice(2 * k, 2 * k + 2);
    if (parts.every(Boolean) && preferCrispRetry(rows[index], parts, effectiveLang)) replacements.set(index, parts);
  });
  hooks.onLog?.(`Cohere CrispASR: 重试 ${selected.length} 个窗口，采用 ${replacements.size} 个，耗时 ${((Date.now() - start) / 1000).toFixed(1)} 秒。`);
  return rows.flatMap((row, index) => replacements.get(index) || [row]);
}

// In a Japanese transcript, recheck short, ambiguous utterances only near
// an explicit switch to Chinese. Require agreement from two window sizes.
async function checkLanguageSwitches(result, vad, duration, attempt, workDir, hooks) {
  const indices = dialogueReview.languageWindows(result.segments);
  if (!indices.length) return;
  const readings = [];
  for (const padding of [0.12, 0.32, 0.2]) {
    if (hooks.isCancelled?.()) throw Object.assign(new Error("Task cancelled."), { cancelled: true });
    const slices = indices.map(index => {
      const row = result.segments[index];
      const t0_cs = Math.max(0, Math.round(Math.max(row.start-padding, result.segments[index-1]?.end || 0)*100));
      const t1_cs = Math.min(Math.floor(duration*100), Math.round(Math.min(row.end+padding, result.segments[index+1]?.start ?? duration)*100));
      const sample = cs => Math.round(cs * vad.sample_rate/100);
      return { start: sample(t0_cs), end: sample(t1_cs), t0_cs, t1_cs };
    });
    if (slices.some((s,i) => s.start >= s.end || (i && slices[i-1].end > s.start))) return;
    const prefix = path.join(workDir,"switch-"+readings.length);
    const args = [...attempt.args];
    const languageAt = args.indexOf("-l");
    if (languageAt >= 0) args[languageAt+1] = "zh";
    else args.push("-l","zh");
    args[args.indexOf("--vad-import")+1] = prefix+"-vad.json";
    args[args.indexOf("-of")+1] = prefix;
    fs.writeFileSync(prefix+"-vad.json", JSON.stringify({ crispasr_vad:{...vad,slices,num_slices:slices.length} }));
    await spawnCrispAsr({ ...hooks, binary:attempt.binary, args });
    const rows = JSON.parse(fs.readFileSync(prefix+".json","utf8")).transcription;
    readings.push(alignCrispRetries(rows,slices));
  }
  let count = 0;
  for (const [k,index] of indices.entries()) {
    const row = result.segments[index];
    const text = [[0,1],[1,2],[0,2]].map(([a,b]) =>
      dialogueReview.confirmedMandarin(row.text, readings[a][k]?.text, readings[b][k]?.text)).find(Boolean);
    if (!text) {
      if (readings.every(pass => pass[k]?.text && pass[k].text !== row.text))
        row.sourceReview = "可能有中日混说，两次复听未能确认，请核对";
      continue;
    }
    row.rawSourceText = row.text;
    row.text = text;
    row.words = [{ text, start:row.start, end:row.end }];
    count++;
  }
  hooks.onLog?.("中日混说：复听 " + indices.length + " 条，采用两次结果一致的 " + count + " 条。");
}

async function runCrispAsrTranscribe({
  retryWindows = false,
  dataDir,
  audioPath,
  modelId,
  language = "",
  device = "auto",
  transcriptPath,
  transcriptJsonPath,
  onProgress,
  onLog,
  trackProcess,
  isCancelled,
  spawn = childProcess.spawn,
  platform = process.platform
}) {
  const model = getCrispAsrModel(modelId) || getCrispAsrModel(defaultCrispAsrModelId());
  if (!model) {
    throw new Error(`未知的 Cohere ASR 模型：${modelId}`);
  }
  const resolvedModelPath = modelFilePath(dataDir, model);
  if (!isModelFileComplete(resolvedModelPath, model)) {
    const err = new Error(`Cohere 语音模型「${model.label}」尚未下载。`);
    err.code = "CRISPASR_MODEL_MISSING";
    throw err;
  }
  const binaries = findCrispAsrBinaries(dataDir, platform);
  if (!binaries.primary) {
    const err = new Error("CrispASR 推理引擎尚未安装。");
    err.code = "CRISPASR_RUNTIME_MISSING";
    throw err;
  }

  const normalizedLang = normalizeCohereLanguage(language);
  const requestedDevice = String(device || "auto").trim().toLowerCase();
  const gpuOnly = requestedDevice === "gpu";
  const workDir = createAsciiWorkDir("crispasr-run-");

  try {
    onProgress?.(6, `ASR: 准备 Cohere Transcribe 2（${model.id}）……`);
    const asciiModel = prepareAsciiPath(resolvedModelPath, workDir, "model.gguf", { platform, log: onLog });
    const asciiAudio = prepareAsciiPath(audioPath, workDir, `audio${path.extname(audioPath) || ".wav"}`, { platform, log: onLog });
    const outPrefix = path.join(workDir, "out");
    const vadJsonPath = path.join(workDir, "vad.json");

    let vadPathArg = "";
    let vad = null;
    let durationSec = 0;
    let silentAudio = false;
    try {
      const built = buildAbuttingCrispVadJson(audioPath);
      durationSec = built.durationSec;
      if (built.crispasr_vad.num_slices === 0) {
        silentAudio = true;
      } else {
        fs.writeFileSync(vadJsonPath, JSON.stringify({ crispasr_vad: built.crispasr_vad }), "utf8");
        vadPathArg = vadJsonPath;
        vad = built.crispasr_vad;
        onLog?.(`Cohere CrispASR: 切分 ${built.crispasr_vad.num_slices} 个自然停顿窗口（时长 ${durationSec.toFixed(1)}s）。`);
      }
    } catch (error) {
      onLog?.(`Cohere CrispASR: WAV 窗口预切跳过（${error.message}），改由引擎直接解码。`);
    }

    if (silentAudio) {
      throw new Error("Cohere CrispASR: 音频全段为静音，未检测到可识别语音。");
    }

    const baseArgs = [
      "-m", asciiModel,
      "-f", asciiAudio,
      ...(normalizedLang ? ["-l", normalizedLang] : []),
      "--transcript-mode", "clean",
      ...(vadPathArg ? ["-ck", "28", "--vad-import", vadPathArg] : []),
      "-ojf",
      "-of", outPrefix
    ];

    const attempts = [];
    if (platform === "win32") {
      const devices = binaries.vulkan && requestedDevice !== "cpu" ? probeCrispAsrDevices(binaries.vulkan) : [];
      const bestVulkan = chooseBestVulkanDevice(devices);
      if (requestedDevice !== "cpu" && binaries.vulkan && bestVulkan) {
        attempts.push({
          label: `Vulkan GPU #${bestVulkan.index} (${bestVulkan.name})`,
          backend: "vulkan",
          binary: binaries.vulkan,
          args: ["-dev", String(bestVulkan.index), ...(gpuOnly ? ["--gpu-backend", "vulkan"] : []), ...baseArgs]
        });
      }
      // A partially installed runtime may only have the Vulkan build. It
      // also supports -ng, so CPU and Auto can still use the CPU path.
      if (!gpuOnly) {
        attempts.push({
          label: `CPU (${defaultCpuThreads()} 线程)`,
          backend: "cpu",
          binary: binaries.cpu || binaries.vulkan,
          args: [...(binaries.cpu ? [] : ["-ng"]), "-t", String(defaultCpuThreads()), ...baseArgs]
        });
      }
    } else if (platform === "darwin") {
      const bin = binaries.default || binaries.primary;
      const cpuAttempt = {
        label: `CPU (${defaultCpuThreads()} 线程)`,
        backend: "cpu",
        binary: bin,
        args: ["-ng", "-t", String(defaultCpuThreads()), ...baseArgs]
      };
      if (requestedDevice === "cpu") {
        attempts.push(cpuAttempt);
      } else {
        attempts.push({
          label: "Apple Metal GPU",
          backend: "metal",
          binary: bin,
          args: gpuOnly ? ["--gpu-backend", "metal", ...baseArgs] : baseArgs
        });
        if (!gpuOnly) attempts.push(cpuAttempt);
      }
    } else if (!gpuOnly) {
      attempts.push({
        label: "CPU",
        backend: "cpu",
        binary: binaries.default || binaries.primary,
        args: ["-t", String(defaultCpuThreads()), ...baseArgs]
      });
    }

    if (!attempts.length) {
      throw new Error("未检测到可用的 GPU，请刷新设备或改用自动、CPU。");
    }
    // An explicit CPU selection is different from an automatic GPU fallback.
    const trackAttempt = child => trackProcess?.(child, { allowCpuFallback: !gpuOnly && attempts[0].backend !== "cpu" });
    let usedAttempt = null;
    let lastError = null;
    let warning = "";
    const startedAt = Date.now();

    for (let i = 0; i < attempts.length; i += 1) {
      const attempt = attempts[i];
      onProgress?.(16, `ASR: Cohere Transcribe 2 识别中（${model.id} · ${attempt.label}）……`);
      onLog?.(`Cohere CrispASR: 启动 ${attempt.label}（model=${model.id}, lang=${normalizedLang || "auto"}）`);
      try {
        const { cpuBackend } = await spawnCrispAsr({
          binary: attempt.binary,
          args: attempt.args,
          gpuOnly,
          onLog,
          trackProcess: trackAttempt,
          isCancelled,
          spawn,
          platform
        });
        if (cpuBackend && attempt.backend !== "cpu") {
          // Reuse the completed transcription. Explicitly use CPU for any
          // optional retry windows instead of repeating the failed GPU setup.
          usedAttempt = attempts.find(item => item.backend === "cpu");
          warning = "Cohere GPU 加速不可用，引擎已自动回退到 CPU 完成识别。";
          onLog?.(warning);
        } else {
          usedAttempt = attempt;
        }
        break;
      } catch (error) {
        if (error?.cancelled || (isCancelled && isCancelled())) {
          throw error;
        }
        lastError = error;
        if (i + 1 < attempts.length) {
          warning = `Cohere GPU 加速（${attempt.label}）执行失败，已自动回退到 ${attempts[i + 1].label}。`;
          onLog?.(`${warning} 原因：${error.message}`);
        }
      }
    }

    if (!usedAttempt) {
      if (gpuOnly) {
        throw new Error(`Cohere GPU 识别失败，请检查显卡驱动或改用自动、CPU。\n${lastError.message}`, { cause: lastError });
      }
      throw lastError || new Error("Cohere CrispASR 执行失败。");
    }

    const rawJsonPath = `${outPrefix}.json`;
    if (!fs.existsSync(rawJsonPath)) {
      throw new Error("Cohere CrispASR 未生成识别结果 JSON 文件。");
    }

    const crispJson = JSON.parse(fs.readFileSync(rawJsonPath, "utf8"));
    if (retryWindows === true && vad) {
      try {
        crispJson.transcription = await retryCrispWindows(crispJson.transcription, vad, normalizedLang, usedAttempt, workDir,
          { onProgress, onLog, trackProcess: trackAttempt, isCancelled, gpuOnly, spawn, platform });
      } catch (error) {
        if (error?.cancelled || isCancelled?.()) throw error;
        onLog?.(`Cohere CrispASR: 异常片段重试失败，保留首次结果（${error.message}）。`);
      }
    }
    if (isCancelled?.()) throw Object.assign(new Error("Task cancelled."), { cancelled: true });
    onProgress?.(88, "ASR: 正在重建词级时间戳与字幕断句……");
    const reconciled = reconcileCrispOutput(crispJson, normalizedLang);
    if (reconciled.segments.length === 0) {
      throw new Error("Cohere Transcribe 2 未识别出有效字幕内容。");
    }

    if (reconciled.language === "ja" && vad && durationSec > 0) {
      try {
        await checkLanguageSwitches(reconciled, vad, durationSec, usedAttempt, workDir,
          { onLog, trackProcess: trackAttempt, isCancelled, gpuOnly, spawn, platform });
      } catch (error) {
        if (error?.cancelled || isCancelled?.()) throw error;
        onLog?.("中日混说复听未完成，保留原有转写：" + error.message);
      }
    }
    if (isCancelled?.()) throw Object.assign(new Error("Task cancelled."), { cancelled: true });
    dialogueReview.refineDialogue(reconciled, durationSec, onLog);
    const srtContent = formatSegmentsAsSrt(reconciled.segments);
    writeFileAtomicLocal(transcriptPath, srtContent);

    const elapsedSec = (Date.now() - startedAt) / 1000;
    const effectiveDuration =
      durationSec > 0
        ? Number(durationSec.toFixed(3))
        : reconciled.segments[reconciled.segments.length - 1].end;

    const sidecar = {
      schema: "ai-subtitle-studio.transcript.v1",
      engine: "cohere-crispasr",
      model: model.id,
      backend: usedAttempt.backend,
      sentenceMode: true,
      language: reconciled.language,
      duration: effectiveDuration,
      segments: reconciled.segments.map((seg) => ({
        id: seg.id,
        start: seg.start,
        end: seg.end,
        text: seg.text,
        ...(seg.rawSourceText ? { rawSourceText: seg.rawSourceText } : {}),
        ...(seg.sourceReview ? { sourceReview: seg.sourceReview } : {}),
        wordStart: seg.wordStart,
        wordEnd: seg.wordEnd,
        words: seg.words
      })),
      words: reconciled.words
    };
    writeFileAtomicLocal(transcriptJsonPath, JSON.stringify(sidecar));

    const rtfx = elapsedSec > 0 && effectiveDuration > 0 ? ` (${(effectiveDuration / elapsedSec).toFixed(1)}x)` : "";
    onProgress?.(100, `ASR: 识别完成，共 ${reconciled.segments.length} 条字幕（Cohere 2.0 · ${usedAttempt.label}${rtfx}）`);
    return {
      engine: "cohere-crispasr",
      model: model.id,
      backend: usedAttempt.backend,
      deviceLabel: usedAttempt.label,
      language: reconciled.language,
      segmentCount: reconciled.segments.length,
      wordCount: reconciled.words.length,
      elapsedSec: Number(elapsedSec.toFixed(2)),
      sentenceMode: true,
      warning: warning || undefined
    };
  } finally {
    try {
      fs.rmSync(workDir, { recursive: true, force: true });
    } catch {}
  }
}

module.exports = {
  CRISPASR_VERSION,
  CRISPASR_REPO,
  CRISPASR_ASSETS,
  COHERE_GGUF_MODELS,
  COHERE_SUPPORTED_LANGUAGES,
  getCrispAsrAssetMap,
  getCrispAsrAssetSpecs,
  getCrispAsrModel,
  normalizeCohereLanguage,
  isCohereLanguageSupported,
  recommendedCrispAsrModelId,
  defaultCrispAsrModelId,
  runtimeBaseDir,
  runtimeVariantDir,
  modelsDir,
  modelFilePath,
  findCrispAsrBinaries,
  isModelFileComplete,
  modelDownloadUrls,
  runtimeDownloadUrls,
  downloadVerifiedFile,
  renameWithRetry,
  installCrispAsrRuntime,
  downloadCrispAsrModel,
  deleteCrispAsrModel,
  parseCrispAsrDiagnostics,
  chooseBestVulkanDevice,
  probeCrispAsrDevices,
  refreshCrispAsrDevices,
  runtimeStatus,
  listCrispAsrModels,
  hasNonAscii,
  prepareAsciiPath,
  parseWavPcmHeader,
  buildAbuttingCrispVadJson,
  inferLanguageFromText,
  collapseRepetitionLoops,
  reconcileSegmentWords,
  clampLeadingTokenDrift,
  aggregateLexicalUnits,
  buildTimedSentences,
  reconcileCrispOutput,
  formatSrtTimestamp,
  formatSegmentsAsSrt,
  runCrispAsrTranscribe
};
