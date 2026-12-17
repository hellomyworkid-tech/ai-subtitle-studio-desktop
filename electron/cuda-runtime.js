// The Windows x64 CUDA wheels resolved by uv, including transitive NVRTC.
// Pin PyPI's hashes independently of the transport. Install only local files.
const fs = require("node:fs");
const https = require("node:https");
const crypto = require("node:crypto");
const path = require("node:path");
const { pipeline } = require("node:stream/promises");
const { setTimeout: delay } = require("node:timers/promises");

const wheels = [
  {
    label: "NVRTC",
    url: "https://files.pythonhosted.org/packages/52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
    size: 76408187,
    sha256: "72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349"
  },
  {
    label: "cuBLAS",
    url: "https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
    size: 553162896,
    sha256: "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661"
  },
  {
    label: "cuDNN",
    url: "https://files.pythonhosted.org/packages/3e/fe/ed733d2337cdde5af83f6520778c90d5fe6bd5e5cbca16e368e8392ae5f8/nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
    size: 698319054,
    sha256: "69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088"
  }
];
const maxStalls = 5;

function bytesOnDisk(file) {
  try {
    return fs.statSync(file, { throwIfNoEntry: false })?.size || 0;
  } catch {
    // A cache access problem must not prevent the GPU probe. Opening the
    // file during an actual download will surface any permissions error.
    return 0;
  }
}

function snapshot(dir, packages = wheels) {
  const files = packages.map(pkg => {
    const file = path.join(dir, path.basename(pkg.url));
    const part = file + ".part";
    const complete = bytesOnDisk(file) === pkg.size;
    const partial = bytesOnDisk(part);
    return { ...pkg, file, part, complete, bytes: complete ? pkg.size : partial <= pkg.size ? partial : 0 };
  });
  const totalBytes = files.reduce((sum, entry) => sum + entry.size, 0);
  return { files, totalBytes };
}

function cachedProgress(dir, packages) {
  const { files, totalBytes } = snapshot(dir, packages);
  return { bytes: files.reduce((n, item) => n + item.bytes, 0), totalBytes };
}

async function matches(file, sha256, signal) {
  const hash = crypto.createHash("sha256");
  for await (const chunk of fs.createReadStream(file, { signal, highWaterMark: 1024 * 1024 })) hash.update(chunk);
  return hash.digest("hex") === sha256;
}

function requestWheel(url, offset, signal) {
  return new Promise((resolve, reject) => {
    const headers = { "Accept-Encoding": "identity" };
    if (offset) headers.Range = `bytes=${offset}-`;
    const req = https.get(url, { headers, signal }, resolve);
    const timeout = setTimeout(() => req.destroy(Object.assign(new Error("timeout"), { code: "ETIMEDOUT" })), 30000);
    req.once("response", () => clearTimeout(timeout));
    req.once("close", () => clearTimeout(timeout));
    req.on("error", reject);
    req.setTimeout(30000, () => req.destroy(Object.assign(new Error("timeout"), { code: "ETIMEDOUT" })));
  });
}

function failure(message, retryable = false) {
  return Object.assign(new Error(message), { retryable });
}

function describe(error) {
  if (error.retryable !== undefined) return error;
  if (error.code === "ENOSPC") return failure("磁盘空间不足，清理空间后可继续");
  if (["EPERM", "EACCES", "EBUSY", "EIO", "EROFS"].includes(error.code)) return failure("缓存文件无法写入，请检查目录权限和文件占用");
  if (/CERT|SELF_SIGNED|UNABLE_TO_VERIFY/.test(error.code)) return failure("下载站证书校验失败，请检查系统时间和网络");
  if (/SSL|TLS|ERR_OSSL/.test(error.code)) return failure("TLS 连接中断", true);
  return failure(error.code === "ETIMEDOUT" ? "连接超时" : "下载连接中断", true);
}

async function transfer(pkg, { signal, request, progress }) {
  const offset = pkg.bytes;
  const response = await request(pkg.url, offset, signal);
  const code = response.statusCode;
  const range = response.headers["content-range"];
  const length = response.headers["content-length"];
  if (code !== 200 && code !== 206) {
    response.destroy();
    throw failure(`下载站返回 HTTP ${code}`, code === 408 || code === 429 || code >= 500);
  }
  if ((offset && code !== 206) ||
      (code === 206 && range !== `bytes ${offset}-${pkg.size - 1}/${pkg.size}`) ||
      (length != null && Number(length) !== pkg.size - offset)) {
    response.destroy();
    throw failure("下载站返回的文件范围不符，已保留断点");
  }
  const output = fs.createWriteStream(pkg.part, { flags: offset ? "a" : "w" });
  const tick = setInterval(() => {
    pkg.bytes = offset + output.bytesWritten;
    progress();
  }, 400);
  try {
    await pipeline(response, output, { signal });
    if (bytesOnDisk(pkg.part) !== pkg.size) throw failure("文件传输未完成", true);
  } finally {
    clearInterval(tick);
    pkg.bytes = bytesOnDisk(pkg.part);
  }
}

async function downloadWheels(dir, {
  signal, onProgress = () => {}, onLog = () => {}, packages = wheels,
  request = requestWheel, sleep = delay
} = {}) {
  await fs.promises.mkdir(dir, { recursive: true });
  const { files, totalBytes } = snapshot(dir, packages);
  const total = () => files.reduce((n, item) => n + item.bytes, 0);
  let retries = 0;
  let previous = total();
  let lastUpdate = Date.now();
  let speed = 0;
  for (const [i, pkg] of files.entries()) {
    const label = `${i + 1}/${files.length} ${pkg.label}`;
    const progress = (phase = "download", detail = "") => {
      const bytes = total();
      const now = Date.now();
      if (now - lastUpdate >= 800) {
        speed = Math.max(0, (bytes - previous) * 1000 / (now - lastUpdate));
        previous = bytes;
        lastUpdate = now;
      }
      onProgress({ phase, label, detail, bytes, totalBytes, fileBytes: pkg.bytes, fileTotalBytes: pkg.size,
        retries, speed: phase === "download" ? speed : 0, percent: Math.floor(bytes * 100 / totalBytes) });
    };
    signal?.throwIfAborted();
    if (pkg.complete) {
      progress("verify", "正在校验缓存");
      if (await matches(pkg.file, pkg.sha256, signal)) {
        onLog(`${label} 已校验，跳过下载。`);
        continue;
      }
      await fs.promises.unlink(pkg.file);
      pkg.bytes = 0;
      onLog(`${label} 缓存校验未通过，将重新下载该文件。`);
    }
    let stalls = 0;
    let lastNotice = 0;
    onLog(`${label} ${pkg.bytes ? "继续下载" : "开始下载"}（${(pkg.size / 1048576).toFixed(1)} MB）。`);
    while (pkg.bytes < pkg.size) {
      signal?.throwIfAborted();
      const offset = pkg.bytes;
      progress();
      try {
        await transfer(pkg, { signal, request, progress });
      } catch (error) {
        signal?.throwIfAborted();
        const issue = describe(error);
        stalls = pkg.bytes > offset ? 0 : stalls + 1;
        if (!issue.retryable || stalls >= maxStalls) {
          throw new Error(`${pkg.label} ${issue.message}${stalls >= maxStalls ? "，连续 5 次无进展" : ""}。`);
        }
        retries++;
        const wait = stalls ? Math.min(15000, 1000 * 2 ** (stalls - 1)) : 500;
        const detail = `${issue.message}，正在自动续传（第 ${retries} 次）`;
        progress("retry", detail);
        if (Date.now() - lastNotice >= 30000 || stalls === maxStalls - 1) {
          onLog(`${label} ${detail}，已保留 ${(pkg.bytes / 1048576).toFixed(1)} MB。`);
          lastNotice = Date.now();
        }
        await sleep(wait, undefined, { signal });
      }
    }
    progress("verify", "正在校验 SHA-256");
    if (pkg.bytes !== pkg.size || !await matches(pkg.part, pkg.sha256, signal)) {
      await fs.promises.unlink(pkg.part);
      throw new Error(`${pkg.label} 文件校验失败，请重试。其他组件已保留。`);
    }
    signal?.throwIfAborted();
    await fs.promises.rename(pkg.part, pkg.file);
    onLog(`${label} 下载完成，SHA-256 校验通过。`);
  }
  return files.map(pkg => pkg.file);
}

module.exports = { cachedProgress, downloadWheels };
