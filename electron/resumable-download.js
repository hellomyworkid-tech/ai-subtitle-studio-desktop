// Shared by the native ASR, translation and Windows tool downloads.
// Only a verified file ever gets the final name.
const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const https = require("node:https");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");

function formatDownloadSize(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

async function sha256File(file) {
  const hash = crypto.createHash("sha256");
  for await (const chunk of fs.createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

async function renameWithRetry(from, to, { renameSync = fs.renameSync, retries = 6, delayMs = 150 } = {}) {
  for (let attempt = 1; ; attempt++) {
    try {
      return renameSync(from, to);
    } catch (error) {
      if (!["EPERM", "EACCES", "EBUSY"].includes(error.code) || attempt >= retries) throw error;
      await delay(delayMs * attempt);
    }
  }
}

function checkSource(url, allowHttp) {
  const source = new URL(url);
  if ((source.protocol !== "https:" && !(allowHttp && source.protocol === "http:")) || source.username || source.password) {
    throw new Error("安装包下载仅支持不含账户信息的 HTTPS 地址。");
  }
  return source;
}

function fileSize(file) {
  return fs.statSync(file, { throwIfNoEntry: false })?.size || 0;
}

async function fetchIntoPart(url, file, { signal, onStart, onData, bytes, maxRedirects = 6, httpsOnly, hfToken }) {
  const start = fileSize(file);
  const headers = { "User-Agent": "ai-subtitle-studio", "Accept-Encoding": "identity" };
  if (start) headers.Range = "bytes=" + start + "-";
  let source = checkSource(url, !httpsOnly);
  if (hfToken && source.origin === "https://huggingface.co") headers.Authorization = "Bearer " + hfToken;
  for (let redirects = 0; ; redirects++) {
    const response = await new Promise((resolve, reject) => {
      const client = source.protocol === "https:" ? https : http;
      const request = client.get(source, { headers, signal }, res => {
        clearTimeout(timer);
        res.setTimeout(60000, () => res.destroy(new Error("下载连接超时")));
        resolve(res);
      });
      const timer = setTimeout(() => request.destroy(new Error("连接下载源超时")), 20000);
      request.on("error", error => { clearTimeout(timer); reject(error); });
    });
    const { statusCode, headers: h } = response;
    try {
      if (statusCode >= 300 && statusCode < 400 && h.location) {
        if (redirects >= maxRedirects) throw new Error("重定向次数过多");
        const next = checkSource(new URL(h.location, source), source.protocol === "http:");
        // Hugging Face redirects to signed CDN URLs. Never send the token there.
        if (next.origin !== source.origin) delete headers.Authorization;
        source = next;
        continue;
      }
      // A complete, uncommitted archive may be left after an interruption.
      if (statusCode === 416 && start && h["content-range"] === "bytes */" + start) {
        onStart(start, start);
        return;
      }
      if (statusCode !== 200 && statusCode !== 206) throw new Error("HTTP " + statusCode);
      const length = Number(h["content-length"]) || 0;
      let total = length || bytes;
      if (statusCode === 206) {
        const range = /^bytes (\d+)-(\d+)\/(\d+)$/i.exec(h["content-range"] || "");
        if (!range || +range[1] !== start || +range[2] < start || +range[2] >= +range[3] ||
            (length && length !== +range[2] - start + 1)) throw new Error("下载源返回的断点位置不正确");
        total = +range[3];
      }
      if (bytes && total !== bytes) throw new Error("下载源返回的文件大小不符");
      if (total && start > total) throw new Error("断点超过文件大小");
      onStart(start, total);
      // Some mirrors ignore Range. Keep the existing prefix even if this
      // response is cut off before it gets to the saved offset.
      let skip = statusCode === 200 ? start : 0;
      let received = start;
      const output = await fs.promises.open(file, "a");
      try {
        for await (let chunk of response) {
          signal?.throwIfAborted();
          if (skip) {
            const n = Math.min(skip, chunk.length);
            skip -= n;
            chunk = chunk.subarray(n);
          }
          if (!chunk.length) continue;
          received += chunk.length;
          if (total && received > total) throw new Error("下载源返回的文件大小不符");
          await output.writeFile(chunk);
          onData(chunk.length);
        }
      } finally {
        await output.close();
      }
      return;
    } finally {
      response.destroy();
    }
  }
}

function shortReason(error) {
  const message = String(error?.message || "");
  if (/bad_decrypt|bad record mac|cannot decrypt|decryption failed/i.test(message)) return "TLS 传输中断";
  if (/^(HTTP \d+|下载源返回的|连接下载源超时|下载连接超时|断点超过)/.test(message)) return message;
  return "连接中断";
}

async function downloadVerifiedFile({ urls, destPath, bytes = 0, sha256, onProgress, isCancelled, signal,
  fetchPart = fetchIntoPart, log, onStage, httpsOnly = false, maxRedirects, hfToken }) {
  for (const url of urls) checkSource(url, !httpsOnly);
  if (!urls.length || !/^[\da-f]{64}$/i.test(sha256)) throw new Error("缺少下载源或 SHA-256 校验值。");
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const file = destPath + ".part";
  if (bytes && fileSize(file) > bytes) fs.rmSync(file);
  const checkCancelled = () => {
    if (signal?.aborted || isCancelled?.()) throw new Error("下载已取消");
  };
  let total = bytes, stalls = 0, retries = 0, mirror = 0, lastLog = 0;
  checkCancelled();
  onStage?.("download", fileSize(file), total);
  while (!total || fileSize(file) < total) {
    checkCancelled();
    const before = fileSize(file);
    const url = urls[mirror];
    let received = before;
    let error;
    try {
      await fetchPart(url, file, {
        signal, isCancelled, maxRedirects, httpsOnly, bytes: total, hfToken,
        onStart(offset, size) { received = offset; total ||= size; },
        onData(length) {
          received += length;
          checkCancelled();
          onProgress?.(received, total, retries);
        }
      });
      if (!total && fileSize(file)) total = fileSize(file);
    } catch (err) {
      if (hfToken && /^HTTP (401|403)$/.test(err.message)) {
        throw new Error("Hugging Face 拒绝访问，请检查只读令牌及两个 pyannote 模型的授权。");
      }
      if (["EACCES", "EPERM", "ENOSPC", "EROFS", "EIO", "EBUSY"].includes(err.code)) throw err;
      error = err;
    }
    if (signal?.aborted || isCancelled?.()) onStage?.("download", fileSize(file), total, retries);
    checkCancelled();
    // The writer has closed. Retry from disk, never from the socket count.
    const saved = fileSize(file);
    if (total && saved >= total) break;
    retries++;
    stalls = saved > before ? 0 : stalls + 1;
    const reason = shortReason(error);
    if (stalls >= Math.max(3, urls.length * 2)) {
      throw new Error(reason + "，多次尝试均无进展。已保留下载进度，请稍后重试。");
    }
    const switching = stalls && urls.length > 1;
    if (switching) mirror = (mirror + 1) % urls.length;
    if (retries === 1 || Date.now() - lastLog > 30000) {
      lastLog = Date.now();
      log?.(new URL(url).hostname + " " + reason + "，已下载 " + Math.floor(saved / 1e6) +
        " MB，" + (switching ? "换下一个源继续" : "正在自动续传") + "（累计 " + retries + " 次）。");
    }
    onProgress?.(saved, total, retries);
    if (stalls) await delay(Math.min(5000, 300 * 2 ** (stalls - 1)), undefined, { signal });
  }
  checkCancelled();
  onStage?.("check", fileSize(file), total);
  log?.("下载完成，正在校验文件" + (retries ? "（自动续传 " + retries + " 次）" : "") + "…");
  if (fileSize(file) !== total || await sha256File(file) !== sha256.toLowerCase()) {
    fs.rmSync(file, { force: true });
    throw new Error("文件校验失败（SHA-256 不符），已删除，请重新下载。");
  }
  checkCancelled();
  await renameWithRetry(file, destPath);
  return destPath;
}

module.exports = { sha256File, renameWithRetry, downloadVerifiedFile, formatDownloadSize };
