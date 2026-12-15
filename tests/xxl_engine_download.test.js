// Unit tests for the Faster-Whisper-XXL on-demand engine download:
//   - downloadWithMirrorFallback: mirror chain falls through on network-class
//     errors only (3 failures + 1 success), the final error aggregates every
//     mirror, and a non-network error (HTTP 4xx, disk failure) stops the chain
//     immediately; cancellation wins over retry.
//   - XXL_ENGINE_DOWNLOAD_URLS: github direct first, then the measured
//     fallback order (ghproxy.net, gh-proxy.com, mirror.ghproxy.com).
//   - isXxlArchiveSizePlausible: ~1.42GiB band with tolerance.
//   - getXxlEngineStatus / handleDownloadXxlEngine: not-installed shape,
//     installed shape against a fake exe, alreadyInstalled short-circuit.
//   - flattenExtractedEngineDir: nested package layouts are flattened so the
//     exe lands directly in the destination dir; missing exe throws.
//   - extractXxlEngineArchive (integration, skipped without 7-Zip CLI + bsdtar):
//     a real .7z packed with a nested layout extracts and flattens correctly.
// APP_ROOT is pointed at a temp dir so the repo's own dist/engine copy does
// not leak into the not-installed assertions.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("path");
const { Readable } = require("node:stream");

const APP_ROOT_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-engine-root-"));
const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-engine-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_ROOT = APP_ROOT_DIR;
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  downloadWithMirrorFallback,
  isXxlArchiveSizePlausible,
  flattenExtractedEngineDir,
  extractXxlEngineArchive,
  getXxlEngineStatus,
  isXxlEngineRequiredForAsr,
  handleDownloadXxlEngine,
  XXL_ENGINE_DOWNLOAD_URLS
} = require("../server.js");

const XXL_EXE_NAME = "faster-whisper-xxl.exe";
// The engine (and the bsdtar stand-in below) only exist on Windows; the
// off-Windows contract lives in platform_paths.test.js.
const windowsOnly = { skip: process.platform !== "win32" && "Windows-only: XXL engine" };
const ENGINE_BIN_DIR = path.join(APP_DATA_DIR, "bin");

function mockReq() {
  const req = new Readable({
    read() {
      this.push(null);
    }
  });
  req.headers = {};
  return req;
}

function mockRes() {
  return {
    status: 0,
    body: "",
    writeHead(status) {
      this.status = status;
    },
    end(body) {
      this.body = body;
    },
    json() {
      return JSON.parse(this.body);
    }
  };
}

// A stand-in exe: bsdtar prints usage on --help and exits, which is all the
// status probe needs. Copied under the real engine name into the temp bin dir.
function installFakeXxlExe() {
  const systemRoot = process.env.SystemRoot || "C:\\Windows";
  const fakeExe = path.join(ENGINE_BIN_DIR, "Faster-Whisper-XXL", XXL_EXE_NAME);
  fs.mkdirSync(path.dirname(fakeExe), { recursive: true });
  fs.copyFileSync(path.join(systemRoot, "System32", "tar.exe"), fakeExe);
  return fakeExe;
}

function removeFakeXxlExe() {
  fs.rmSync(path.join(ENGINE_BIN_DIR, "Faster-Whisper-XXL"), { recursive: true, force: true });
}

// ---------------------------------------------------------------------------
// Mirror fallback chain

test("mirror chain: github direct first, then the measured fallback order", () => {
  assert.ok(XXL_ENGINE_DOWNLOAD_URLS.length >= 4);
  assert.ok(XXL_ENGINE_DOWNLOAD_URLS[0].startsWith("https://github.com/Purfview/"));
  assert.ok(XXL_ENGINE_DOWNLOAD_URLS[1].startsWith("https://ghproxy.net/"));
  assert.ok(XXL_ENGINE_DOWNLOAD_URLS[2].startsWith("https://gh-proxy.com/"));
  assert.ok(XXL_ENGINE_DOWNLOAD_URLS[3].startsWith("https://mirror.ghproxy.com/"));
});

test("mirror chain: three network failures then a success returns the working mirror", async () => {
  const urls = ["https://a.example/x.7z", "https://b.example/x.7z", "https://c.example/x.7z", "https://d.example/x.7z"];
  const attempts = [];
  const used = await downloadWithMirrorFallback(urls, "dest.7z", {
    downloadFn: async (url, destPath, options) => {
      attempts.push(url);
      assert.equal(destPath, "dest.7z");
      assert.equal(options.label, "test");
      if (attempts.length < 4) {
        const messages = ["connect ETIMEDOUT", "socket hang up", "Download failed with HTTP 503 for x"];
        throw new Error(messages[(attempts.length - 1) % messages.length]);
      }
      return destPath;
    },
    label: "test"
  });
  assert.equal(used, "https://d.example/x.7z");
  assert.deepEqual(attempts, urls);
});

test("mirror chain: aggregated error lists every mirror when all fail", async () => {
  const urls = ["https://a.example/x.7z", "https://b.example/x.7z", "https://c.example/x.7z"];
  await assert.rejects(
    downloadWithMirrorFallback(urls, "dest.7z", {
      downloadFn: async (url) => {
        throw new Error(`connect ECONNREFUSED for ${url}`);
      }
    }),
    (error) => {
      assert.match(error.message, /所有镜像均不可用/);
      for (const url of urls) {
        assert.ok(error.message.includes(url), `aggregated error should mention ${url}`);
      }
      return true;
    }
  );
});

test("mirror chain: non-network error is not retried", async () => {
  const urls = ["https://a.example/x.7z", "https://b.example/x.7z"];
  let calls = 0;
  await assert.rejects(
    downloadWithMirrorFallback(urls, "dest.7z", {
      downloadFn: async () => {
        calls += 1;
        throw new Error("Download failed with HTTP 404 for https://a.example/x.7z");
      }
    }),
    /HTTP 404/
  );
  assert.equal(calls, 1);
});

test("mirror chain: cancellation aborts immediately without trying the next mirror", async () => {
  const urls = ["https://a.example/x.7z", "https://b.example/x.7z"];
  let calls = 0;
  await assert.rejects(
    downloadWithMirrorFallback(urls, "dest.7z", {
      isCancelled: () => true,
      downloadFn: async () => {
        calls += 1;
        throw new Error("下载 XXL 引擎 cancelled.");
      }
    }),
    /cancelled/
  );
  assert.equal(calls, 1);
});

// ---------------------------------------------------------------------------
// Size plausibility

test("archive size check: ~1.42GiB band with tolerance", () => {
  const gib = 1024 ** 3;
  assert.equal(isXxlArchiveSizePlausible(Math.round(1.42 * gib)), true);
  assert.equal(isXxlArchiveSizePlausible(Math.round(1.42 * gib * 0.8)), true);
  assert.equal(isXxlArchiveSizePlausible(Math.round(1.42 * gib * 1.2)), true);
  assert.equal(isXxlArchiveSizePlausible(Math.round(1.42 * gib * 0.5)), false);
  assert.equal(isXxlArchiveSizePlausible(Math.round(1.42 * gib * 1.5)), false);
  assert.equal(isXxlArchiveSizePlausible(0), false);
  assert.equal(isXxlArchiveSizePlausible(-1), false);
  assert.equal(isXxlArchiveSizePlausible(Number.NaN), false);
  // Custom expectation (used by the fake-package test path).
  assert.equal(isXxlArchiveSizePlausible(1000, 1000), true);
  assert.equal(isXxlArchiveSizePlausible(500, 1000), false);
});

// ---------------------------------------------------------------------------
// Status endpoint + whisper<->XXL binding gate

test("status: not installed when the engine exe is absent", () => {
  removeFakeXxlExe();
  const status = getXxlEngineStatus();
  assert.equal(status.installed, false);
  assert.equal(status.path, "");
  assert.equal(status.version, "");
});

test("status: installed reports exe path and (eventually) probed version", windowsOnly, async () => {
  const fakeExe = installFakeXxlExe();
  try {
    const status = getXxlEngineStatus();
    assert.equal(status.installed, true);
    assert.equal(status.path, fakeExe);
    // The version probe runs in the background (a real XXL exe needs tens of
    // seconds to cold-load); poll until the cache fills. The fake exe is
    // bsdtar, which answers --help instantly.
    let version = status.version;
    for (let attempt = 0; attempt < 50 && !version; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 100));
      version = getXxlEngineStatus().version;
    }
    assert.ok(version.length > 0, "version probe should capture the first --help line");
  } finally {
    removeFakeXxlExe();
  }
});

test("xxl-required gate: auto route without the exe requires the download; python route does not", windowsOnly, () => {
  try {
    removeFakeXxlExe();
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant: "" }), true);
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant: "xxl" }), true);
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant: "python" }), false);
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant: "builtin" }), false);
    installFakeXxlExe();
    assert.equal(isXxlEngineRequiredForAsr({ engineVariant: "" }), false);
  } finally {
    removeFakeXxlExe();
  }
});

test("download endpoint: already-installed short-circuits with status payload", windowsOnly, async () => {
  installFakeXxlExe();
  try {
    const res = mockRes();
    await handleDownloadXxlEngine(mockReq(), res);
    assert.equal(res.status, 200);
    const body = res.json();
    assert.equal(body.ok, true);
    assert.equal(body.alreadyInstalled, true);
    assert.equal(body.status.installed, true);
  } finally {
    removeFakeXxlExe();
  }
});

// ---------------------------------------------------------------------------
// Flattening of the extracted package

function makeFakePackage(stagingDir, relativeExeDir) {
  const exeDir = relativeExeDir ? path.join(stagingDir, relativeExeDir) : stagingDir;
  fs.mkdirSync(exeDir, { recursive: true });
  fs.writeFileSync(path.join(exeDir, XXL_EXE_NAME), "fake exe");
  fs.writeFileSync(path.join(exeDir, "cublas64_12.dll"), "fake dll");
  fs.mkdirSync(path.join(exeDir, "_xxl_data"), { recursive: true });
  fs.writeFileSync(path.join(exeDir, "_xxl_data", "ctranslate2.dll"), "fake dep");
}

test("flatten: nested package layout lands the exe directly in the destination", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-flatten-"));
  const staging = path.join(base, "staging");
  const dest = path.join(base, "Faster-Whisper-XXL");
  makeFakePackage(staging, path.join("Faster-Whisper-XXL_r245.4", "windows"));
  const exePath = flattenExtractedEngineDir(staging, dest);
  assert.equal(exePath, path.join(dest, XXL_EXE_NAME));
  assert.ok(fs.existsSync(path.join(dest, XXL_EXE_NAME)));
  assert.ok(fs.existsSync(path.join(dest, "cublas64_12.dll")));
  assert.ok(fs.existsSync(path.join(dest, "_xxl_data", "ctranslate2.dll")));
  assert.equal(fs.existsSync(staging), false, "staging dir should be removed");
  fs.rmSync(base, { recursive: true, force: true });
});

test("flatten: exe at the package root works too", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-flatten-root-"));
  const staging = path.join(base, "staging");
  const dest = path.join(base, "Faster-Whisper-XXL");
  makeFakePackage(staging, "");
  const exePath = flattenExtractedEngineDir(staging, dest);
  assert.ok(fs.existsSync(exePath));
  assert.equal(fs.existsSync(staging), false);
  fs.rmSync(base, { recursive: true, force: true });
});

test("flatten: missing exe throws and leaves the destination untouched", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-flatten-missing-"));
  const staging = path.join(base, "staging");
  const dest = path.join(base, "Faster-Whisper-XXL");
  fs.mkdirSync(staging, { recursive: true });
  fs.writeFileSync(path.join(staging, "readme.txt"), "not an engine");
  fs.mkdirSync(dest, { recursive: true });
  fs.writeFileSync(path.join(dest, "keep.txt"), "existing install");
  assert.throws(() => flattenExtractedEngineDir(staging, dest), /未找到/);
  assert.ok(fs.existsSync(path.join(dest, "keep.txt")), "existing install must survive a bad package");
  fs.rmSync(base, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Real 7z round-trip through the production extraction path

const sevenZipCli = "C:\\Program Files\\7-Zip\\7z.exe";
const bsdtarExe = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");
const canRoundTrip7z = fs.existsSync(sevenZipCli) && fs.existsSync(bsdtarExe);

test(
  "extract: a real nested .7z extracts via bsdtar and flattens into bin/Faster-Whisper-XXL",
  { skip: !canRoundTrip7z && "needs 7-Zip CLI and Windows bsdtar" },
  async () => {
    const packRoot = fs.mkdtempSync(path.join(os.tmpdir(), "xxl-pack-"));
    const payload = path.join(packRoot, "payload");
    makeFakePackage(payload, "Faster-Whisper-XXL_r245.4");
    const archivePath = path.join(packRoot, "engine.7z");
    const pack = childProcess.spawnSync(sevenZipCli, ["a", "-t7z", archivePath, "."], {
      cwd: payload,
      windowsHide: true
    });
    assert.equal(pack.status, 0, "7z packing failed");

    const exePath = await extractXxlEngineArchive(archivePath, {});
    assert.equal(exePath, path.join(ENGINE_BIN_DIR, "Faster-Whisper-XXL", XXL_EXE_NAME));
    assert.ok(fs.existsSync(exePath));
    assert.ok(fs.existsSync(path.join(ENGINE_BIN_DIR, "Faster-Whisper-XXL", "cublas64_12.dll")));
    assert.equal(fs.existsSync(path.join(ENGINE_BIN_DIR, ".xxl-extract-tmp")), false);
    removeFakeXxlExe();
    fs.rmSync(packRoot, { recursive: true, force: true });
  }
);
