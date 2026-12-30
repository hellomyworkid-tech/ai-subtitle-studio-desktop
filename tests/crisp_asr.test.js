const test = require("node:test");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const crispAsr = require("../crisp-asr.js");

function makeTempDir(prefix = "crisp-asr-test-") {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function writeSyntheticWav(filePath, segments, sampleRate = 16000) {
  // segments: [{ durationS, amplitude }]
  const totalSamples = segments.reduce((sum, s) => sum + Math.round(s.durationS * sampleRate), 0);
  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, 4, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, 4, "ascii");
  buf.write("fmt ", 12, 4, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, 4, "ascii");
  buf.writeUInt32LE(dataBytes, 40);

  let sampleIdx = 0;
  for (const seg of segments) {
    const count = Math.round(seg.durationS * sampleRate);
    for (let i = 0; i < count; i += 1) {
      const val = seg.amplitude > 0
        ? Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * seg.amplitude * 32767)
        : 0;
      buf.writeInt16LE(Math.max(-32768, Math.min(32767, val)), 44 + sampleIdx * 2);
      sampleIdx += 1;
    }
  }
  fs.writeFileSync(filePath, buf);
}

test("manifest: every Cohere GGUF model and CrispASR runtime asset is pinned by exact bytes and SHA-256", () => {
  assert.ok(crispAsr.COHERE_GGUF_MODELS.length >= 3);
  for (const model of crispAsr.COHERE_GGUF_MODELS) {
    assert.ok(model.id && model.file.endsWith(".gguf"));
    assert.ok(Number.isSafeInteger(model.bytes) && model.bytes > 100_000_000, model.id);
    assert.match(model.sha256, /^[0-9a-f]{64}$/, model.id);
  }
  for (const [key, variantMap] of Object.entries(crispAsr.CRISPASR_ASSETS)) {
    for (const [variant, asset] of Object.entries(variantMap)) {
      assert.ok(asset.file, `${key}/${variant}`);
      assert.ok(Number.isSafeInteger(asset.bytes) && asset.bytes > 1_000_000, `${key}/${variant}`);
      assert.match(asset.sha256, /^[0-9a-f]{64}$/, `${key}/${variant}`);
    }
  }
});

test("modelDownloadUrls: HF_ENDPOINT first, then Hugging Face, hf-mirror, and optional ModelScope", () => {
  const model = {
    repo: "cstr/cohere-transcribe-2.0-GGUF",
    modelscopeRepo: "demo/cohere-gguf",
    file: "cohere-transcribe-2-q5_k.gguf"
  };
  const urls = crispAsr.modelDownloadUrls(model, { HF_ENDPOINT: "https://custom.hf.local/" });
  assert.deepEqual(urls, [
    "https://custom.hf.local/cstr/cohere-transcribe-2.0-GGUF/resolve/main/cohere-transcribe-2-q5_k.gguf",
    "https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/resolve/main/cohere-transcribe-2-q5_k.gguf",
    "https://hf-mirror.com/cstr/cohere-transcribe-2.0-GGUF/resolve/main/cohere-transcribe-2-q5_k.gguf",
    "https://modelscope.cn/models/demo/cohere-gguf/resolve/master/cohere-transcribe-2-q5_k.gguf"
  ]);
});

test("language checks: supports Cohere's 14 languages plus auto, rejects unsupported codes", () => {
  assert.equal(crispAsr.isCohereLanguageSupported(""), true);
  assert.equal(crispAsr.isCohereLanguageSupported("auto"), true);
  assert.equal(crispAsr.isCohereLanguageSupported("ja"), true);
  assert.equal(crispAsr.isCohereLanguageSupported("zh-CN"), true);
  assert.equal(crispAsr.isCohereLanguageSupported("en"), true);
  assert.equal(crispAsr.isCohereLanguageSupported("ko"), true);
  assert.equal(crispAsr.isCohereLanguageSupported("ru"), false);
  assert.equal(crispAsr.isCohereLanguageSupported("th"), false);
  assert.equal(crispAsr.normalizeCohereLanguage("zh-CN"), "zh");
  assert.equal(crispAsr.normalizeCohereLanguage("auto"), "");
});

test("parseCrispAsrDiagnostics: prefers discrete Vulkan GPU (uma:0) over integrated GPU (uma:1)", () => {
  const sample = [
    "ggml_vulkan: Found 2 Vulkan devices:",
    "ggml_vulkan: 0 = Intel(R) Arc(TM) Graphics (Intel open-source Mesa driver) | uma: 1 | fp16: 1",
    "ggml_vulkan: 1 = NVIDIA GeForce RTX 4070 Laptop GPU (NVIDIA) | uma: 0 | fp16: 1"
  ].join("\n");
  const devices = crispAsr.parseCrispAsrDiagnostics(sample);
  assert.equal(devices.length, 2);
  assert.equal(devices[0].uma, true);
  assert.equal(devices[1].uma, false);
  const best = crispAsr.chooseBestVulkanDevice(devices);
  assert.equal(best.index, 1);
  assert.match(best.name, /RTX 4070/);
  assert.equal(crispAsr.recommendedCrispAsrModelId({ devices, platform: "win32", arch: "x64" }), "cohere-2-q5_k");
  assert.equal(crispAsr.recommendedCrispAsrModelId({ devices: [devices[0]], platform: "win32", arch: "x64" }), "cohere-2-q4_k");
});

test("reconcileSegmentWords: 100% conserves Kanji dropped by CrispASR's 1,299-char CTC alignment vocab", () => {
  // Omit characters from the CTC words to exercise reconstruction.
  const rawText = "ちゃんと弁償してもらいます。繰り返し強く罵られて、別の指紋を見つけたんだ。海野さん。";
  const rawWords = [
    { text: "ちゃ", offsets: { from: 1000, to: 1120 } },
    { text: "んと", offsets: { from: 1120, to: 1280 } },
    { text: "弁", offsets: { from: 1300, to: 1420 } },
    // 償 missing from words!
    { text: "して", offsets: { from: 1520, to: 1680 } },
    { text: "もらいます", offsets: { from: 1680, to: 2100 } },
    { text: "繰り", offsets: { from: 2600, to: 2900 } },
    { text: "返し強く", offsets: { from: 2900, to: 3250 } },
    // 罵 missing from words!
    { text: "られて", offsets: { from: 3360, to: 3700 } },
    { text: "別", offsets: { from: 3800, to: 4050 } },
    { text: "の", offsets: { from: 4050, to: 4140 } },
    { text: "指", offsets: { from: 4140, to: 4260 } },
    // 紋 missing from words!
    { text: "を見つ", offsets: { from: 4380, to: 4620 } },
    { text: "けたんだ", offsets: { from: 4620, to: 5000 } },
    // 海野 both missing from words!
    { text: "さん", offsets: { from: 5600, to: 5900 } }
  ];
  const units = crispAsr.reconcileSegmentWords(rawText, rawWords, true);
  const joined = units.map((u) => u.text).join("");
  assert.equal(joined, rawText);
  assert.ok(units.every((u) => u.end > u.start), "every reconciled word must have strictly positive duration");
});

test("clampLeadingTokenDrift: fixes 19.4s leading CTC token drift while keeping standalone interjections", () => {
  const units = [
    { text: "はい。", start: 40.0, end: 40.4 },
    { text: "あ", start: 46.2, end: 46.32 }, // drifted 19.4s early!
    { text: "の", start: 65.7, end: 65.82 },
    { text: "男", start: 65.82, end: 66.1 },
    { text: "とは", start: 66.1, end: 66.45 },
    { text: "はい", start: 70.0, end: 70.35 }, // real standalone interjection, should stay at 70.0!
    { text: "わかりました。", start: 73.0, end: 73.9 }
  ];
  const clamped = crispAsr.clampLeadingTokenDrift(units, true);
  assert.ok(clamped[1].start >= 65.4 && clamped[1].end === 65.7, `expected drifted あ clamped near 65.7, got ${clamped[1].start}-${clamped[1].end}`);
  assert.equal(clamped[5].start, 70.0, "standalone interjection はい must not be shifted");
});

test("collapseRepetitionLoops: collapses runaway 1-4 char greedy decoding loops without hurting normal text", () => {
  const looped = "あちら" + "の駅".repeat(120) + "に到着しました。" + "お。".repeat(40);
  const cleaned = crispAsr.collapseRepetitionLoops(looped);
  assert.equal(cleaned, "あちらの駅の駅に到着しました。お。お。");
  assert.equal(crispAsr.collapseRepetitionLoops("はいはいはい。"), "はいはいはい。");
});

test("reconcileCrispOutput: Intl.Segmenter avoids mid-word splits, strips leading debris, and syncs sidecar words", () => {
  const crispJson = {
    transcription: [
      {
        text: "・ボンクラなあなたに、いらっしゃいませと言わせたいんだよ。",
        words: [
          { text: "ボ", offsets: { from: 1000, to: 1100 } },
          { text: "ン", offsets: { from: 1100, to: 1200 } },
          { text: "ク", offsets: { from: 1200, to: 1300 } },
          { text: "ラ", offsets: { from: 1300, to: 1400 } },
          { text: "な", offsets: { from: 1400, to: 1500 } },
          { text: "あなた", offsets: { from: 1500, to: 1800 } },
          { text: "に", offsets: { from: 1800, to: 1920 } },
          { text: "いら", offsets: { from: 2050, to: 2220 } },
          { text: "っしゃい", offsets: { from: 2220, to: 2550 } },
          { text: "ませ", offsets: { from: 2550, to: 2800 } },
          { text: "と", offsets: { from: 2800, to: 2900 } },
          { text: "言わ", offsets: { from: 2900, to: 3150 } },
          { text: "せたい", offsets: { from: 3150, to: 3450 } },
          { text: "んだよ", offsets: { from: 3450, to: 3800 } }
        ]
      }
    ]
  };
  const res = crispAsr.reconcileCrispOutput(crispJson, "");
  assert.equal(res.language, "ja");
  assert.ok(res.segments.length >= 1);
  // Leading middle dot stripped cleanly from BOTH cue text and first word
  assert.ok(!res.segments[0].text.startsWith("・"), res.segments[0].text);
  assert.ok(res.segments.map((s) => s.text).join("").includes("ボンクラ"));
  assert.ok(res.segments.map((s) => s.text).join("").includes("いらっしゃいませ"));
  // Sidecar invariant required by server.js::collectCueWordBoundaries
  for (const seg of res.segments) {
    assert.equal(
      seg.words.map((w) => w.text.replace(/\s+/g, "")).join(""),
      seg.text.replace(/\s+/g, ""),
      "cue.words must be 100% text-synchronized with cue.text"
    );
    assert.ok(seg.words.every((w) => w.end > w.start));
  }
});

test("buildAbuttingCrispVadJson: skips dead digital silence, preserves low-amplitude BGM/speech, cuts on energy valleys", () => {
  const dir = makeTempDir("crisp-vad-");
  try {
    const wavPath = path.join(dir, "sample.wav");
    // 0-18s loud speech, 18-19s quiet valley (0.005), 19-34s loud speech, 34-65s dead silence (0.0), 65-75s soft BGM+whisper (0.01)
    writeSyntheticWav(wavPath, [
      { durationS: 18, amplitude: 0.25 },
      { durationS: 1, amplitude: 0.005 },
      { durationS: 15, amplitude: 0.25 },
      { durationS: 31, amplitude: 0.0 },
      { durationS: 10, amplitude: 0.01 }
    ]);
    const built = crispAsr.buildAbuttingCrispVadJson(wavPath);
    const { slices } = built.crispasr_vad;
    assert.ok(built.durationSec >= 74.9 && built.durationSec <= 75.1);
    assert.ok(slices.length >= 3, `expected >=3 active slices, got ${slices.length}`);
    // First cut should land in the 18-19s low-energy valley!
    assert.ok(slices[0].t1_cs >= 1780 && slices[0].t1_cs <= 1920, `expected first cut near 18-19s valley, got ${slices[0].t1_cs}cs`);
    // The 34-65s dead digital silence window should have a dropped slice, while 65-75s soft BGM slice MUST be preserved!
    const lastSlice = slices[slices.length - 1];
    assert.ok(lastSlice.t1_cs >= 7450, "soft BGM/whisper segment at 65-75s must be preserved");
    assert.ok(slices.every((s) => (s.t1_cs - s.t0_cs) <= 2850), "every slice must stay <= 28.5s");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("downloadVerifiedFile: resumes repeatedly on forward-progress network drops and verifies SHA-256", async () => {
  const dir = makeTempDir("crisp-dl-");
  try {
    const payload = Buffer.from("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ");
    const expectedHash = crypto.createHash("sha256").update(payload).digest("hex");
    const destPath = path.join(dir, "model.gguf");
    let calls = 0;

    // Mock a flaky source that delivers 15 bytes per attempt then drops the socket
    const flakyFetchPart = async (_url, partPath, { onStart, onData }) => {
      calls += 1;
      const start = fs.existsSync(partPath) ? fs.statSync(partPath).size : 0;
      onStart?.(start);
      const end = Math.min(payload.length, start + 15);
      const chunk = payload.subarray(start, end);
      fs.appendFileSync(partPath, chunk);
      onData?.(chunk.length);
      if (end < payload.length) {
        throw new Error("socket hang up");
      }
    };

    await crispAsr.downloadVerifiedFile({
      urls: ["https://mirror.example/model.gguf"],
      destPath,
      bytes: payload.length,
      sha256: expectedHash,
      fetchPart: flakyFetchPart
    });

    assert.equal(calls, 5, "should resume on the working mirror across 4 transient drops");
    assert.deepEqual(fs.readFileSync(destPath), payload);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("prepareAsciiPath: creates zero-copy hardlink on Windows for non-ASCII paths", (t) => {
  if (process.platform !== "win32") {
    t.skip("Windows-specific ASCII aliasing");
    return;
  }
  const dir = makeTempDir("crisp-ascii-");
  const cnDir = path.join(dir, "AI字幕工坊");
  const workDir = path.join(dir, "work");
  fs.mkdirSync(cnDir, { recursive: true });
  fs.mkdirSync(workDir, { recursive: true });
  try {
    const src = path.join(cnDir, "测试音频_示例.wav");
    fs.writeFileSync(src, "wav-data");
    const aliased = crispAsr.prepareAsciiPath(src, workDir, "audio.wav");
    assert.equal(crispAsr.hasNonAscii(aliased), false);
    assert.equal(fs.readFileSync(aliased, "utf8"), "wav-data");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("parseCrispAsrDiagnostics: extracts real Apple Silicon GPU name from macOS Metal diagnostics", () => {
  const sample = [
    "  registered backends: 3",
    "    [0] MTL (devices: 1)",
    "  registered devices : 3",
    "    [0] gpu    name=MTL0 desc=Apple M2 Pro mem=12288/12288 MiB id=?",
    "    [1] accel  name=BLAS desc=Accelerate mem=0/0 MiB id=?",
    "    [2] cpu    name=CPU desc=Apple M2 Pro mem=16384/16384 MiB id=?"
  ].join("\n");
  const devices = crispAsr.parseCrispAsrDiagnostics(sample);
  assert.equal(devices.length, 1);
  assert.equal(devices[0].backend, "metal");
  assert.equal(devices[0].name, "Apple M2 Pro");
  assert.equal(devices[0].uma, true);
});

test("runtimeStatus on darwin does not synchronously run --diagnostics (avoids 25s Metal shader compile blocking status)", () => {
  const dir = makeTempDir("crisp-mac-status-");
  try {
    const binDir = path.join(dir, "bin", "crispasr", crispAsr.CRISPASR_VERSION, "default");
    fs.mkdirSync(binDir, { recursive: true });
    // A fake binary that fails loudly if executed synchronously.
    const fakeBin = path.join(binDir, "crispasr");
    fs.writeFileSync(fakeBin, "#!/bin/sh\necho SHOULD_NOT_RUN >&2\nexit 99\n");
    fs.chmodSync(fakeBin, 0o755);
    let probed = false;
    const status = crispAsr.runtimeStatus(dir, {
      platform: "darwin",
      arch: "arm64",
      probe: true,
      probeDevices: () => {
        probed = true;
        return [];
      }
    });
    assert.equal(probed, false, "darwin status check must not spawn --diagnostics synchronously");
    assert.equal(status.installed, true);
    assert.equal(status.preferredBackend, "metal");
    assert.equal(status.devices.length, 1);
    assert.equal(status.devices[0].backend, "metal");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("overlapping status checks share a nonblocking Vulkan probe and update the inference cache", async () => {
  const dir = makeTempDir();
  try {
    const vk = path.join(dir, "crispasr.exe");
    fs.writeFileSync(vk, "");
    let calls = 0;
    let finish;
    const execFile = (binary, args, options, callback) => {
      assert.equal(binary, vk);
      assert.deepEqual(args, ["--diagnostics"]);
      assert.equal(options.windowsHide, true);
      calls++;
      finish = callback;
    };
    const a = crispAsr.refreshCrispAsrDevices(vk, { execFile });
    const b = crispAsr.refreshCrispAsrDevices(vk, { execFile });
    assert.equal(calls, 1);
    finish(null, "", "ggml_vulkan: 0 = Discrete | uma: 0");
    const devices = await a;
    assert.equal(devices[0].backend, "vulkan");
    assert.deepEqual(await b, devices);
    assert.deepEqual(crispAsr.probeCrispAsrDevices(vk, { spawnSync: () => ({ stdout: "" }) }), devices);
    const retry = crispAsr.refreshCrispAsrDevices(vk, { execFile });
    assert.equal(calls, 2);
    finish(new Error("timeout"));
    assert.deepEqual(await retry, []);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("Windows explicit GPU uses the preferred adapter and never silently retries on CPU", async () => {
  const dir = makeTempDir("crisp-win-gpu-");
  try {
    const binDir = path.join(dir, "bin", "crispasr", crispAsr.CRISPASR_VERSION);
    for (const variant of ["vulkan", "cpu"]) {
      fs.mkdirSync(path.join(binDir, variant), { recursive: true });
      fs.writeFileSync(path.join(binDir, variant, "crispasr.exe"), "");
    }
    const vk = path.join(binDir, "vulkan", "crispasr.exe");
    const model = crispAsr.getCrispAsrModel("cohere-2-q5_k");
    const file = crispAsr.modelFilePath(dir, model);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, "");
    fs.truncateSync(file, model.bytes);
    const audioPath = path.join(dir, "sample.wav");
    writeSyntheticWav(audioPath, [{ durationS: 1, amplitude: 0.2 }]);
    const probe = stdout => crispAsr.probeCrispAsrDevices(vk, { refresh: true, spawnSync: () => ({ stdout }) });
    probe("ggml_vulkan: 0 = Integrated | uma: 1\nggml_vulkan: 1 = Discrete | uma: 0");
    const calls = [];
    const run = device => crispAsr.runCrispAsrTranscribe({
      dataDir: dir, audioPath, device, modelId: model.id, platform: "win32",
      transcriptPath: path.join(dir, "out.srt"), transcriptJsonPath: path.join(dir, "out.json"),
      spawn(binary, args) {
        calls.push({ binary, args });
        throw new Error("injected failure");
      }
    });
    await assert.rejects(run("gpu"), /GPU 识别失败/);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].binary, vk);
    assert.deepEqual(calls[0].args.slice(0, 4), ["-dev", "1", "--gpu-backend", "vulkan"]);
    calls.length = 0;
    await assert.rejects(run("auto"), /injected failure/);
    assert.deepEqual(calls.map(call => path.basename(path.dirname(call.binary))), ["vulkan", "cpu"]);
    probe("");
    calls.length = 0;
    await assert.rejects(run("gpu"), /未检测到可用的 GPU/);
    assert.equal(calls.length, 0);
    fs.unlinkSync(path.join(binDir, "cpu", "crispasr.exe"));
    await assert.rejects(run("cpu"), /injected failure/);
    assert.equal(calls[0].binary, vk);
    assert.ok(calls[0].args.includes("-ng"));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("runCrispAsrTranscribe on darwin: honors cpu with -ng, falls back from Metal to CPU, uses detached group, filters step-graph spam", async () => {
  const dir = makeTempDir("crisp-mac-run-");
  try {
    const binDir = path.join(dir, "bin", "crispasr", crispAsr.CRISPASR_VERSION, "default");
    const modelDir = path.join(dir, "models", "cohere-asr");
    fs.mkdirSync(binDir, { recursive: true });
    fs.mkdirSync(modelDir, { recursive: true });
    const fakeBin = path.join(binDir, "crispasr");
    fs.writeFileSync(fakeBin, "");
    const model = crispAsr.getCrispAsrModel("cohere-2-q5_k");
    const fakeModel = path.join(modelDir, model.file);
    fs.writeFileSync(fakeModel, "");
    fs.truncateSync(fakeModel, model.bytes);

    const wavPath = path.join(dir, "sample.wav");
    writeSyntheticWav(wavPath, [{ durationS: 2, amplitude: 0.25 }]);

    const { EventEmitter } = require("node:events");
    const makeFakeSpawn = ({ failMetal = false, diagnostics = [] } = {}) => {
      const calls = [];
      const spawn = (_binary, args, spawnOpts) => {
        calls.push({ args, spawnOpts });
        const child = new EventEmitter();
        child.stdout = new EventEmitter();
        child.stderr = new EventEmitter();
        setImmediate(() => {
          const isCpu = args.includes("-ng");
          child.kill = signal => { calls.at(-1).killed = signal; };
          for (const line of diagnostics) child.stderr.emit("data", Buffer.from(line));
          if (failMetal && !isCpu) {
            child.stderr.emit("data", Buffer.from("ggml_metal: command buffer failed\n"));
            child.emit("close", 1, null);
            return;
          }
          child.stderr.emit(
            "data",
            Buffer.from(
              "crispasr_metal_pipeline_cache_open: pipeline cache created: /tmp/Apple.archive\n" +
              "cohere_v2: step-graph cache ACTIVE — built bucket Lk=16 (width=16, 1 built)\n" +
              "crispasr: transcribed 2.0s audio in 0.10s (20.0x realtime)\n"
            )
          );
          const ofIdx = args.indexOf("-of");
          const outPrefix = args[ofIdx + 1];
          fs.writeFileSync(
            `${outPrefix}.json`,
            JSON.stringify({
              transcription: [{ text: "こんにちは。", words: [{ text: "こんにちは", offsets: { from: 100, to: 900 } }] }]
            })
          );
          child.emit("close", 0, null);
        });
        return child;
      };
      return { calls, spawn };
    };

    // 1) Explicit CPU on darwin must pass -ng and report backend=cpu.
    const cpuHarness = makeFakeSpawn();
    const cpuLogs = [];
    const cpuRes = await crispAsr.runCrispAsrTranscribe({
      dataDir: dir,
      audioPath: wavPath,
      modelId: "cohere-2-q5_k",
      language: "ja",
      device: "cpu",
      transcriptPath: path.join(dir, "cpu.srt"),
      transcriptJsonPath: path.join(dir, "cpu.segments.json"),
      onLog: (line) => cpuLogs.push(line),
      spawn: cpuHarness.spawn,
      platform: "darwin"
    });
    assert.equal(cpuHarness.calls.length, 1);
    assert.ok(cpuHarness.calls[0].args.includes("-ng"), "CPU mode on darwin must pass -ng");
    assert.ok(cpuHarness.calls[0].args.includes("-ck"), "must pass -ck 28 to match vad-import chunk_cs");
    assert.equal(cpuHarness.calls[0].spawnOpts.detached, true, "POSIX child must run in its own process group");
    assert.equal(cpuRes.backend, "cpu");
    assert.ok(!cpuLogs.some((line) => /step-graph cache ACTIVE/i.test(line)), "step-graph cache spam must be suppressed");
    assert.ok(cpuLogs.some((line) => /Apple Metal/.test(line) && /着色器|初始化/.test(line)), "first-run Metal cache creation should log a friendly hint");

    // 2) Auto on darwin tries Metal first and falls back to CPU (-ng) on failure.
    const fbHarness = makeFakeSpawn({ failMetal: true });
    const fbRes = await crispAsr.runCrispAsrTranscribe({
      dataDir: dir,
      audioPath: wavPath,
      modelId: "cohere-2-q5_k",
      language: "ja",
      device: "auto",
      transcriptPath: path.join(dir, "fb.srt"),
      transcriptJsonPath: path.join(dir, "fb.segments.json"),
      spawn: fbHarness.spawn,
      platform: "darwin"
    });
    assert.equal(fbHarness.calls.length, 2);
    assert.equal(fbHarness.calls[0].args.includes("-ng"), false);
    assert.equal(fbHarness.calls[1].args.includes("-ng"), true);
    assert.equal(fbRes.backend, "cpu");
    assert.match(fbRes.warning || "", /回退/);

    const forced = makeFakeSpawn({ failMetal: true });
    await assert.rejects(crispAsr.runCrispAsrTranscribe({
      dataDir: dir, audioPath: wavPath, modelId: model.id, device: "gpu",
      transcriptPath: path.join(dir, "force.srt"), transcriptJsonPath: path.join(dir, "force.json"),
      spawn: forced.spawn, platform: "darwin"
    }), /GPU 识别失败/);
    assert.equal(forced.calls.length, 1);
    assert.ok(forced.calls[0].args.includes("metal"));

    // v0.8.57 can log a CPU backend and still write valid JSON and exit 0.
    // Fragment the verdict, then push it past the diagnostic tail buffer.
    const diagnostics = ["cohere_v2: encoder 48 x d=1280, decoder 8 x d=1024, backend C", "PU\r\n", "x".repeat(18000) + "\n"];
    const run = (device, harness) => crispAsr.runCrispAsrTranscribe({
      dataDir: dir, audioPath: wavPath, modelId: model.id, device, language: "ja",
      transcriptPath: path.join(dir, "report.srt"), transcriptJsonPath: path.join(dir, "report.json"),
      spawn: harness.spawn, platform: "darwin"
    });
    const implicit = makeFakeSpawn({ diagnostics });
    const report = await run("auto", implicit);
    assert.equal(implicit.calls.length, 1);
    assert.equal(implicit.calls[0].killed, undefined);
    assert.equal(report.backend, "cpu");
    assert.match(report.deviceLabel, /CPU/);
    assert.match(report.warning, /回退到 CPU/);
    const sidecar = path.join(dir, "report.json");
    assert.equal(JSON.parse(fs.readFileSync(sidecar)).backend, "cpu");
    const strict = makeFakeSpawn({ diagnostics });
    fs.writeFileSync(sidecar, "preserve prior transcript");
    await assert.rejects(run("gpu", strict), /实际使用了 CPU/);
    assert.equal(strict.calls.length, 1);
    assert.equal(strict.calls[0].killed, "SIGTERM");
    assert.equal(fs.readFileSync(sidecar, "utf8"), "preserve prior transcript");
    const metal = makeFakeSpawn({ diagnostics: [
      "cohere_v2: extra buffer type 'CPU_REPACK'\ncohere_v2: options: cpu_blas=1\n",
      "cohere_v2: encoder 48 x d=1280, decoder 8 x d=1024, backend MTL0\n"
    ] });
    assert.equal((await run("gpu", metal)).backend, "metal");
    assert.equal(metal.calls[0].killed, undefined);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("collapseRepetitionLoops: collapses long repeated phrases and stuttering clause tails while keeping double emphasis", () => {
  const phrase = "無実の青年のために、ご協力よろしくお願いします。";
  const tail = "無実の青年のために、無実の。無実の無実の、無実の。無実の青年の。無実の。無実の。無実の青年の。無実の。無実の。";
  const cleaned = crispAsr.collapseRepetitionLoops("前置きです。" + phrase.repeat(9) + tail);
  assert.ok(cleaned.startsWith("前置きです。"), cleaned);
  assert.ok(cleaned.includes(phrase), cleaned);
  assert.ok(cleaned.length < 110, `expected runaway phrase loop + stutter tail collapsed, got len=${cleaned.length}: ${cleaned}`);
  // Normal double emphasis stays intact.
  assert.equal(crispAsr.collapseRepetitionLoops("お願いします。お願いします。"), "お願いします。お願いします。");
});

test("reconcileCrispOutput: splits long CTC-failed segments (words=[]) proportionally and clamps tiny 20s interjections", () => {
  const crispJson = {
    transcription: [
      {
        offsets: { from: 1540100, to: 1565650 },
        text: "自動ドアが開かないこともよくあった。法廷で再び私と相まみえるとして、今頃震え上がり失禁し泣きながらママを呼んでいることだろうフフ",
        words: []
      },
      {
        offsets: { from: 1621700, to: 1644450 },
        text: "アハハ",
        words: []
      }
    ]
  };
  const res = crispAsr.reconcileCrispOutput(crispJson, "ja");
  const firstGroup = res.segments.filter((s) => s.start < 1600);
  const secondGroup = res.segments.filter((s) => s.start >= 1600);
  assert.ok(firstGroup.length >= 2, `64-char CTC-failed segment should split into readable cues, got ${firstGroup.length}`);
  assert.ok(firstGroup.every((s) => s.text.length <= 32), `each split cue should stay readable: ${firstGroup.map((s) => s.text).join(" | ")}`);
  assert.equal(firstGroup.map((s) => s.text).join(""), crispJson.transcription[0].text, "full text conserved");
  assert.equal(secondGroup.length, 1);
  assert.ok(secondGroup[0].end - secondGroup[0].start <= 4.0, `tiny 3-char laughter must not stay on screen for 22.8s, got ${(secondGroup[0].end - secondGroup[0].start).toFixed(1)}s`);
  for (const seg of res.segments) {
    assert.equal(
      seg.words.map((w) => w.text.replace(/\s+/g, "")).join(""),
      seg.text.replace(/\s+/g, ""),
      "cue.words stays synchronized with cue.text"
    );
  }
});

test("reconcileCrispOutput: pulls trailing non-starter CTC drift back across silence without harming real starters like でも", () => {
  // Alignment regression: missing Kanji 鴨 caused CTC to drag trailing も across a
  // 4.96s silence onto 鴨's frames (537.64-538.04). Negative control: でも after
  // a 2.5s silence must stay at 13.10s.
  const crispJson = {
    transcription: [
      {
        text: "そうですでもそれは違います。",
        words: [
          { text: "そう", offsets: { from: 10000, to: 10300 } },
          { text: "です", offsets: { from: 10300, to: 10600 } },
          { text: "で", offsets: { from: 13100, to: 13180 } },
          { text: "も", offsets: { from: 13180, to: 13260 } },
          { text: "それ", offsets: { from: 13260, to: 13500 } },
          { text: "は", offsets: { from: 13500, to: 13580 } },
          { text: "違います", offsets: { from: 13580, to: 14100 } }
        ]
      },
      {
        text: "あっどうも鴨は大丈夫でございますか",
        words: [
          { text: "あ", offsets: { from: 531320, to: 531400 } },
          { text: "っ", offsets: { from: 531400, to: 531480 } },
          { text: "どう", offsets: { from: 532360, to: 532680 } },
          { text: "も", offsets: { from: 537640, to: 538040 } },
          // 鴨 missing from CTC vocab
          { text: "は", offsets: { from: 538040, to: 538360 } },
          { text: "大", offsets: { from: 538360, to: 538680 } },
          { text: "丈", offsets: { from: 538680, to: 538920 } },
          { text: "夫", offsets: { from: 538920, to: 539000 } },
          { text: "で", offsets: { from: 539000, to: 539080 } },
          { text: "ございます", offsets: { from: 539400, to: 539640 } },
          { text: "か", offsets: { from: 539640, to: 539960 } }
        ]
      }
    ]
  };
  const res = crispAsr.reconcileCrispOutput(crispJson, "ja");
  const texts = res.segments.map((s) => s.text);
  // Negative control preserved:
  assert.ok(texts.includes("そうです"), `expected そうです intact, got ${JSON.stringify(texts)}`);
  assert.ok(texts.includes("でもそれは違います。"), `expected でもそれは違います。 intact, got ${JSON.stringify(texts)}`);
  // Trailing drift fixed: どうも stays together near 532.36s, 鴨は... starts cleanly at 537.64s!
  const doumo = res.segments.find((s) => s.text === "どうも");
  assert.ok(doumo, `expected どうも to stay whole, got ${JSON.stringify(texts)}`);
  assert.ok(doumo.start >= 532.3 && doumo.end <= 533.1, `expected どうも near 532.36-532.92s, got ${doumo.start}-${doumo.end}`);
  const kamo = res.segments.find((s) => s.text.startsWith("鴨は"));
  assert.ok(kamo, `expected next cue to start cleanly with 鴨は, got ${JSON.stringify(texts)}`);
  assert.ok(Math.abs(kamo.start - 537.64) < 0.05, `expected 鴨は to inherit vacated 537.64s start, got ${kamo.start}`);
  for (const seg of res.segments) {
    assert.equal(seg.words.map((w) => w.text).join(""), seg.text);
  }
});

test("reconcileCrispOutput: does not split mid-word okurigana across a 0.40s pause (行|い) or strand trailing particle (って)", () => {
  const crispJson = {
    transcription: [
      {
        text: "もう休んだ方がいいのかなって",
        words: [
          { text: "もう", offsets: { from: 302440, to: 302680 } },
          { text: "休", offsets: { from: 302680, to: 302760 } },
          { text: "んだ", offsets: { from: 302760, to: 303320 } },
          { text: "方が", offsets: { from: 303320, to: 303560 } },
          { text: "いいの", offsets: { from: 303560, to: 303880 } },
          { text: "かな", offsets: { from: 303880, to: 304120 } },
          { text: "って", offsets: { from: 304440, to: 304600 } } // 0.32s pause
        ]
      },
      {
        text: "円高進行による売買を行い、その収入が減少してきました",
        words: [
          { text: "円", offsets: { from: 435840, to: 436160 } },
          { text: "高", offsets: { from: 436160, to: 436240 } },
          { text: "進行", offsets: { from: 436240, to: 436640 } },
          { text: "による", offsets: { from: 436640, to: 436800 } },
          { text: "売買を", offsets: { from: 436800, to: 437200 } },
          { text: "行", offsets: { from: 437200, to: 437280 } },
          { text: "い", offsets: { from: 437680, to: 437760 } }, // 0.40s pause inside 行い
          { text: "その", offsets: { from: 437760, to: 438000 } },
          { text: "収入が", offsets: { from: 438000, to: 438400 } },
          { text: "減少", offsets: { from: 438400, to: 438800 } },
          { text: "してきました", offsets: { from: 438800, to: 438960 } }
        ]
      }
    ]
  };
  const res = crispAsr.reconcileCrispOutput(crispJson, "ja");
  const texts = res.segments.map((s) => s.text);
  assert.ok(texts.includes("もう休んだ方がいいのかなって"), `expected って kept attached, got ${JSON.stringify(texts)}`);
  assert.ok(texts.some((t) => t.includes("行い、")), `expected 行い、 never split across 行|い, got ${JSON.stringify(texts)}`);
  for (const seg of res.segments) {
    assert.equal(seg.words.map((w) => w.text).join(""), seg.text);
  }
});

test("collapseRepetitionLoops preserves distinct clauses with a common opening and original separators", () => {
  for (const input of ["今日は晴れ。今日は休み。今日は誕生日。今日は早く帰る。", "我想唱歌，我想跳舞，我想画画，我想回家。", "早上出发。\n今天来了。今天走了。今天晴天。今天下雨。"]) {
    assert.equal(crispAsr.collapseRepetitionLoops(input), input);
  }
  const repeated = "今日は晴れ。今日は晴れ。今日は雨。今日は晴れ。今日は曇り。今日は晴れ。";
  assert.ok(crispAsr.collapseRepetitionLoops(repeated).includes("今日は曇り。"));
});

test("Cohere retry is optional, bounded to a second pass and falls back on invalid or risky output", async t => {
  const dir = makeTempDir("crisp-retry-");
  t.after(() => fs.rmSync(dir, { recursive:true, force:true }));
  const bin = path.join(dir,"bin","crispasr",crispAsr.CRISPASR_VERSION,"default","crispasr");
  const model = crispAsr.getCrispAsrModel("cohere-2-q5_k");
  const file = path.join(dir,"models","cohere-asr",model.file);
  for (const f of [bin,file]) {
    fs.mkdirSync(path.dirname(f),{recursive:true});
    fs.writeFileSync(f,"");
  }
  fs.truncateSync(file,model.bytes);
  const audioPath = path.join(dir,"sample.wav");
  writeSyntheticWav(audioPath,[{ durationS:20, amplitude:0.25 }]);
  const part = (text, from, to) => ({text,offsets:{from,to},words:[{text,offsets:{from,to}}]});
  const original = part("出発。",1000,1800);
  const better = [original,part("もうすぐ着きます。",12000,13500)];
  async function run(name, retryWindows, retry, base=[original]) {
    const calls = [], transcriptPath = path.join(dir,name+".srt");
    let cancelled = false;
    const result = crispAsr.runCrispAsrTranscribe({
      dataDir:dir,modelId:model.id,language:name==="mixed"?"zh":"ja",platform:"darwin",device:"cpu",audioPath,
      transcriptPath, transcriptJsonPath: transcriptPath+".json",retryWindows,
      isCancelled:()=>cancelled,
      spawn(binary,args) {
        const { EventEmitter } = require("node:events");
        const child = new EventEmitter();
        const vad = JSON.parse(fs.readFileSync(args[args.indexOf("--vad-import")+1])).crispasr_vad;
        const out = args[args.indexOf("-of")+1];
        const second = calls.length > 0;
        calls.push({binary,args,vad,out});
        setImmediate(()=>{
          cancelled = second && name === "cancel";
          fs.writeFileSync(out+".json",JSON.stringify({transcription:second?retry:base}));
          child.emit("close",second && name === "error" ? 1 : 0);
        });
        return child;
      }
    });
    if (name === "cancel") {
      await assert.rejects(result, err=>err.cancelled === true);
      assert.equal(fs.existsSync(transcriptPath),false);
      return;
    }
    await result;
    assert.equal(calls.length, retryWindows === true && name !== "dense" && name !== "unaligned" ? 2 : 1, name);
    if (calls.length === 2) {
      const [a,b] = calls;
      assert.equal(a.binary,b.binary);
      assert.ok(b.args.includes("-ng"));
      assert.notEqual(a.out,b.out);
      assert.equal(b.vad.num_slices,2);
      assert.equal(b.vad.slices[0].end,b.vad.slices[1].start);
      assert.equal(b.vad.slices[0].t1_cs,b.vad.slices[1].t0_cs);
      assert.equal(b.vad.slices[1].end,a.vad.slices[0].end);
    }
    return fs.readFileSync(transcriptPath,"utf8");
  }
  const unchanged = await run("default",undefined,better);
  assert.match(await run("better",true,better),/もうすぐ着きます/);
  for (const [name,retry] of [
    ["error",better],["partial",[original]],["order",[...better].reverse()],
    ["lost",[part("出発しました。",4000,4900),better[1]]],
    ["language",[original,part("Ladies and gentlemen.",12000,13000)]],
    ["loop",[original,part("本日は晴れ。".repeat(10),12000,14500)]],
    ["changed",[part("知らない。",1000,1800),better[1]]]
  ]) assert.equal(await run(name,true,retry),unchanged,name);
  const intro = part("出发。",1000,1800);
  const mixed = await run("mixed",true,[intro,part("请打开 Chrome 浏览器。",12000,14500)],[intro]);
  assert.match(mixed,/Chrome/);
  const empty = { text:"", offsets:{from:0,to:20000} };
  // No transcript is produced when a silent window yields only a tiny sound.
  await assert.rejects(run("noise",true,[part("あっ!",1400,1600),{text:"",offsets:{from:10000,to:20000}}],[empty]),
    /未识别出有效字幕/);
  const last = part("到着。",17000,17800);
  const sparse = { ...part("出発。到着。",1000,17800), words:[...original.words,...last.words] };
  const filled = await run("infill",true,[part("出発。新しい歌詞。",1000,7000), last],[sparse]);
  assert.doesNotMatch(filled,/新しい歌詞/);
  await run("dense",true,better,[part("ご一緒にこのまま目的地まで行きましょう。",1000,9000)]);
  await run("unaligned",true,better,better);
  await run("cancel",true,better);
});

test("a shrinking tail after a phrase loop must not bring the repeated full phrase back", () => {
  const fragment = "大切な友人のために、";
  const input = (fragment + "連絡します。").repeat(5) + "連絡を、大切な、大切な友人の、大切な友人のために、大切な、大切な友人のために。";
  const output = crispAsr.collapseRepetitionLoops(input);
  assert.equal(output.split("大切な友人のために").length - 1, 2);
  assert.ok(output.includes("連絡を、"));
});

test("one missing or silent retry slice must not discard other complete time-aligned pairs", async t => {
  const {EventEmitter} = require("node:events");
  const dir = makeTempDir("crisp-retry-pairs-");
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const model = crispAsr.getCrispAsrModel("cohere-2-q5_k");
  const file = crispAsr.modelFilePath(dir,model);
  const bin = path.join(dir,"bin","crispasr",crispAsr.CRISPASR_VERSION,"default","crispasr");
  for (const f of [bin,file]) {
    fs.mkdirSync(path.dirname(f),{recursive:true});
    fs.writeFileSync(f,"");
  }
  fs.truncateSync(file,model.bytes);
  const audioPath = path.join(dir,"sample.wav");
  writeSyntheticWav(audioPath,[{durationS:51,amplitude:0.25}]);
  for (const issue of ["omitted","zero","duplicate"]) {
    const transcriptPath=path.join(dir,issue+".srt");
    let calls=0;
    await crispAsr.runCrispAsrTranscribe({
      dataDir:dir,modelId:model.id,language:"ja",platform:"darwin",device:"cpu",audioPath,
      transcriptPath,transcriptJsonPath:transcriptPath+".json",retryWindows:true,
      spawn(binary,args){
        const child=new EventEmitter();
        const {slices}=JSON.parse(fs.readFileSync(args[args.indexOf("--vad-import")+1])).crispasr_vad;
        const retry=++calls===2;
        const rows=slices.map((slice,i)=>{
          const from=slice.t0_cs*10+600;
          const text=retry && i%2 ? (i===1?"前の追加。":"後の追加。") : "出発。";
          const offsets={from,to:from+900};
          return {text,offsets,words:[{text,offsets}]};
        });
        if (retry && issue==="omitted") rows.splice(1,1);
        if (retry && issue==="zero") rows[1]={text:"",offsets:{from:0,to:0}};
        if (retry && issue==="duplicate") rows.splice(1,0,rows[0]);
        fs.writeFileSync(args[args.indexOf("-of")+1]+".json",JSON.stringify({transcription:rows}));
        setImmediate(()=>child.emit("close",0,null));
        return child;
      }
    });
    assert.equal(calls,2);
    const result=fs.readFileSync(transcriptPath,"utf8");
    assert.doesNotMatch(result,/前の追加/,issue);
    assert.match(result,/後の追加/,issue);
  }
});

test("a long first clause cannot turn three short clauses into a stutter group", () => {
  const text="今天我们将在同一个地方一起参加这个特别的活动。今天。今天。今天。";
  assert.equal(crispAsr.collapseRepetitionLoops(text),text);
});
