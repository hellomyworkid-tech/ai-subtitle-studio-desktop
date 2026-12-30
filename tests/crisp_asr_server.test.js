const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "crisp-asr-server-test-"));
process.env.APP_DATA_DIR = DATA_DIR;
process.env.APP_SETTINGS_DIR = DATA_DIR;
process.env.SUBTITLE_NO_LISTEN = "1";

const server = require("../server.js");
const crispAsr = require("../crisp-asr.js");

test("normalizeAsrConfig and sanitizeAppSettings accept chineseEngine=cohere and cohereModel", () => {
  const cfg = server.normalizeAsrConfig({
    chineseEngine: "cohere",
    cohereModel: "cohere-2-q4_k",
    language: "ja"
  });
  assert.equal(cfg.chineseEngine, "cohere");
  assert.equal(cfg.cohereModel, "cohere-2-q4_k");
  assert.equal(cfg.language, "ja");

  const fallbackCfg = server.normalizeAsrConfig({
    chineseEngine: "cohere",
    cohereModel: "unknown-model"
  });
  assert.equal(fallbackCfg.cohereModel, crispAsr.defaultCrispAsrModelId());

  const sanitized = server.sanitizeAppSettings({
    asr: { chineseEngine: "cohere", cohereModel: "cohere-2-nano-q8_0" }
  });
  assert.equal(sanitized.asr.chineseEngine, "cohere");
  assert.equal(sanitized.asr.cohereModel, "cohere-2-nano-q8_0");
});

test("Cohere GPU is independent of CUDA and older CPU settings are preserved", () => {
  const cfg = { chineseEngine: "cohere", language: "en", device: "gpu" };
  assert.equal(server.normalizeAsrConfig(cfg).requestedDevice, "gpu");
  assert.notEqual(server.normalizeAsrConfig({ device: "gpu", chineseEngine: "whisper" }).requestedDevice, "gpu");
  const asr = server.sanitizeAppSettings({ asr: { device: "cuda", cohereDevice: "gpu" } }).asr;
  assert.equal(asr.device, "cuda");
  assert.equal(asr.cohereDevice, "gpu");
  assert.equal(server.sanitizeAppSettings({ asr: { device: "cpu" } }).asr.cohereDevice, "cpu");
  assert.equal(server.sanitizeAppSettings({ asr: { cohereDevice: "cuda" } }).asr.cohereDevice, "auto");
});

test("getCrispAsrStatus reports runtime, pinned models, and 14 supported languages", async () => {
  const status = await server.getCrispAsrStatus();
  assert.equal(status.runtime.version, crispAsr.CRISPASR_VERSION);
  assert.equal(status.runtime.installed, false);
  assert.equal(status.models.length, crispAsr.COHERE_GGUF_MODELS.length);
  assert.ok(status.supportedLanguages.includes("ja"));
  assert.ok(status.supportedLanguages.includes("en"));
  assert.ok(status.supportedLanguages.includes("zh"));
  assert.equal(status.supportedLanguages.length, 14);
});

test("canOverlapDiarizationWithAsr allows Vulkan GPU ASR + CPU diarization", async () => {
  const prev = process.env.SUBTITLE_OVERLAP_DIARIZATION;
  delete process.env.SUBTITLE_OVERLAP_DIARIZATION;
  try {
    const canOverlap = await server.canOverlapDiarizationWithAsr(
      { diarizationEngine: "funasr" },
      "vulkan"
    );
    assert.equal(canOverlap, true);
  } finally {
    if (prev !== undefined) {
      process.env.SUBTITLE_OVERLAP_DIARIZATION = prev;
    }
  }
});

test("reconcileCrispOutput sidecar feeds cleanly into splitSegmentsAtSpeakerTurns and splitSegmentsForReadability", () => {
  const crispJson = {
    transcription: [
      {
        text: "ちゃんと弁償してもらいます。繰り返し強く罵られて、もう我慢できないんです。",
        words: [
          { text: "ちゃんと", offsets: { from: 1000, to: 1300 } },
          { text: "弁", offsets: { from: 1300, to: 1450 } },
          // 償 dropped by CTC vocab
          { text: "して", offsets: { from: 1550, to: 1750 } },
          { text: "もらいます", offsets: { from: 1750, to: 2200 } },
          { text: "毎日", offsets: { from: 3000, to: 3350 } },
          { text: "のように", offsets: { from: 3350, to: 3750 } },
          // 罵 dropped by CTC vocab
          { text: "られて", offsets: { from: 3900, to: 4250 } },
          { text: "もう", offsets: { from: 4550, to: 4750 } },
          { text: "我慢", offsets: { from: 4750, to: 5050 } },
          { text: "できないんです", offsets: { from: 5050, to: 5750 } }
        ]
      }
    ]
  };
  const reconciled = crispAsr.reconcileCrispOutput(crispJson, "ja");
  const sidecar = {
    schema: "ai-subtitle-studio.transcript.v1",
    engine: "cohere-crispasr",
    sentenceMode: true,
    language: "ja",
    segments: reconciled.segments,
    words: reconciled.words,
    speakerTurns: [
      { start: 0.9, end: 2.4, speaker: 0 },
      { start: 2.9, end: 5.9, speaker: 1 }
    ]
  };
  const srtSegments = reconciled.segments.map((s) => ({
    index: s.id,
    start: crispAsr.formatSrtTimestamp(s.start),
    end: crispAsr.formatSrtTimestamp(s.end),
    sourceText: s.text
  }));
  const speakerSplit = server.splitSegmentsAtSpeakerTurns(srtSegments, sidecar);
  assert.ok(Array.isArray(speakerSplit) && speakerSplit.length >= 2);
  const full = speakerSplit.map((s) => s.sourceText).join("");
  assert.ok(full.includes("弁償"));
  assert.ok(full.includes("罵られて"));

  const readable = server.splitSegmentsForReadability(speakerSplit, { sidecar, language: "ja" });
  assert.ok(Array.isArray(readable) && readable.length >= 2);
});

test("experimental Cohere retry only accepts explicit true in both configuration paths", () => {
  for (const value of [undefined, "false", "true", false, true]) {
    const cfg = { chineseEngine: "cohere", cohereRetryWindows: value };
    assert.equal(server.normalizeAsrConfig(cfg).cohereRetryWindows, value === true);
    assert.equal(server.sanitizeAppSettings({ asr:cfg }).asr.cohereRetryWindows, value === true);
  }
});
