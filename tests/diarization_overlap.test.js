// Speaker diarization overlapping ASR (P2-9).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-diarization-overlap-test-"));
process.env.APP_DATA_DIR = DATA_DIR;
delete process.env.SUBTITLE_OVERLAP_DIARIZATION;

const { canOverlapDiarizationWithAsr, attachSpeakerDiarization } = require("../server.js");

const vram = (freeMiB) => ({ queryFreeGpuMemoryMiB: async () => freeMiB });

test("overlap decision: GPU ASR + CPU diarization yes, CPU ASR never, GPU diarization only with ample VRAM", async () => {
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "funasr" }, "cuda", vram(NaN)), true, "cam++ on CPU never touches VRAM");
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "funasr" }, "cpu", vram(16000)), false, "both on the CPU");
  const pyannoteOnGpu = { resolveDiarizationDevice: () => "cuda" };
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "pyannote" }, "cuda", { ...pyannoteOnGpu, ...vram(14000) }), true);
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "pyannote" }, "cuda", { ...pyannoteOnGpu, ...vram(6600) }), false, "8 GB card stays sequential");
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "pyannote" }, "cuda", { ...pyannoteOnGpu, ...vram(NaN) }), false, "unknown VRAM stays sequential");
  assert.equal(
    await canOverlapDiarizationWithAsr({ diarizationEngine: "pyannote" }, "cuda", { resolveDiarizationDevice: () => "cpu", ...vram(NaN) }),
    true,
    "pyannote on CPU next to GPU ASR"
  );
});

test("overlap decision: SUBTITLE_OVERLAP_DIARIZATION forces it off or on", async (t) => {
  t.after(() => {
    delete process.env.SUBTITLE_OVERLAP_DIARIZATION;
  });
  process.env.SUBTITLE_OVERLAP_DIARIZATION = "0";
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "funasr" }, "cuda", vram(16000)), false);
  process.env.SUBTITLE_OVERLAP_DIARIZATION = "1";
  assert.equal(await canOverlapDiarizationWithAsr({ diarizationEngine: "funasr" }, "cpu", vram(0)), true);
});

test("attachSpeakerDiarization collects the overlapped turns instead of running diarization again", async () => {
  const transcriptJsonPath = path.join(DATA_DIR, "overlap.segments.json");
  fs.writeFileSync(transcriptJsonPath, JSON.stringify({
    schema: "ai-subtitle-studio.transcript.v1",
    sentenceMode: true,
    segments: [
      { id: 1, start: 0, end: 2, text: "海野さん" },
      { id: 2, start: 2.5, end: 4, text: "ずっと待ってます" }
    ]
  }));
  const turns = [{ start: 0, end: 2.2, speaker: 0 }, { start: 2.3, end: 4.2, speaker: 1 }];
  // asrConfig.diarizationEngine is bogus: running diarization here would fail
  // loudly; the pending turns must be used as they are.
  await attachSpeakerDiarization({
    job: { id: "overlap", audioPath: "missing.wav" },
    asrConfig: { diarize: true, diarizationEngine: "pyannote", hfToken: "" },
    transcriptJsonPath,
    taskId: "",
    pendingTurns: Promise.resolve(turns)
  });
  const sidecar = JSON.parse(fs.readFileSync(transcriptJsonPath, "utf8"));
  assert.deepEqual(sidecar.speakerTurns, turns);
  assert.deepEqual(sidecar.segments.map((segment) => segment.speaker), [0, 1]);
});

test("handleTranscribeLocked starts diarization before every ASR path and stops it when ASR gives up", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const handler = source.match(/async function handleTranscribeLocked\([\s\S]*?\r?\n}\r?\n/)[0];
  const order = (before, after) => {
    const a = handler.indexOf(before);
    const b = handler.indexOf(after, a);
    assert.ok(a > 0 && b > a, `${before} must come before ${after}`);
  };
  order("await startOverlappedDiarization(cohereDevice);", "await runCrispAsrAsr(");
  order("await startOverlappedDiarization(getFunAsrDevice());", "await runFunAsrZhAsr(");
  order("await startOverlappedDiarization(xxlDevice);", "await runXxlAsrWithCudaCpuFallback(");
  order("await startOverlappedDiarization(builtinDeviceFor(builtinBackend));", "result = await runBuiltinAsr(builtinBackend);");
  assert.equal((handler.match(/await collectSpeakerDiarization\(\)/g) || []).length, 4, "every success path collects");
  assert.ok(!/await attachSpeakerDiarization\(/.test(handler.replace(/return attachSpeakerDiarization\(/, "")), "no path runs diarization after ASR on its own");
  assert.match(handler, /if \(overlappedDiarization && !overlappedDiarizationCollected\) \{[\s\S]*?killTrackedProcesses\(`job:\$\{job\.id\}`\)/);
});
