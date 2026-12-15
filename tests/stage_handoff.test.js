// Cross-stage contract tests: information one pipeline stage computes must
// reach the next stage intact. Every bug here was silent (no error, no crash,
// just a worse subtitle), which is why single-stage tests never caught them.
//   - P0-1 sentence-mode corrected sidecar: speakers / correction hints survive
//     correction -> translation (the default XXL flow used to drop them all)
//   - P0-2 speaker-turn split: the next part starts when the next speaker
//     starts, not when the previous one stopped (no swallowed silence)
//   - P0-3 boundary repair: no merge / boundary shift across a long silence;
//     only the offending op is dropped
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-handoff-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  parseSrt,
  toSourceSrt,
  loadTranscriptSegments,
  shouldBuildSemanticTranscript,
  writeCorrectedTranscriptSidecar
} = require("../server.js");

const TRANSCRIPT_DIR = path.join(APP_DATA_DIR, "transcripts");
fs.mkdirSync(TRANSCRIPT_DIR, { recursive: true });

// ---------------------------------------------------------------------------
// P0-1: the corrected sidecar must be written in sentence mode
// ---------------------------------------------------------------------------

// Shape of a faster-whisper-xxl --sentence sidecar after diarization: no word
// list at all, sentenceMode set, speakerTurns attached.
function sentenceModeSourceSidecar() {
  return {
    schema: "ai-subtitle-studio.transcript.v1",
    engine: "faster-whisper-xxl",
    sentenceMode: true,
    language: "ja",
    words: [],
    speakerTurns: [
      { speaker: 2, start: 302.77, end: 304.62 },
      { speaker: 5, start: 306.19, end: 307.04 },
      { speaker: 2, start: 307.04, end: 308.54 }
    ],
    segments: []
  };
}

function correctedSegments() {
  return [
    { id: 1, start: "00:05:02,150", end: "00:05:04,625", sourceText: "もう休んだ方がいいのかなって。", speaker: 2 },
    { id: 2, start: "00:05:04,625", end: "00:05:07,038", sourceText: "海野さん、", speaker: 5 },
    {
      id: 3,
      start: "00:05:07,038",
      end: "00:05:08,410",
      sourceText: "ずっと待ってます。",
      speaker: 2,
      // A translation-only correction hint: lives ONLY in the sidecar.
      translationSourceText: "ずっと待ってますよ。"
    },
    { id: 4, start: "00:05:20,000", end: "00:05:22,000", sourceText: "♪夜空に輝く", music: true }
  ];
}

function writeCorrected(name, sourceSidecar, segments) {
  const srtPath = path.join(TRANSCRIPT_DIR, `${name}.corrected.srt`);
  fs.writeFileSync(srtPath, toSourceSrt(segments), "utf8");
  writeCorrectedTranscriptSidecar(
    path.join(TRANSCRIPT_DIR, `${name}.corrected.segments.json`),
    sourceSidecar,
    segments,
    { mode: "standard" }
  );
  return srtPath;
}

test("P0-1: sentence-mode correction writes its sidecar (no word list needed)", () => {
  writeCorrected("written", sentenceModeSourceSidecar(), correctedSegments());
  assert.ok(fs.existsSync(path.join(TRANSCRIPT_DIR, "written.corrected.segments.json")));
});

test("P0-1: speakers, music flags, hints and speakerTurns reach the translation input", () => {
  const srtPath = writeCorrected("carried", sentenceModeSourceSidecar(), correctedSegments());
  const loaded = loadTranscriptSegments(srtPath);
  assert.equal(loaded.source, "word-sidecar");
  assert.deepEqual(loaded.segments.map((segment) => segment.speaker), [2, 5, 2, undefined]);
  assert.equal(loaded.segments[3].music, true);
  assert.equal(loaded.segments[2].translationSourceText, "ずっと待ってますよ。");
  assert.equal(loaded.sidecar.sentenceMode, true);
  assert.equal(loaded.sidecar.speakerTurns.length, 3);
});

test("P0-1: the translation input text and timing are identical to the plain SRT", () => {
  // The fix may only ADD metadata; what gets translated must not change.
  const srtPath = writeCorrected("identical", sentenceModeSourceSidecar(), correctedSegments());
  const fromSrt = parseSrt(fs.readFileSync(srtPath, "utf8"));
  const fromSidecar = loadTranscriptSegments(srtPath).segments;
  assert.deepEqual(
    fromSidecar.map(({ start, end, sourceText }) => ({ start, end, sourceText })),
    fromSrt.map(({ start, end, sourceText }) => ({ start, end, sourceText }))
  );
});

test("P0-1: a corrected transcript is never re-segmented or re-corrected at translation", () => {
  const srtPath = writeCorrected("no-rerun", sentenceModeSourceSidecar(), correctedSegments());
  assert.equal(shouldBuildSemanticTranscript(srtPath, loadTranscriptSegments(srtPath)), false);
});

test("P0-1: a non-sentence sidecar without words still writes nothing (unchanged)", () => {
  const source = { ...sentenceModeSourceSidecar(), sentenceMode: false };
  writeCorrected("wordless", source, correctedSegments());
  assert.equal(fs.existsSync(path.join(TRANSCRIPT_DIR, "wordless.corrected.segments.json")), false);
});

// ---------------------------------------------------------------------------
// P0-2: after a speaker-turn split, the next part starts when the next
// speaker starts talking (not when the previous one stopped)
// ---------------------------------------------------------------------------
const { splitSegmentsAtSpeakerTurns } = require("../server.js");

function splitOne(start, end, text, turns) {
  return splitSegmentsAtSpeakerTurns([{ start, end, sourceText: text }], { speakerTurns: turns });
}

test("P0-2: a silence between speakers is left empty (field cue appeared 15.6 s early)", () => {
  // 08-04 field case: ありがとう。 (speaker 1) then 16 s of silence, then
  // speaker 6 says 星見の、案内だ。 — the second part used to start at 09:45.188.
  const result = splitOne("00:09:44,290", "00:10:04,390", "ありがとう。星見の、案内だ。", [
    { speaker: 1, start: 584.0, end: 585.188 },
    { speaker: 6, start: 601.2, end: 602.5 },
    { speaker: 6, start: 603.0, end: 604.4 }
  ]);
  assert.equal(result.length, 2);
  assert.equal(result[0].sourceText, "ありがとう。");
  assert.equal(result[0].end, "00:09:45,188");
  assert.equal(result[1].sourceText, "星見の、案内だ。");
  assert.equal(result[1].start, "00:10:01,200");
  assert.equal(result[1].end, "00:10:04,390");
});

test("P0-2: contiguous turns keep one shared split time (unchanged)", () => {
  const result = splitOne("00:05:05,280", "00:05:08,410", "海野さん、ずっと待ってます。", [
    { speaker: 5, start: 306.19, end: 307.04 },
    { speaker: 2, start: 307.04, end: 308.54 }
  ]);
  assert.equal(result.length, 2);
  assert.equal(result[0].end, "00:05:07,040");
  assert.equal(result[1].start, "00:05:07,040");
});

test("P0-2: the next speaker starting too close to the cue end keeps the old split time", () => {
  // Only 250 ms would remain for the second part: under the 400 ms floor, so
  // the previous speaker's turn end stays the start, exactly as before.
  const result = splitOne("00:00:00,000", "00:00:10,000", "今日の判決を言い渡します本当に", [
    { speaker: 0, start: 0, end: 5 },
    { speaker: 1, start: 9.75, end: 10 }
  ]);
  assert.equal(result.length, 2);
  assert.equal(result[0].end, "00:00:05,000");
  assert.equal(result[1].start, "00:00:05,000");
});

test("P0-2: overlapping speech (next speaker starts early) keeps the old split time", () => {
  const result = splitOne("00:00:00,000", "00:00:10,000", "今日の判決を言い渡します本当に", [
    { speaker: 0, start: 0, end: 5 },
    { speaker: 1, start: 4.6, end: 10 }
  ]);
  assert.equal(result.length, 2);
  assert.equal(result[0].end, "00:00:05,000");
  assert.equal(result[1].start, "00:00:05,000");
});

// ---------------------------------------------------------------------------
// P0-3: boundary repair may not merge / shift boundaries across a long
// silence; only the offending op is dropped, the rest of the chunk applies
// ---------------------------------------------------------------------------
const { repairSentenceModeBoundaries } = require("../server.js");

const REPAIR_LLM_CONFIG = { provider: "openai", apiKey: "test-key", model: "test-model" };
const repairWith = (segments, ops, taskId) =>
  repairSentenceModeBoundaries(segments, REPAIR_LLM_CONFIG, taskId, {
    requestChat: async () => JSON.stringify({ ops })
  });
const cueTriples = (segments) => segments.map((segment) => [segment.start, segment.end, segment.sourceText]);

test("P0-3: a merge across a 16 s silence is dropped, the chunk's other ops still apply", async () => {
  const segments = [
    { start: "00:09:40,000", end: "00:09:42,000", sourceText: "先に着いた人が後から来た人に" },
    { start: "00:09:42,000", end: "00:09:43,500", sourceText: "席を譲るのが当然だ" },
    { start: "00:09:44,290", end: "00:09:44,930", sourceText: "ありがとう。" },
    { start: "00:10:00,810", end: "00:10:04,390", sourceText: "星見の、案内だ。" }
  ];
  const repaired = await repairWith(segments, [
    { range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] },
    { range: [2, 3], parts: ["ありがとう。星見の、案内だ。"] } // the field merge
  ], "p03-field");
  assert.deepEqual(cueTriples(repaired), [
    ["00:09:40,000", "00:09:43,500", "先に着いた人が後から来た人に席を譲るのが当然だ"],
    ["00:09:44,290", "00:09:44,930", "ありがとう。"],
    ["00:10:00,810", "00:10:04,390", "星見の、案内だ。"]
  ]);
});

test("P0-3: a boundary shift across a long silence is dropped too", async () => {
  // Re-cutting two cues separated by 10 s would interpolate the cut time into
  // the silence; the engine boundaries must stay.
  const segments = [
    { start: "00:00:00,000", end: "00:00:02,000", sourceText: "もう休んだ方がいいのか" },
    { start: "00:00:12,000", end: "00:00:14,000", sourceText: "なって本当に" }
  ];
  const repaired = await repairWith(segments, [
    { range: [0, 1], parts: ["もう休んだ方がいいのかなって", "本当に"] }
  ], "p03-shift");
  assert.deepEqual(cueTriples(repaired), cueTriples(segments));
});

test("P0-3: merges across a short pause still apply (unchanged)", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "先に着いた人が後から来た人に" },
    { start: "00:00:03,500", end: "00:00:05,000", sourceText: "席を譲るのが当然だ" } // 2.5 s pause
  ];
  const repaired = await repairWith(segments, [
    { range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }
  ], "p03-short");
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が後から来た人に席を譲るのが当然だ");
});

test("P0-3: splitting a single cue is never affected by the silence rule", async () => {
  // (Boundary repair needs at least two cues to run at all, hence the second.)
  const segments = [
    { start: "00:09:44,290", end: "00:10:04,390", sourceText: "ありがとう。星見の、案内だ。" },
    { start: "00:10:05,000", end: "00:10:06,000", sourceText: "はい。" }
  ];
  const repaired = await repairWith(segments, [
    { range: [0, 0], parts: ["ありがとう。", "星見の、案内だ。"] }
  ], "p03-single");
  assert.deepEqual(repaired.map((segment) => segment.sourceText), ["ありがとう。", "星見の、案内だ。", "はい。"]);
});

test("P0-1: when no fresh sidecar is written, a stale one is removed (never shadows the new SRT)", () => {
  // Run 1 (sentence mode) writes a sidecar; run 2 cannot write one. The
  // reader prefers the sidecar, so a leftover would silently hide run 2.
  const srtPath = writeCorrected("stale", sentenceModeSourceSidecar(), correctedSegments());
  const sidecarPath = path.join(TRANSCRIPT_DIR, "stale.corrected.segments.json");
  assert.ok(fs.existsSync(sidecarPath));
  const rerun = [{ id: 1, start: "00:00:01,000", end: "00:00:02,000", sourceText: "新しい校正結果" }];
  writeCorrected("stale", { ...sentenceModeSourceSidecar(), sentenceMode: false }, rerun);
  assert.equal(fs.existsSync(sidecarPath), false);
  assert.deepEqual(loadTranscriptSegments(srtPath).segments.map((segment) => segment.sourceText), ["新しい校正結果"]);
});
