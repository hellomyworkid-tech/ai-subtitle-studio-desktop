// Word-timed transcripts (the built-in engine: MLX on Apple Silicon, the CPU
// fallback elsewhere) are re-segmented from words during correction, after
// diarization. Every rebuilt cue must carry its dominant speaker like the
// sentence-mode (XXL) cues do; before, only cues split at a speaker turn were
// tagged (the sample: 101/115 tagged after ASR, 43/135 after correction).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-word-timed-speakers-test-"));

const { prepareWordTimedSegmentsForCorrection } = require("../server.js");

function word(text, start, end, segmentId) {
  return { text, start, end, probability: 0.9, segmentId, segmentStart: start, segmentEnd: end };
}

// Speaker 0 speaks two sentences, speaker 1 answers after a pause; a final
// cue straddles both speakers evenly and must stay untagged.
const words = [
  word("今日は", 0.5, 1.0, 0),
  word("いい", 1.0, 1.3, 0),
  word("天気", 1.3, 1.8, 0),
  word("ですね。", 1.8, 2.4, 0),
  word("散歩", 4.0, 4.5, 1),
  word("しましょう。", 4.5, 5.3, 1),
  word("そう", 8.0, 8.4, 2),
  word("ですね。", 8.4, 9.0, 2)
];
const sidecar = {
  schema: "ai-subtitle-studio.transcript.v1",
  words,
  segments: [
    { id: 1, start: 0.5, end: 2.4, sourceText: "今日はいい天気ですね。", speaker: 0 },
    { id: 2, start: 4.0, end: 5.3, sourceText: "散歩しましょう。", speaker: 0 },
    { id: 3, start: 8.0, end: 9.0, sourceText: "そうですね。", speaker: 1 }
  ],
  speakerTurns: [
    { start: 0.4, end: 5.5, speaker: 0 },
    { start: 7.9, end: 9.2, speaker: 1 }
  ]
};

test("every rebuilt word-timed cue carries its dominant speaker", async () => {
  const segments = await prepareWordTimedSegmentsForCorrection(sidecar.segments, sidecar, null, "word-timed-speakers");
  assert.ok(segments.length >= 2);
  for (const segment of segments) {
    const text = segment.sourceText || segment.text;
    const expected = /そうですね/.test(text) ? 1 : 0;
    assert.equal(segment.speaker, expected, `${text} should be speaker ${expected}`);
  }
});

test("a cue without a dominant speaker stays untagged", async () => {
  // One cue spanning half speaker 0, half speaker 1, no turn boundary inside
  // the text that a split could use.
  const evenSidecar = {
    ...sidecar,
    words: [word("ええ", 0.0, 1.0, 0), word("はい", 1.0, 2.0, 0)],
    segments: [{ id: 1, start: 0.0, end: 2.0, sourceText: "ええはい" }],
    speakerTurns: [
      { start: 0.0, end: 0.9, speaker: 0 },
      { start: 1.1, end: 2.0, speaker: 1 },
      { start: 5.0, end: 6.0, speaker: 0 }
    ]
  };
  const segments = await prepareWordTimedSegmentsForCorrection(evenSidecar.segments, evenSidecar, null, "word-timed-speakers-even");
  const straddling = segments.find((segment) => (segment.sourceText || segment.text) === "ええはい");
  assert.ok(straddling, "the 4-character cue is too short to split and stays whole");
  assert.equal(straddling.speaker, undefined);
});

