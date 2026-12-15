// Word-timed transcripts are split into characters for semantic
// segmentation. Two words with the same start time (Whisper gives しゃ and
// います both 187.44 s on the sample, about 10 such pairs per episode) were expanded
// first and sorted afterwards, interleaving their characters:
// 召してらっしいゃます, 例私えばは. Words are now ordered first (ties keep the
// transcript order) and expanded in place.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-word-timed-order-test-"));

const { prepareWordTimedSegmentsForCorrection } = require("../server.js");

function word(text, start, end, segmentId) {
  return { text, start, end, probability: 0.9, segmentId, segmentStart: start, segmentEnd: end };
}

test("words that share a start time keep their characters in order", async () => {
  const sameStart = {
    schema: "ai-subtitle-studio.transcript.v1",
    words: [
      word("お年を", 185.0, 185.9, 0),
      word("召して", 185.9, 186.6, 0),
      word("らっ", 186.6, 187.0, 0),
      word("しゃ", 187.44, 187.7, 0),
      word("います", 187.44, 187.8, 0),
      word("例えば", 190.0, 190.6, 1),
      word("私", 190.0, 190.4, 1),
      word("は", 190.4, 190.6, 1)
    ],
    segments: [
      { id: 1, start: 185.0, end: 187.8, sourceText: "お年を召してらっしゃいます" },
      { id: 2, start: 190.0, end: 190.6, sourceText: "例えば私は" }
    ]
  };
  const segments = await prepareWordTimedSegmentsForCorrection(sameStart.segments, sameStart, null, "same-start-words");
  const text = segments.map((segment) => segment.sourceText || segment.text).join("");
  assert.match(text, /召してらっしゃいます/);
  assert.match(text, /例えば私は/);
});
