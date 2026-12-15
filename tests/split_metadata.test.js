// Length splits of corrected cues (word-timed path) rebuilt each part from
// its text and time only, so the parts lost the speaker (colors, speaker
// merge guards) and the music / low-confidence flags.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-split-metadata-test-"));

const { splitOnlyExtremeCorrectedSegments, splitRelocatedSubtitleSegments } = require("../server.js");

const longCue = {
  id: 1,
  start: "00:00:01,000",
  end: "00:00:11,000",
  sourceText: "彼は見た目は60代だがデザインの教室に通っている。しかも最近の作品の仕上がり具合からかなりの熟練者であることが予想される。",
  translatedText: "",
  speaker: 2,
  music: true,
  lowConfidence: true
};

for (const [name, split] of [["splitOnlyExtremeCorrectedSegments", splitOnlyExtremeCorrectedSegments], ["splitRelocatedSubtitleSegments", splitRelocatedSubtitleSegments]]) {
  test(`${name}: every part keeps the cue's speaker and flags`, () => {
    const parts = split([longCue]);
    assert.ok(parts.length >= 2, `${name} should split the 10 s cue`);
    assert.equal(parts.map((part) => part.sourceText).join(""), longCue.sourceText);
    for (const part of parts) {
      assert.equal(part.speaker, 2);
      assert.equal(part.music, true);
      assert.equal(part.lowConfidence, true);
    }
  });
}
