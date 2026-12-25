// Speaker-turn splits on transcripts that carry word timestamps (the built-in
// engine's sentence mode). cam++ turn boundaries can land inside one
// speaker's sentence; on the sample every such slip sat in continuous speech (word
// gap 0 within +-0.8 s: 好きな植|物, 私は海野|さん, いい加減|にしろよ) while real
// changes had a pause of 0.16-3.6 s. With words, a cut is taken only at the
// biggest pause (>=150 ms) within 800 ms of the boundary, exactly there, and
// part times come from the words. Only Whisper sentence-mode transcripts
// (engine whisper-*-sentence) use it; XXL (no words) and FunASR (char
// timestamps, not validated) keep the time estimate.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-speaker-pause-test-"));

const { splitSegmentsAtSpeakerTurns } = require("../server.js");

function words(start, pieces, step = 0.25) {
  let cursor = start;
  return pieces.map(([text, gapBefore = 0]) => {
    cursor += gapBefore;
    const word = { text, start: cursor, end: cursor + step };
    cursor += step;
    return word;
  });
}

test("a turn boundary inside continuous speech does not split the cue", () => {
  // 身近な植物の研究をして科学館の学芸員になりたい, one speaker; cam++ puts a
  // change between 植 and 物 with no pause anywhere near it.
  const cueWords = words(330.0, [["身近"], ["な"], ["植"], ["物"], ["の"], ["研究"], ["を"], ["して"], ["科学館"], ["の"], ["学芸員"], ["に"], ["なりたい"]]);
  const segment = { id: 1, start: 330.0, end: cueWords.at(-1).end, sourceText: "身近な植物の研究をして科学館の学芸員になりたい" };
  const sidecar = {
    engine: "whisper-mlx-sentence",
    words: cueWords,
    speakerTurns: [
      { start: 329.8, end: 330.8, speaker: 1 },
      { start: 330.8, end: 333.5, speaker: 2 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "pause-none" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("a real change is cut exactly at the pause, timed by the words", () => {
  // 以前も通われたのですか / (0.6 s pause) / いえ父は今年で60代だが
  const cueWords = words(208.0, [
    ["以前も"], ["通われ"], ["たのです"], ["か?"],
    ["いえ", 0.6], ["父"], ["は"], ["今年"], ["で"], ["60"], ["代"], ["だが"]
  ]);
  const segment = { id: 1, start: 208.0, end: cueWords.at(-1).end, sourceText: "以前も通われたのですか?いえ父は今年で60代だが" };
  // The diarized change lands 0.5 s after the real pause.
  const pauseEnd = cueWords[4].start;
  const sidecar = {
    engine: "whisper-mlx-sentence",
    words: cueWords,
    speakerTurns: [
      { start: 207.8, end: pauseEnd + 0.5, speaker: 2 },
      { start: pauseEnd + 0.5, end: 212.0, speaker: 3 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "pause-real" });
  assert.deepEqual(result.map((part) => part.sourceText), ["以前も通われたのですか?", "いえ父は今年で60代だが"]);
  assert.equal(result[0].end, cueWords[3].end);
  assert.equal(result[1].start, cueWords[4].start);
  assert.deepEqual(result.map((part) => part.speaker), [2, 3]);
});

test("only Whisper sentence-mode transcripts use the word pauses", () => {
  const cueWords = words(330.0, [["身近"], ["な"], ["植"], ["物"], ["の"], ["研究"], ["を"], ["して"], ["科学館"], ["の"], ["学芸員"], ["に"], ["なりたい"]]);
  const segment = { id: 1, start: 330.0, end: cueWords.at(-1).end, sourceText: "身近な植物の研究をして科学館の学芸員になりたい" };
  const turns = [
    { start: 329.8, end: 330.8, speaker: 1 },
    { start: 330.8, end: 333.5, speaker: 2 }
  ];
  const funasr = splitSegmentsAtSpeakerTurns([segment], { engine: "funasr-paraformer", words: cueWords, speakerTurns: turns }, { taskId: "pause-funasr" });
  const xxl = splitSegmentsAtSpeakerTurns([segment], { speakerTurns: turns }, { taskId: "pause-xxl" });
  assert.deepEqual(funasr.map((part) => part.sourceText), xxl.map((part) => part.sourceText));
});

test("words that do not match the cue text fall back to the time estimate", () => {
  const segment = { id: 1, start: 10.0, end: 14.0, sourceText: "そうですかいいえ違います" };
  const sidecar = {
    engine: "whisper-mlx-sentence",
    words: words(10.0, [["全然"], ["別の"], ["言葉"]]),
    speakerTurns: [
      { start: 9.9, end: 12.0, speaker: 0 },
      { start: 12.0, end: 14.1, speaker: 1 }
    ]
  };
  const withWords = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "pause-mismatch" });
  const withoutWords = splitSegmentsAtSpeakerTurns([segment], { speakerTurns: sidecar.speakerTurns }, { taskId: "pause-nowords" });
  assert.deepEqual(withWords.map((part) => part.sourceText), withoutWords.map((part) => part.sourceText));
});

test("cohere-crispasr uses word pauses so continuous speech is not sliced mid-word", () => {
  // Overlapping turn: pyannote puts an overlapping boundary at 196.709s inside
  // continuous single-speaker speech with 0ms word gaps.
  const cueWords = [
    { text: "しかし", start: 196.46, end: 196.70 },
    { text: "遠いから", start: 196.70, end: 197.18 },
    { text: "時間", start: 197.18, end: 197.58 },
    { text: "があり", start: 197.58, end: 197.74 },
    { text: "お", start: 197.74, end: 197.82 },
    { text: "年を", start: 197.82, end: 198.14 },
    { text: "召", start: 198.14, end: 198.30 },
    { text: "してるから", start: 198.30, end: 198.62 }
  ];
  const segment = { id: 1, start: 196.46, end: 198.62, sourceText: "しかし遠いから時間がありお年を召してるから", speaker: 6 };
  const sidecar = {
    engine: "cohere-crispasr",
    sentenceMode: true,
    words: cueWords,
    speakerTurns: [
      { start: 195.730, end: 196.709, speaker: 5 },
      { start: 196.338, end: 201.181, speaker: 6 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "cohere-pause-none" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("cohere-crispasr splits cleanly at a real word pause near a turn boundary", () => {
  const cueWords = [
    { text: "調査", start: 374.96, end: 375.36 },
    { text: "するのね", start: 375.36, end: 375.92 },
    { text: "その予定です", start: 376.32, end: 376.96 }
  ];
  const segment = { id: 1, start: 374.96, end: 376.96, sourceText: "調査するのねその予定です" };
  const sidecar = {
    engine: "cohere-crispasr",
    sentenceMode: true,
    words: cueWords,
    speakerTurns: [
      { start: 374.993, end: 375.972, speaker: 8 },
      { start: 376.259, end: 378.689, speaker: 5 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "cohere-pause-real" });
  assert.deepEqual(result.map((part) => part.sourceText), ["調査するのね", "その予定です"]);
  assert.equal(result[0].end, 375.92);
  assert.equal(result[1].start, 376.32);
  assert.deepEqual(result.map((part) => part.speaker), [8, 5]);
});

test("short replies need both speaker edges and a word pause, and keep their own word evidence", () => {
  const words = [
    { text: "先", start: 0, end: 0.2 },
    { text: "出発します", start: 1, end: 1.72, probability: 0.9 },
    { text: "どうぞ", start: 1.96, end: 2.52, probability: 0.2 }
  ];
  const speakerTurns = [{ speaker: 0, start: 0.98, end: 1.53 }, { speaker: 2, start: 1.94, end: 2.48 }];
  const segment = { id: 3, start: 1, end: 2.52, sourceText: "出発しますどうぞ", lowConfidence: true };
  const sidecar = { engine: "cohere-crispasr", words, speakerTurns };
  const parts = splitSegmentsAtSpeakerTurns([segment], sidecar);
  assert.deepEqual(parts.map(p => [p.sourceText,p.speaker,p.start,p.end,p.wordStart,p.wordEnd]),
    [["出発します",0,1,1.72,1,2],["どうぞ",2,1.96,2.52,2,3]]);
  assert.deepEqual(parts.map(p => p.words[0].startMs), [1000,1960]);
  assert.deepEqual(parts.map(p => !!p.lowConfidence), [false,true]);
  assert.equal(splitSegmentsAtSpeakerTurns([segment], { ...sidecar, speakerTurns: [speakerTurns[0],{...speakerTurns[1],speaker:0}] }).length, 1);
  assert.equal(splitSegmentsAtSpeakerTurns([segment], { ...sidecar, speakerTurns: [speakerTurns[0],{...speakerTurns[1],start:1.3}] }).length, 1);
  assert.equal(splitSegmentsAtSpeakerTurns([segment], { ...sidecar, words:[words[1],{...words[2],start:1.8}] }).length, 1);
});

test("a turn ending mid-cue whose next speaker starts after the cue ends does not split", () => {
  // Even without word timestamps (e.g. XXL), spk10 starting 17s later in the
  // next scene is not a second speaker inside [435.84, 438.96].
  const segment = { id: 1, start: 435.84, end: 438.96, sourceText: "円高進行による売買を行い、その収入が減少してきました", speaker: 9 };
  const sidecar = {
    speakerTurns: [
      { start: 433.718, end: 436.942, speaker: 9 },
      { start: 454.373, end: 455.521, speaker: 10 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "disjoint-next-turn" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("a nested overlapping turn where all parts resolve to the same speaker does not split", () => {
  // Overlapping turn: spk5 speaks continuously across [347.42, 348.89] while a
  // brief overlapping spk1 bubble sits inside [347.81, 348.58]. Even without
  // word timestamps, splitting yields two spk5 parts and slices ください in half.
  const segment = { id: 1, start: 347.39, end: 348.75, sourceText: "予定を忘れないでください。", speaker: 5 };
  const sidecar = {
    speakerTurns: [
      { start: 347.420, end: 348.888, speaker: 5 },
      { start: 347.808, end: 348.584, speaker: 1 },
      { start: 349.563, end: 350.390, speaker: 5 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "nested-same-speaker" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("an interior nested turn whose follow-up overlaps the cue still stays whole when all parts belong to one speaker", () => {
  const segment = { id: 1, start: 10.0, end: 15.0, sourceText: "予定を忘れないでください。", speaker: 5 };
  const sidecar = {
    speakerTurns: [
      { start: 10.0, end: 15.0, speaker: 5 },
      { start: 11.5, end: 12.2, speaker: 1 },
      { start: 12.3, end: 15.0, speaker: 5 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "interior-same-speaker" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("a single-word cue matching sidecar.words returns empty word boundaries (not null) so it is never sliced mid-word", () => {
  // Overlapping turn (#190/#191): いらっしゃいますって。 aggregated into 1 lexical
  // word in sidecar.words; previously inCue.length < 2 returned null and fell
  // back to character-ratio slicing (いらっしゃいま | すって。).
  const segment = { id: 1, start: 636.56, end: 637.28, sourceText: "いらっしゃいますって。", speaker: 1 };
  const sidecar = {
    engine: "cohere-crispasr",
    sentenceMode: true,
    words: [{ text: "いらっしゃいますって。", start: 636.56, end: 637.28 }],
    speakerTurns: [
      { start: 631.966, end: 637.045, speaker: 12 },
      { start: 636.607, end: 637.096, speaker: 1 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "single-word-cue" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});

test("a turn transition whose next turn ended before the cue started does not trigger a split", () => {
  // Overlapping nested turn sorted right after a long turn ends at 632.438s,
  // long before the cue [636.56, 637.28] even begins.
  const segment = { id: 1, start: 636.56, end: 637.28, sourceText: "いらっしゃいますって。", speaker: 12 };
  const sidecar = {
    speakerTurns: [
      { start: 631.966, end: 637.045, speaker: 12 },
      { start: 632.033, end: 632.438, speaker: 6 },
      { start: 636.607, end: 637.096, speaker: 1 }
    ]
  };
  const result = splitSegmentsAtSpeakerTurns([segment], sidecar, { taskId: "past-nested-turn" });
  assert.equal(result.length, 1);
  assert.equal(result[0].sourceText, segment.sourceText);
});
