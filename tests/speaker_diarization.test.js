// Unit tests for the speaker-diarization integration:
//   - repairSentenceModeBoundaries: different speakers are a hard merge
//     boundary (same-speaker merges allowed, missing speaker data tolerated),
//     stacking with the music constraint
//   - assignSpeakersToSidecarSegments: max-overlap attribution, <50% uncovered
//   - toAss / getAssSpeakerOverrideTags: per-speaker palette colors, stacking
//     with the music override (speaker color first, music styling after)
//   - sidecarSegmentsToSubtitleSegments: speaker pass-through, speakerTurns
//     untouched; normalizeAsrConfig diarize/maxSpeakers defaults
// All LLM calls are mocked through options.requestChat — fully deterministic.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-speaker-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;
// Isolate the cold-cache scenario from models installed on the developer machine.
process.env.HF_HUB_CACHE = path.join(APP_DATA_DIR, "hf-cache");

const {
  repairSentenceModeBoundaries,
  assignSpeakersToSidecarSegments,
  splitSegmentsAtSpeakerTurns,
  getAssSpeakerOverrideTags,
  sidecarSegmentsToSubtitleSegments,
  normalizeAsrConfig,
  runSpeakerDiarization,
  stripAsrConfigSecrets,
  toAss
} = require("../server.js");

const LLM_CONFIG = { provider: "openai", apiKey: "test-key", model: "test-model" };
const fixedMockChat = (payload) => async () => JSON.stringify(payload);

function triples(segments) {
  return segments.map((segment) => ({
    start: segment.start,
    end: segment.end,
    text: segment.text ?? segment.sourceText
  }));
}

// ---------------------------------------------------------------------------
// Boundary repair: speaker is a hard merge boundary
// ---------------------------------------------------------------------------

test("boundary repair: merging different speakers is rejected, the chunk falls back", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "今日の判決を", speaker: 0 },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "言い渡します", speaker: 1 }
  ];
  let seenSystem = "";
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "speaker-mixed-reject", {
    requestChat: async (messages) => {
      seenSystem = String(messages.find((message) => message.role === "system")?.content || "");
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      // Text-conserving merge across a speaker change: only the speaker rule
      // can reject this op.
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["今日の判決を言い渡します"] }] });
    }
  });
  assert.deepEqual(triples(repaired), triples(segments));
  // The LLM payload carries the speaker markers and the speaker rule.
  assert.match(seenUser, /\{"speaker": 0\}/);
  assert.match(seenUser, /\{"speaker": 1\}/);
  assert.match(seenSystem, /speaker 不同的条目不得合并/);
});

test("boundary repair: same-speaker merges are allowed", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "先に着いた人が後から来た人に", speaker: 2 },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "席を譲るのが当然だ", speaker: 2 }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "speaker-merge-ok", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }] })
  });
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が後から来た人に席を譲るのが当然だ");
  assert.equal(repaired[0].start, "00:00:00,000");
  assert.equal(repaired[0].end, "00:00:02,000");
});

test("boundary repair: entries without speaker data behave as before", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "先に着いた人が後から来た人に" },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "席を譲るのが当然だ" }
  ];
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "no-speaker-merge", {
    requestChat: async (messages) => {
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }] });
    }
  });
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が後から来た人に席を譲るのが当然だ");
  assert.doesNotMatch(seenUser, /speaker/);
});

test("boundary repair: a speaker entry may merge with an unmarked entry", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "先に着いた人が後から来た人に", speaker: 0 },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "席を譲るのが当然だ" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "speaker-unmarked-merge", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }] })
  });
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が後から来た人に席を譲るのが当然だ");
});

test("boundary repair: speaker and music constraints stack (one op violating both falls back)", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "♪夜空に輝く", speaker: 0 },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "普通のセリフです", speaker: 1 }
  ];
  let seenSystem = "";
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "speaker-music-reject", {
    requestChat: async (messages) => {
      seenSystem = String(messages.find((message) => message.role === "system")?.content || "");
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["♪夜空に輝く普通のセリフです"] }] });
    }
  });
  assert.deepEqual(triples(repaired), triples(segments));
  // Both metadata markers ride on the same line, and both rules are stated.
  assert.match(seenUser, /\{"music": true\}\t\{"speaker": 0\}/);
  assert.match(seenSystem, /music 为 true 的条目是音乐\/歌词/);
  assert.match(seenSystem, /speaker 不同的条目不得合并/);
});

test("boundary repair: split inside a single speaker's entry still works", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:02,000", sourceText: "「申立人を委員長に選出する」あの、札はどこですか？", speaker: 0 },
    { start: "00:00:02,000", end: "00:00:03,000", sourceText: "次のセリフ", speaker: 1 }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "speaker-split-ok", {
    requestChat: fixedMockChat({
      ops: [{ range: [0, 0], parts: ["「申立人を委員長に選出する」", "あの、札はどこですか？"] }]
    })
  });
  assert.equal(repaired.length, 3);
  assert.equal(repaired[0].sourceText, "「申立人を委員長に選出する」");
  assert.equal(repaired[1].sourceText, "あの、札はどこですか？");
  assert.equal(repaired[2].sourceText, "次のセリフ");
});

// ---------------------------------------------------------------------------
// Max-overlap speaker attribution
// ---------------------------------------------------------------------------

test("assignSpeakersToSidecarSegments: the dominant overlapping turn wins", () => {
  const turns = [
    { speaker: 0, start: 0, end: 2 },
    { speaker: 1, start: 2, end: 6 }
  ];
  const segments = [
    { start: 0, end: 2 },      // fully inside turn 0
    { start: 1.5, end: 3.5 },  // 0.5s of turn 0 vs 1.5s of turn 1 -> speaker 1
    { start: 3, end: 5 }       // fully inside turn 1
  ];
  const assigned = assignSpeakersToSidecarSegments(segments, turns);
  assert.equal(assigned, 3);
  assert.equal(segments[0].speaker, 0);
  assert.equal(segments[1].speaker, 1);
  assert.equal(segments[2].speaker, 1);
});

test("assignSpeakersToSidecarSegments: below 50% coverage stays unassigned", () => {
  const turns = [
    { speaker: 0, start: 0, end: 2 },
    { speaker: 1, start: 2, end: 4 },
    { speaker: 2, start: 4, end: 6 }
  ];
  const segments = [
    { start: 0.5, end: 5.5 },  // best overlap 2.0s of 5.0s = 40% -> no speaker
    { start: 10, end: 12 }     // no overlap at all -> no speaker
  ];
  const assigned = assignSpeakersToSidecarSegments(segments, turns);
  assert.equal(assigned, 0);
  assert.ok(!("speaker" in segments[0]));
  assert.ok(!("speaker" in segments[1]));
});

test("assignSpeakersToSidecarSegments: exactly 50% coverage is assigned", () => {
  const turns = [{ speaker: 0, start: 0, end: 2 }];
  const segments = [{ start: 1, end: 3 }]; // 1.0s of 2.0s = exactly 50%
  assert.equal(assignSpeakersToSidecarSegments(segments, turns), 1);
  assert.equal(segments[0].speaker, 0);
});

test("assignSpeakersToSidecarSegments: empty turns are a no-op", () => {
  const segments = [{ start: 0, end: 2 }];
  assert.equal(assignSpeakersToSidecarSegments(segments, []), 0);
  assert.equal(assignSpeakersToSidecarSegments(null, [{ speaker: 0, start: 0, end: 2 }]), 0);
  assert.ok(!("speaker" in segments[0]));
});

// ---------------------------------------------------------------------------
// ASS per-speaker styling
// ---------------------------------------------------------------------------

test("getAssSpeakerOverrideTags: palette by speaker id (mod length), empty without speaker", () => {
  assert.equal(getAssSpeakerOverrideTags({ speaker: 0 }), "{\\c&H5B8FF9&}");
  assert.equal(getAssSpeakerOverrideTags({ speaker: 1 }), "{\\c&H6FD66F&}");
  assert.equal(getAssSpeakerOverrideTags({ speaker: 8 }), "{\\c&H5B8FF9&}");
  assert.equal(getAssSpeakerOverrideTags({}), "");
  assert.equal(getAssSpeakerOverrideTags({ speaker: "x" }), "");
  assert.equal(getAssSpeakerOverrideTags({ speaker: -1 }), "");
});

function speakerAssSegments() {
  return [
    { id: 1, start: "00:00:00,000", end: "00:00:02,000", sourceText: "こんにちは", translatedText: "你好", speaker: 0 },
    { id: 2, start: "00:00:02,000", end: "00:00:04,000", sourceText: "元気ですか", translatedText: "你好吗", speaker: 1 },
    { id: 3, start: "00:00:04,000", end: "00:00:06,000", sourceText: "さようなら", translatedText: "再见" }
  ];
}

const SPEAKER_COLOR_RE = /\{\\c&H(?:5B8FF9|6FD66F|F9C05B|E97A7A|9D7FEA|5BC8EA|EA8FC8|B5E048)&\}/;

test("toAss: each speaker gets a distinct color, unmarked lines get none", () => {
  const ass = toAss(speakerAssSegments(), "translated", {});
  const line0 = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("你好"));
  const line1 = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("你好吗"));
  const line2 = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("再见"));
  assert.ok(line0 && line1 && line2, "dialogue lines missing");
  assert.ok(line0.includes("{\\c&H5B8FF9&}"), line0);
  assert.ok(line1.includes("{\\c&H6FD66F&}"), line1);
  assert.notEqual(getAssSpeakerOverrideTags({ speaker: 0 }), getAssSpeakerOverrideTags({ speaker: 1 }));
  assert.doesNotMatch(line2, SPEAKER_COLOR_RE);
});

test("toAss bilingual: speaker color stacks with music tags, speaker first", () => {
  const segments = [
    { id: 1, start: "00:00:00,000", end: "00:00:02,000", sourceText: "♪歌♪", translatedText: "♪歌♪", speaker: 1 }
  ];
  const ass = toAss(segments, "bilingual", {});
  const line = ass.split("\n").find((entry) => entry.startsWith("Dialogue:") && entry.includes("♪歌♪"));
  assert.ok(line, "music speaker line missing");
  assert.ok(line.includes("{\\c&H6FD66F&}"), line);
  assert.ok(line.includes("{\\i1}"), line);
  assert.ok(line.includes("{\\c&H9A9A9A&}"), line);
  // Speaker color comes before the music styling on the same line.
  assert.ok(line.indexOf("{\\c&H6FD66F&}") < line.indexOf("{\\i1}"), line);
});

// ---------------------------------------------------------------------------
// Sidecar pass-through and asrConfig normalization
// ---------------------------------------------------------------------------

test("sidecarSegmentsToSubtitleSegments: speaker passes through, speakerTurns untouched", () => {
  const payload = {
    schema: "ai-subtitle-studio.transcript.v1",
    engine: "faster-whisper",
    speakerTurns: [{ speaker: 0, start: 0, end: 2 }],
    segments: [
      { id: 1, start: 0, end: 2, sourceText: "甲のセリフ", speaker: 0 },
      { id: 2, start: 2, end: 4, sourceText: "乙のセリフ" }
    ],
    words: []
  };
  const segments = sidecarSegmentsToSubtitleSegments(payload);
  assert.equal(segments.length, 2);
  assert.equal(segments[0].speaker, 0);
  assert.ok(!("speaker" in segments[1]));
  assert.deepEqual(payload.speakerTurns, [{ speaker: 0, start: 0, end: 2 }]);
});

test("normalizeAsrConfig: diarize defaults on, maxSpeakers defaults to automatic (0) and clamps", () => {
  const defaults = normalizeAsrConfig({});
  assert.equal(defaults.diarize, true);
  // 0 = fully automatic clustering; the script retries with oracle_num=6 when
  // auto collapses to a single speaker past the 3-minute mark.
  assert.equal(defaults.maxSpeakers, 0);
  assert.equal(normalizeAsrConfig({ diarize: false }).diarize, false);
  assert.equal(normalizeAsrConfig({ diarize: "off" }).diarize, false);
  assert.equal(normalizeAsrConfig({ maxSpeakers: 3 }).maxSpeakers, 3);
  assert.equal(normalizeAsrConfig({ maxSpeakers: 0 }).maxSpeakers, 0);
  assert.equal(normalizeAsrConfig({ maxSpeakers: 99 }).maxSpeakers, 0);
  assert.equal(normalizeAsrConfig({ maxSpeakers: "abc" }).maxSpeakers, 0);
});

// ---------------------------------------------------------------------------
// Speaker-turn deterministic pre-split
// ---------------------------------------------------------------------------

// 27 CJK chars; a boundary at the cue midpoint maps to a 14/13 char split.
const TURN_SPLIT_TEXT = "先に着いた人が後から来た人に星図の使い方を教えるのが基本";

test("speaker-turn split: a cue with an internal turn boundary is split at the boundary", () => {
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 5 },
      { speaker: 1, start: 5, end: 10 }
    ]
  };
  const segments = [
    { start: "00:00:00,000", end: "00:00:10,000", sourceText: TURN_SPLIT_TEXT, speaker: 0 },
    { start: "00:00:10,000", end: "00:00:12,000", sourceText: "次のセリフ", speaker: 1 }
  ];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar, { taskId: "turn-split" });
  assert.equal(result.length, 3);
  assert.equal(result[0].sourceText, "先に着いた人が後から来た人に");
  assert.equal(result[1].sourceText, "星図の使い方を教えるのが基本");
  assert.equal(result[0].sourceText + result[1].sourceText, TURN_SPLIT_TEXT);
  // The split time is exactly the turn boundary.
  assert.equal(result[0].end, "00:00:05,000");
  assert.equal(result[1].start, "00:00:05,000");
  // Each part gets the speaker of the turn covering it, not the cue's dominant one.
  assert.equal(result[0].speaker, 0);
  assert.equal(result[1].speaker, 1);
  // The untouched cue passes through as-is.
  assert.equal(result[2], segments[1]);
  // Idempotent: the boundary now sits at the parts' shared edge (within the
  // ±150ms tolerance), so a second run changes nothing.
  assert.deepEqual(splitSegmentsAtSpeakerTurns(result, sidecar, { taskId: "turn-split-again" }), result);
});

test("speaker-turn split: boundaries at the cue edges (±150ms) are not cut", () => {
  const segments = [{ start: "00:00:00,000", end: "00:00:10,000", sourceText: TURN_SPLIT_TEXT, speaker: 0 }];
  for (const edge of [0, 0.15, 9.85, 10]) {
    const sidecar = {
      speakerTurns: [
        { speaker: 0, start: 0, end: edge },
        { speaker: 1, start: edge, end: 10 }
      ]
    };
    const result = splitSegmentsAtSpeakerTurns(segments, sidecar);
    assert.equal(result, segments, `edge boundary at ${edge}s must not split`);
  }
});

test("speaker-turn split: a cut stranding a side below 4 CJK chars is rejected", () => {
  // 6 CJK chars with the turn boundary at half time -> 3 chars per side.
  const text = "先に着いた人が";
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 1 },
      { speaker: 1, start: 1, end: 2 }
    ]
  };
  const segments = [{ start: "00:00:00,000", end: "00:00:02,000", sourceText: text, speaker: 0 }];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar);
  assert.equal(result, segments);
});

test("speaker-turn split: no speakerTurns, same-speaker turns, or untagged cues pass through", () => {
  const tagged = [{ start: "00:00:00,000", end: "00:00:10,000", sourceText: TURN_SPLIT_TEXT, speaker: 0 }];
  assert.equal(splitSegmentsAtSpeakerTurns(tagged, null), tagged);
  assert.equal(splitSegmentsAtSpeakerTurns(tagged, {}), tagged);
  assert.equal(splitSegmentsAtSpeakerTurns(tagged, { speakerTurns: [{ speaker: 0, start: 0, end: 10 }] }), tagged);
  // No speaker change between turns -> no boundary at all.
  const sameSpeaker = { speakerTurns: [{ speaker: 0, start: 0, end: 5 }, { speaker: 0, start: 5, end: 10 }] };
  assert.equal(splitSegmentsAtSpeakerTurns(tagged, sameSpeaker), tagged);
  // A cue WITHOUT a speaker tag is eligible too: a multi-speaker cue has no
  // ≥50% dominant speaker by definition, so untagged cues are exactly the
  // ones this pass must split.
  const untagged = [{ start: "00:00:00,000", end: "00:00:10,000", sourceText: TURN_SPLIT_TEXT }];
  const sidecar = { speakerTurns: [{ speaker: 0, start: 0, end: 5 }, { speaker: 1, start: 5, end: 10 }] };
  const untaggedResult = splitSegmentsAtSpeakerTurns(untagged, sidecar);
  assert.equal(untaggedResult.length, 2);
  assert.equal(untaggedResult[0].sourceText + untaggedResult[1].sourceText, TURN_SPLIT_TEXT);
  assert.equal(untaggedResult[0].speaker, 0);
  assert.equal(untaggedResult[1].speaker, 1);
});

test("speaker-turn split: untagged multi-speaker cue snaps to the comma (海野さん、 case)", () => {
  // Turn alignment regression: the turn change spk5->spk2 at
  // 307.04 sits mid-phrase (ずっと|こう), the cue has no dominant speaker, and
  // the only good boundary is the comma at 5 chars — under the old rules the
  // cue was skipped (no tag) or sliced mid-word (min part 6, raw ratio cut).
  const sidecar = {
    speakerTurns: [
      { speaker: 5, start: 306.19, end: 307.04 },
      { speaker: 2, start: 307.04, end: 308.54 }
    ]
  };
  const segments = [{ start: "00:05:05,280", end: "00:05:08,410", sourceText: "海野さん、ずっと待ってます。" }];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar);
  assert.equal(result.length, 2);
  assert.equal(result[0].sourceText, "海野さん、");
  assert.equal(result[1].sourceText, "ずっと待ってます。");
  // Part times follow the turn boundary, not the comma.
  assert.equal(result[0].end, "00:05:07,040");
  assert.equal(result[1].start, "00:05:07,040");
  // Each part was cut AT a turn boundary, so it lies inside one turn by
  // construction and is attributed by max overlap without the ≥50% floor:
  // leading silence must not leave a part untagged (an untagged part is
  // invisible to the downstream merge veto and gets glued back together).
  assert.equal(result[0].speaker, 5);
  assert.equal(result[1].speaker, 2);
});

test("speaker-turn split: ずっと|こう is never severed; the vocative boundary is used instead", () => {
  // The estimated offset lands on ずっと|こう (a fixed unit). Rather than drop
  // a known speaker change, the pass falls back to the nearest usable cut —
  // here the vocative 海野さん|, which is where the turn actually is.
  const text = "海野さんずっと待ってます";
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 7 },
      { speaker: 1, start: 7, end: 13 }
    ]
  };
  const segments = [{ start: "00:00:00,000", end: "00:00:13,000", sourceText: text, speaker: 0 }];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar);
  assert.equal(result.length, 2);
  assert.equal(result[0].sourceText, "海野さん");
  assert.equal(result[1].sourceText, "ずっと待ってます");
  assert.equal(result[0].sourceText + result[1].sourceText, text);
});

test("speaker-turn split: a cue with no usable cut anywhere stays unsplit", () => {
  // 5 chars with a 4-char minimum per side leaves no legal offset, so the
  // boundary is dropped and the cue passes through by reference.
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 3 },
      { speaker: 1, start: 3, end: 6 }
    ]
  };
  const segments = [{ start: "00:00:00,000", end: "00:00:06,000", sourceText: "ずっとこう", speaker: 0 }];
  assert.equal(splitSegmentsAtSpeakerTurns(segments, sidecar), segments);
});

test("speaker address candidates: a name+honorific is a cut, a subject marker is not", () => {
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 6 },
      { speaker: 1, start: 6, end: 12 }
    ]
  };
  // 海野さんの… is one clause (possessive) — the honorific is not a vocative,
  // so the split must not land right after さん.
  const possessive = [{
    start: "00:00:00,000", end: "00:00:12,000",
    sourceText: "海野さんの無実を証明したいんです"
  }];
  const result = splitSegmentsAtSpeakerTurns(possessive, sidecar);
  assert.notEqual(result[0].sourceText, "海野さん");
  // たくさん ends in さん but is not a name — never a vocative cut.
  assert.equal(
    splitSegmentsAtSpeakerTurns(
      [{ start: "00:00:00,000", end: "00:00:12,000", sourceText: "たくさんありますよここには" }],
      sidecar
    )[0].sourceText !== "たくさん",
    true
  );
});

test("speaker-turn split: latin cues need 12 chars per side and keep numeric times", () => {  const text = "This is the first speaker talking and now the second one answers back here";
  const sidecar = {
    speakerTurns: [
      { speaker: 2, start: 0, end: 5 },
      { speaker: 3, start: 5, end: 10 }
    ]
  };
  const segments = [{ start: 0, end: 10, text, speaker: 2 }];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar);
  assert.equal(result.length, 2);
  assert.equal(result[0].text + result[1].text, text);
  assert.ok(result[0].text.length >= 12 && result[1].text.length >= 12);
  assert.equal(typeof result[0].start, "number");
  assert.equal(result[0].start, 0);
  assert.equal(result[0].end, 5);
  assert.equal(result[1].start, 5);
  assert.equal(result[1].end, 10);
  assert.equal(result[0].speaker, 2);
  assert.equal(result[1].speaker, 3);
});

// ---------------------------------------------------------------------------
// Diarization engine routing (funasr default / pyannote) and hfToken hygiene
// ---------------------------------------------------------------------------

test("normalizeAsrConfig: diarizationEngine defaults to funasr, hfToken passes through trimmed", () => {
  const defaults = normalizeAsrConfig({});
  assert.equal(defaults.diarizationEngine, "funasr");
  assert.equal(defaults.hfToken, "");
  assert.equal(normalizeAsrConfig({ diarizationEngine: "pyannote" }).diarizationEngine, "pyannote");
  assert.equal(normalizeAsrConfig({ diarizationEngine: "PYANNOTE" }).diarizationEngine, "pyannote");
  assert.equal(normalizeAsrConfig({ diarizationEngine: "bogus" }).diarizationEngine, "funasr");
  assert.equal(normalizeAsrConfig({ hfToken: "  hf_abc123  " }).hfToken, "hf_abc123");
  assert.equal(normalizeAsrConfig({ hfToken: 42 }).hfToken, "");
});

test("stripAsrConfigSecrets: the persisted job config never carries the HF token", () => {
  // Mirror the transcribe handlers' save path: normalize the request config,
  // strip secrets, then persistJobs() serializes the job to jobs.json.
  const asrConfig = normalizeAsrConfig({ diarizationEngine: "pyannote", hfToken: "hf_secret_token", maxSpeakers: 3 });
  assert.equal(asrConfig.hfToken, "hf_secret_token"); // in-memory config keeps it
  const job = { id: "persist-test", asrConfig: stripAsrConfigSecrets(asrConfig) };
  const serialized = JSON.stringify(job);
  assert.ok(!serialized.includes("hf_secret_token"), serialized);
  assert.ok(!("hfToken" in job.asrConfig));
  assert.equal(job.asrConfig.diarizationEngine, "pyannote");
  assert.equal(job.asrConfig.maxSpeakers, 3);
  // Configs without a token pass through untouched (same reference).
  const tokenless = normalizeAsrConfig({});
  assert.equal(stripAsrConfigSecrets(tokenless), tokenless);
  assert.equal(stripAsrConfigSecrets(null), null);
});

function readTaskLog(taskId) {
  try {
    return fs.readFileSync(path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`), "utf8");
  } catch {
    return "";
  }
}

test("diarization router: funasr engine goes straight to the cam++ path", async () => {
  const calls = [];
  const funAsrTurns = [{ speaker: 0, start: 0, end: 2 }];
  const turns = await runSpeakerDiarization(
    { id: "router-funasr", audioPath: "unused.wav" },
    { diarizationEngine: "funasr", maxSpeakers: 0 },
    "router-funasr",
    {
      runFunAsr: async () => { calls.push("funasr"); return funAsrTurns; },
      runPyannote: async () => { calls.push("pyannote"); return [{ speaker: 0, start: 0, end: 1 }]; }
    }
  );
  assert.deepEqual(calls, ["funasr"]);
  assert.equal(turns, funAsrTurns);
});

test("diarization router: pyannote success does not touch the cam++ path", async () => {
  const calls = [];
  const pyannoteTurns = [{ speaker: 0, start: 0, end: 1 }, { speaker: 1, start: 1, end: 3 }];
  const turns = await runSpeakerDiarization(
    { id: "router-pyannote-ok", audioPath: "unused.wav" },
    { diarizationEngine: "pyannote", hfToken: "hf_x", maxSpeakers: 0 },
    "router-pyannote-ok",
    {
      runFunAsr: async () => { calls.push("funasr"); return funAsrTurnsPlaceholder(); },
      runPyannote: async () => { calls.push("pyannote"); return pyannoteTurns; }
    }
  );
  assert.deepEqual(calls, ["pyannote"]);
  assert.equal(turns, pyannoteTurns);
});

function funAsrTurnsPlaceholder() {
  return [{ speaker: 0, start: 0, end: 2 }];
}

test("diarization router: pyannote failure falls back to cam++", async () => {
  const calls = [];
  const turns = await runSpeakerDiarization(
    { id: "router-pyannote-fail", audioPath: "unused.wav" },
    { diarizationEngine: "pyannote", hfToken: "hf_x", maxSpeakers: 0 },
    "router-pyannote-fail",
    {
      runFunAsr: async () => { calls.push("funasr"); return funAsrTurnsPlaceholder(); },
      runPyannote: async () => { calls.push("pyannote"); return null; }
    }
  );
  assert.deepEqual(calls, ["pyannote", "funasr"]);
  assert.equal(turns.length, 1);
  assert.match(readTaskLog("router-pyannote-fail"), /falling back to cam\+\+/);
});

test("diarization router: a user stop that ends pyannote does not start cam++", async () => {
  // Stopping the run during "说话人分离收尾中" killed pyannote, then
  // the router started cam++ on the cancelled task (and failed on the job's
  // already deleted audio).
  const { handleCancelTask } = require("../server.js");
  const { Readable } = require("node:stream");
  const taskId = "router-pyannote-cancelled";
  await handleCancelTask(Readable.from([Buffer.from(JSON.stringify({ taskId }))]), { writeHead() {}, end() {} });
  const calls = [];
  const turns = await runSpeakerDiarization(
    { id: "router-pyannote-cancelled", audioPath: "unused.wav" },
    { diarizationEngine: "pyannote", hfToken: "hf_x", maxSpeakers: 0 },
    taskId,
    {
      runFunAsr: async () => { calls.push("funasr"); return funAsrTurnsPlaceholder(); },
      runPyannote: async () => { calls.push("pyannote"); return null; }
    }
  );
  assert.deepEqual(calls, ["pyannote"]);
  assert.equal(turns, null);
  assert.doesNotMatch(readTaskLog(taskId), /falling back to cam\+\+/);
});

test("diarization router: pyannote without a token logs the hint and falls back (real pyannote path)", async () => {
  const calls = [];
  // No runPyannote stub: the real runPyannoteSpeakerDiarization must reject
  // the missing token BEFORE touching any ensure/install/run layer.
  const turns = await runSpeakerDiarization(
    { id: "router-no-token", audioPath: "unused.wav" },
    { diarizationEngine: "pyannote", hfToken: "  ", maxSpeakers: 0 },
    "router-no-token",
    { runFunAsr: async () => { calls.push("funasr"); return funAsrTurnsPlaceholder(); } }
  );
  assert.deepEqual(calls, ["funasr"]);
  assert.equal(turns.length, 1);
  const log = readTaskLog("router-no-token");
  assert.match(log, /token/i);
  assert.match(log, /cam\+\+/);
});

// ---------------------------------------------------------------------------
// mergeShortSubtitleSegments speaker veto (the 海野さん case: a short name
// call by speaker A must not be absorbed into speaker B's cue, while the
// same-speaker equivalent still merges).
// ---------------------------------------------------------------------------
const { mergeShortSubtitleSegments } = require("../server.js");

function shortPairSegments() {
  // 200ms gap, both sides short and unterminated — mergeable by every
  // gap/length rule unless the speaker veto fires.
  return [
    { id: 1, start: "00:05:05,970", end: "00:05:07,140", sourceText: "海野さん" },
    { id: 2, start: "00:05:07,240", end: "00:05:09,100", sourceText: "ずっと待ってます" }
  ];
}

test("mergeShortSubtitleSegments: cross-speaker merge is vetoed by speaker turns", () => {
  const turns = [
    { speaker: 0, start: 305.9, end: 307.2 },
    { speaker: 1, start: 307.2, end: 309.2 }
  ];
  const merged = mergeShortSubtitleSegments(shortPairSegments(), { speakerTurns: turns });
  assert.equal(merged.length, 2);
  assert.equal(merged[0].sourceText, "海野さん");
  assert.equal(merged[1].sourceText, "ずっと待ってます");
});

test("mergeShortSubtitleSegments: same-speaker and no-diarization merges still happen", () => {
  const sameSpeaker = [{ speaker: 0, start: 305.9, end: 309.2 }];
  const mergedSame = mergeShortSubtitleSegments(shortPairSegments(), { speakerTurns: sameSpeaker });
  assert.equal(mergedSame.length, 1);

  const mergedNoTurns = mergeShortSubtitleSegments(shortPairSegments());
  assert.equal(mergedNoTurns.length, 1);
});

test("mergeShortSubtitleSegments: a side without dominant speaker stays mergeable", () => {
  // Turn covers under half of the first cue -> no dominant speaker there, so
  // the veto must not fire (missing data means unrestricted, same as music).
  const turns = [
    { speaker: 0, start: 306.9, end: 307.2 },
    { speaker: 1, start: 307.2, end: 309.2 }
  ];
  const merged = mergeShortSubtitleSegments(shortPairSegments(), { speakerTurns: turns });
  assert.equal(merged.length, 1);
});

// ---------------------------------------------------------------------------
// A diarized speaker change blocks every cross-cue text move. Uses the real
// 未決交流|期間のうち… word-split pair, which the repair normally rejoins.
// ---------------------------------------------------------------------------
const { lightNormalizeWordTimedCorrectedSegments } = require("../server.js");

// The 未|決交流 pair: the engine cut mid-word, so the repair moves 未 across.
function wordSplitPair(speakers) {
  return [
    { id: 1, start: "00:01:03,220", end: "00:01:08,980", sourceText: "申立人を委員長に選出する未", ...(speakers ? { speaker: 0 } : {}) },
    { id: 2, start: "00:01:08,980", end: "00:01:12,780", sourceText: "決交流期間のうち30日を合計に参入する", ...(speakers ? { speaker: 1 } : {}) }
  ];
}

test("cross-cue word-split repair moves the severed character when one speaker is talking", () => {
  const repaired = lightNormalizeWordTimedCorrectedSegments(wordSplitPair(false), { sentenceMode: true });
  assert.equal(repaired.length, 2);
  assert.ok(repaired[0].sourceText.endsWith("選出する"), `left kept 未: ${repaired[0].sourceText}`);
  assert.ok(repaired[1].sourceText.startsWith("未決"), `right missing 未: ${repaired[1].sourceText}`);
});

test("cross-cue word-split repair keeps translationSourceText in sync with moved characters", () => {
  const pair = [
    {
      id: 1,
      start: "00:07:15,840",
      end: "00:07:16,942",
      sourceText: "円高進行による売買を行い、その収入が減",
      translationSourceText: "円高進行による売買を行い、その収入が減",
      correctionTrusted: true,
      speaker: 9
    },
    {
      id: 2,
      start: "00:07:16,942",
      end: "00:07:18,960",
      sourceText: "少してきました。",
      translationSourceText: "少してきました。",
      correctionTrusted: true,
      speaker: 9
    }
  ];
  const repaired = lightNormalizeWordTimedCorrectedSegments(pair, { sentenceMode: true });
  assert.equal(repaired[0].sourceText, "円高進行による売買を行い、その収入が");
  assert.equal(repaired[1].sourceText, "減少してきました。");
  assert.equal(repaired[0].translationSourceText, repaired[0].sourceText);
  assert.equal(repaired[1].translationSourceText, repaired[1].sourceText);
});

test("cross-cue word-split repair never moves text across a speaker change", () => {
  const kept = lightNormalizeWordTimedCorrectedSegments(wordSplitPair(true), { sentenceMode: true });
  assert.equal(kept.length, 2);
  assert.equal(kept[0].sourceText, "申立人を委員長に選出する未");
  assert.equal(kept[1].sourceText, "決交流期間のうち30日を合計に参入する");
});
