// Unit tests for repairSentenceModeBoundaries (sentence-mode LLM boundary
// repair) and its wiring into prepareWordTimedSegmentsForCorrection.
//
// Original Japanese dialogue with synthetic timestamps. The input has 144
// engine-style cues. Fourteen edits cover merges, splits and shifted cuts.
// The expected timeline is a separate, fixed fixture with 136 output cues.
// The mock chat answers per chunk by filtering the ops fixture to the editable
// index window announced in the user prompt.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-boundary-repair-test-"));

const {
  repairSentenceModeBoundaries,
  prepareWordTimedSegmentsForCorrection,
  parseSrtTime
} = require("../server.js");

const FIXTURE_DIR = path.join(__dirname, "fixtures");
const input = require(path.join(FIXTURE_DIR, "observatory-input.json"));
const opsFixture = require(path.join(FIXTURE_DIR, "observatory-ops.json"));
const expected = require(path.join(FIXTURE_DIR, "observatory-expected.json"));

const LLM_CONFIG = { provider: "openai", apiKey: "test-key", model: "test-model" };

// Editable lines in the user prompt look like "18\t<text>"; context lines are
// prefixed with [上下文] and must not receive ops.
function makeOpsMockChat(ops) {
  return async (messages) => {
    const user = messages.find((message) => message.role === "user")?.content || "";
    const editable = [...user.matchAll(/^(\d+)\t/gm)].map((match) => Number(match[1]));
    const min = Math.min(...editable);
    const max = Math.max(...editable);
    return JSON.stringify({
      ops: ops.filter((op) => op.range[0] >= min && op.range[1] <= max)
    });
  };
}

const fixedMockChat = (payload) => async () => JSON.stringify(payload);

function triples(segments) {
  return segments.map((segment) => ({
    start: segment.start,
    end: segment.end,
    text: segment.text ?? segment.sourceText
  }));
}

test("boundary prompt examples only change cuts and reference the provided cue IDs", async () => {
  let system;
  await repairSentenceModeBoundaries(input.slice(0, 2), LLM_CONFIG, "boundary-examples", {
    requestChat: async (messages) => {
      system = messages.find((message) => message.role === "system").content;
      return JSON.stringify({ ops: [] });
    }
  });
  const examples = [...system.matchAll(/<example>\s*<input>\s*([\s\S]*?)\s*<\/input>\s*<output>\s*([\s\S]*?)\s*<\/output>\s*<\/example>/g)];
  assert.equal(examples.length, 3);
  for (const [, source, response] of examples) {
    const rows = source.split("\n").map((row) => row.split("\t"));
    const { ops } = JSON.parse(response);
    assert.equal(ops.length, 1);
    assert.deepEqual(ops[0].range, [Number(rows[0][0]), Number(rows.at(-1)[0])]);
    assert.equal(ops[0].parts.join(""), rows.map((row) => row[1]).join(""));
  }
});

test("boundary repair reproduces hand-verified ops on synthetic sentence-mode data", async () => {
  const repaired = await repairSentenceModeBoundaries(input, LLM_CONFIG, "boundary-test-golden", {
    requestChat: makeOpsMockChat(opsFixture)
  });

  assert.equal(opsFixture.length, 14);
  assert.equal(expected.length, 136);
  assert.equal(repaired.length, expected.length);
  repaired.forEach((segment, index) => {
    assert.equal(segment.text, expected[index].text, `text mismatch at output index ${index}`);
    const startDelta = Math.abs(parseSrtTime(segment.start) - parseSrtTime(expected[index].start));
    const endDelta = Math.abs(parseSrtTime(segment.end) - parseSrtTime(expected[index].end));
    assert.ok(startDelta <= 1, `start drift ${startDelta}ms at output index ${index}`);
    assert.ok(endDelta <= 1, `end drift ${endDelta}ms at output index ${index}`);
  });

  // Input array is not mutated.
  assert.equal(input.length, 144);
  assert.equal(input[18].text, "今夜の観測会では小さな星まで見えるように屋上の照");
});

test("speaker split remaps the part boundary strictly inside the original span", async () => {
  const repaired = await repairSentenceModeBoundaries(input, LLM_CONFIG, "boundary-test-split", {
    requestChat: makeOpsMockChat(opsFixture)
  });

  const replyIndex = repaired.findIndex((segment) => segment.text === "あの、札はどこですか？");
  assert.ok(replyIndex > 0, "split reply line not found in repaired output");
  const announcement = repaired[replyIndex - 1];
  const reply = repaired[replyIndex];
  assert.equal(announcement.text, "「観測室の扉は午後八時に開きます。受付で青い札を受け取ってください」");

  const spanStart = parseSrtTime(input[20].start);
  const spanEnd = parseSrtTime(input[21].end);
  const boundary = parseSrtTime(announcement.end);
  assert.equal(announcement.start, input[20].start, "first part keeps the range start");
  assert.equal(reply.end, input[21].end, "last part keeps the range end");
  assert.equal(announcement.end, reply.start, "parts are contiguous");
  assert.ok(boundary > spanStart && boundary < spanEnd, `boundary ${boundary} outside (${spanStart}, ${spanEnd})`);
});

test("non-JSON model response falls back to the original segmentation", async () => {
  const repaired = await repairSentenceModeBoundaries(input, LLM_CONFIG, "boundary-test-nonjson", {
    requestChat: async () => "抱歉，我无法处理这个请求。"
  });
  assert.deepEqual(triples(repaired), triples(input));
});

test("text-altering ops are rejected and the whole chunk falls back", async () => {
  const slice = input.slice(16, 24);
  const tampered = [
    {
      range: [2, 3],
      parts: [(slice[2].text + slice[3].text).replace("ましょう", "ましょか")]
    }
  ];
  const repaired = await repairSentenceModeBoundaries(slice, LLM_CONFIG, "boundary-test-tamper", {
    requestChat: fixedMockChat({ ops: tampered })
  });
  assert.deepEqual(triples(repaired), triples(slice));
});

test("out-of-window and overlapping ranges are rejected", async () => {
  const slice = input.slice(16, 24);
  const merged23 = slice[2].text + slice[3].text;
  const merged34 = slice[3].text + slice[4].text;

  const outOfWindow = await repairSentenceModeBoundaries(slice, LLM_CONFIG, "boundary-test-oob", {
    requestChat: fixedMockChat({ ops: [{ range: [2, 99], parts: ["x"] }] })
  });
  assert.deepEqual(triples(outOfWindow), triples(slice));

  const overlapping = await repairSentenceModeBoundaries(slice, LLM_CONFIG, "boundary-test-overlap", {
    requestChat: fixedMockChat({
      ops: [
        { range: [2, 3], parts: [merged23] },
        { range: [3, 4], parts: [merged34] }
      ]
    })
  });
  assert.deepEqual(triples(overlapping), triples(slice));
});

test("empty ops leave the segmentation untouched", async () => {
  const repaired = await repairSentenceModeBoundaries(input.slice(0, 12), LLM_CONFIG, "boundary-test-empty", {
    requestChat: fixedMockChat({ ops: [] })
  });
  assert.deepEqual(triples(repaired), triples(input.slice(0, 12)));
});

test("an LLM cut inside 少しでも is dropped, the parts merge back", async () => {
  // A model may split
  // …危険性を少し | でも検討しましたか？ — severing the fixed phrase 少しでも.
  // With no safe boundary within ±6 chars the cut must be dropped, not kept.
  const slice = [
    { id: 1, start: "00:00:00,000", end: "00:00:04,000", text: "例えば私は夜勤の担当だが" },
    { id: 2, start: "00:00:04,000", end: "00:00:08,000", text: "あなたは私が長年の睡眠不足を抱えている危険性を少しでも検討しましたか？" }
  ];
  const ops = [{
    range: [0, 1],
    parts: ["例えば私は夜勤の担当だが", "あなたは私が長年の睡眠不足を抱えている危険性を少し", "でも検討しましたか？"]
  }];
  const repaired = await repairSentenceModeBoundaries(slice, LLM_CONFIG, "boundary-test-badcut", {
    requestChat: fixedMockChat({ ops })
  });
  assert.equal(repaired.length, 2);
  // The good cut (after だが) survives; the bad one is gone and 少しでも is whole.
  assert.equal(repaired[0].text, "例えば私は夜勤の担当だが");
  assert.equal(repaired[1].text, "あなたは私が長年の睡眠不足を抱えている危険性を少しでも検討しましたか？");
  // Full text conservation.
  assert.equal(repaired.map((segment) => segment.text).join(""), slice.map((segment) => segment.text).join(""));
});

test("cancellation aborts the repair with an error", async () => {
  await assert.rejects(
    () => repairSentenceModeBoundaries(input.slice(0, 12), LLM_CONFIG, "boundary-test-cancel", {
      requestChat: fixedMockChat({ ops: [] }),
      isCancelled: () => true
    }),
    /cancelled/i
  );
});

test("numeric-second times are supported and keep their format", async () => {
  const segments = [
    { start: 1.0, end: 2.0, text: "ルールでありマ" },
    { start: 2.0, end: 3.5, text: "ナーだと考えませんか？" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "boundary-test-numeric", {
    requestChat: fixedMockChat({
      ops: [{ range: [0, 1], parts: ["ルールでありマナーだと考えませんか？"] }]
    })
  });
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].text, "ルールでありマナーだと考えませんか？");
  assert.equal(repaired[0].start, 1.0);
  assert.equal(repaired[0].end, 3.5);
});

test("prepareWordTimedSegmentsForCorrection runs boundary repair before normalization", async () => {
  const segments = [
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "暗い場所では隣の人に明かりを向けないのが基本のルールでありマ" },
    { start: "00:00:02,000", end: "00:00:03,500", sourceText: "ナーだと考えませんか？" },
    { start: "00:00:04,000", end: "00:00:05,000", sourceText: "歩けるか？" }
  ];
  const sidecar = { sentenceMode: true, engine: "faster-whisper-xxl" };
  const mock = fixedMockChat({
    ops: [{ range: [0, 1], parts: ["暗い場所では隣の人に明かりを向けないのが基本のルールでありマナーだと考えませんか？"] }]
  });

  const repaired = await prepareWordTimedSegmentsForCorrection(segments, sidecar, LLM_CONFIG, "boundary-test-prepare", {
    requestChat: mock
  });
  assert.equal(repaired.length, 2);
  assert.equal(repaired[0].sourceText, "暗い場所では隣の人に明かりを向けないのが基本のルールでありマナーだと考えませんか？");
  assert.equal(repaired[0].start, "00:00:01,000");
  assert.equal(repaired[0].end, "00:00:03,500");
  assert.equal(repaired[0].id, 1);
  assert.equal(repaired[1].sourceText, "歩けるか？");
  assert.equal(repaired[1].id, 2);

  // boundaryRepair: false keeps the engine segmentation without any LLM call.
  const untouched = await prepareWordTimedSegmentsForCorrection(
    segments,
    sidecar,
    { ...LLM_CONFIG, boundaryRepair: false },
    "boundary-test-prepare-off",
    {
      requestChat: async () => {
        throw new Error("must not be called");
      }
    }
  );
  assert.equal(untouched.length, 3);
  assert.equal(untouched[0].sourceText, segments[0].sourceText);
});
