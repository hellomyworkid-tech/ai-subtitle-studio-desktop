// Unit tests for the translation/correction/segmentation pipeline pure
// functions, required straight out of server.js (SUBTITLE_NO_LISTEN keeps the
// import from binding the port).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-test-data-"));

const {
  parseSrt,
  toSourceSrt,
  buildTranslationPrompt,
  buildTranslationContext,
  chunkTranslationBatches,
  translateWithProvider,
  mergeTranslations,
  sidecarSegmentsToSubtitleSegments,
  shouldBuildSemanticTranscript,
  validateCorrectionHint,
  parseAutoGlossaryTerms,
  mergeGlossaryWithAutoTerms,
  alignCorrectedSentencesToUnits,
  splitAndCorrectSemanticUnits
} = require("../server.js");

function makeSegments(count) {
  return Array.from({ length: count }, (_, index) => ({
    id: index + 1,
    start: `00:00:${String(index * 2).padStart(2, "0")},000`,
    end: `00:00:${String(index * 2 + 1).padStart(2, "0")},000`,
    sourceText: `segment ${index + 1}`
  }));
}

test("buildTranslationPrompt: context markers, glossary, continuation and id rules", () => {
  const allSegments = makeSegments(20);
  const batch = [allSegments[9]];
  const prompt = buildTranslationPrompt(batch, "zh-CN", { glossary: "心臓病 → 心脏病" }, allSegments);

  assert.match(prompt, /CONTEXT BEFORE:/);
  assert.match(prompt, /CONTEXT AFTER:/);
  assert.match(prompt, /Glossary and preferred terms:\n心臓病 → 心脏病/);
  assert.match(prompt, /Keep the same ids, do not merge or split segments\./);
  assert.match(prompt, /each continuation id picks up exactly where the previous id stopped/);
  // The batch target appears between TARGETS and CONTEXT AFTER with its id.
  assert.match(prompt, /TARGETS:\n\[\{"id":10,"text":"segment 10"\}\]/);
});

test("buildTranslationPrompt: no glossary line when glossary is empty", () => {
  const prompt = buildTranslationPrompt([makeSegments(1)[0]], "zh-CN", {});
  assert.doesNotMatch(prompt, /Glossary and preferred terms/);
});

test("buildTranslationContext: at most 5 entries before and after the batch", () => {
  const allSegments = makeSegments(20);

  const middle = buildTranslationContext([allSegments[9]], allSegments);
  assert.deepEqual(middle.before.map((item) => item.id), [5, 6, 7, 8, 9]);
  assert.deepEqual(middle.after.map((item) => item.id), [11, 12, 13, 14, 15]);

  const head = buildTranslationContext([allSegments[0]], allSegments);
  assert.deepEqual(head.before, []);
  assert.deepEqual(head.after.map((item) => item.id), [2, 3, 4, 5, 6]);

  const tail = buildTranslationContext([allSegments[19]], allSegments);
  assert.deepEqual(tail.before.map((item) => item.id), [15, 16, 17, 18, 19]);
  assert.deepEqual(tail.after, []);

  const wide = buildTranslationContext(allSegments.slice(8, 12), allSegments);
  assert.ok(wide.before.length <= 5 && wide.after.length <= 5);
});

test("sidecarSegmentsToSubtitleSegments: text/sourceText normalize, invalid dropped, words pass through (S7 contract)", () => {
  const payload = {
    schema: "ai-subtitle-studio.transcript.v1",
    segments: [
      {
        id: 7,
        start: 0,
        end: 1.5,
        text: "こんにちは",
        words: [{ start: 0, end: 0.5, text: "こんにちは" }]
      },
      { start: 2, end: 3.25, sourceText: "世界" },
      { text: "no timing at all" },
      { start: 5, end: 4, sourceText: "end before start" },
      { start: 6, end: 7, sourceText: "   " }
    ]
  };
  const segments = sidecarSegmentsToSubtitleSegments(payload);

  assert.equal(segments.length, 2);
  // text and sourceText both feed the normalized sourceText field.
  assert.equal(segments[0].sourceText, "こんにちは");
  assert.equal(segments[1].sourceText, "世界");
  // Timing is converted to SRT format.
  assert.equal(segments[0].start, "00:00:00,000");
  assert.equal(segments[0].end, "00:00:01,500");
  assert.equal(segments[1].start, "00:00:02,000");
  assert.equal(segments[1].end, "00:00:03,250");
  // Words are passed through (normalized to startMs/endMs/text).
  assert.deepEqual(segments[0].words, [{ startMs: 0, endMs: 500, text: "こんにちは" }]);
  assert.equal(segments[1].words, undefined);
  // Ids are renumbered sequentially after filtering.
  assert.deepEqual(segments.map((segment) => segment.id), [1, 2]);
});

test("shouldBuildSemanticTranscript: only plain word-sidecar transcripts qualify", () => {
  const loaded = {
    source: "word-sidecar",
    segments: [{ sourceText: "a" }, { sourceText: "b" }],
    sidecar: { config: {} }
  };
  assert.equal(shouldBuildSemanticTranscript("x.raw.srt", loaded), true);
  assert.equal(shouldBuildSemanticTranscript("x.srt", { ...loaded, source: "srt", sidecar: null }), false);
  assert.equal(shouldBuildSemanticTranscript("x.corrected.srt", loaded), false);
  assert.equal(shouldBuildSemanticTranscript("x.semantic.srt", loaded), false);
  assert.equal(
    shouldBuildSemanticTranscript("x.raw.srt", { ...loaded, sidecar: { config: { semanticSegmented: true } } }),
    false
  );
  assert.equal(
    shouldBuildSemanticTranscript("x.raw.srt", { ...loaded, sidecar: { config: { correctionMode: "standard" } } }),
    false
  );
  assert.equal(shouldBuildSemanticTranscript("x.raw.srt", { ...loaded, segments: [{ sourceText: "a" }] }), false);
  assert.equal(shouldBuildSemanticTranscript("x.raw.srt", null), false);
});

test("mergeTranslations: missing id or empty translatedText throws instead of silently truncating", () => {
  const batch = [
    { id: 1, sourceText: "Hello" },
    { id: 2, sourceText: "World" }
  ];

  assert.throws(
    () => mergeTranslations(batch, [{ id: 1, translatedText: "你好" }], "zh-CN"),
    /incomplete JSON: 1\/2 target subtitles missing translatedText/
  );
  assert.throws(
    () => mergeTranslations(batch, [{ id: 1, translatedText: "你好" }, { id: 2, translatedText: "  " }], "zh-CN"),
    /incomplete JSON: 1\/2/
  );

  const merged = mergeTranslations(
    batch,
    [
      { id: 1, translatedText: "你好" },
      { id: 2, translatedText: "世界" }
    ],
    "zh-CN"
  );
  assert.deepEqual(merged.map((segment) => segment.translatedText), ["你好", "世界"]);
});

test("mergeTranslations: non-speech markers fall back to source text without failing the batch", () => {
  const batch = [
    { id: 1, sourceText: "Hello" },
    { id: 2, sourceText: "[Music]" }
  ];
  const merged = mergeTranslations(batch, [{ id: 1, translatedText: "你好" }], "zh-CN");
  assert.deepEqual(merged.map((segment) => segment.translatedText), ["你好", "[Music]"]);
});

test("validateCorrectionHint: overlong rewrites are rejected, reasonable corrections pass", () => {
  const source = "こんにちは世界";
  assert.equal(validateCorrectionHint(source, "あ".repeat(100)), source);
  assert.equal(validateCorrectionHint(source, ""), source);

  const corrected = validateCorrectionHint("私は学生です", "私は学生でした");
  assert.equal(corrected, "私は学生でした");
});

test("parseSrt <-> toSourceSrt round-trip, including multi-line cues", () => {
  const segments = [
    { start: "00:00:01,000", end: "00:00:03,500", sourceText: "First line\nsecond line" },
    { start: "00:00:04,000", end: "00:00:05,250", sourceText: "単独のキュー" }
  ];
  const parsed = parseSrt(toSourceSrt(segments));
  assert.deepEqual(
    parsed.map(({ id, start, end, sourceText }) => ({ id, start, end, sourceText })),
    segments.map((segment, index) => ({ id: index + 1, ...segment }))
  );
});

test("alignCorrectedSentencesToUnits: corrected sentences map back to source word timestamps", () => {
  const units = [
    { text: "私は", startMs: 0, endMs: 400, segmentId: 1 },
    { text: "学生", startMs: 400, endMs: 800, segmentId: 1 },
    { text: "です", startMs: 800, endMs: 1200, segmentId: 1 },
    { text: "昨日", startMs: 1500, endMs: 1900, segmentId: 1 },
    { text: "学校に", startMs: 1900, endMs: 2300, segmentId: 1 },
    { text: "行きました", startMs: 2300, endMs: 3000, segmentId: 1 }
  ];
  // Character-level correction (です -> でした) plus punctuation is accepted.
  const result = alignCorrectedSentencesToUnits(units, ["私は学生でした。", "昨日学校に行きました。"]);
  assert.ok(result.aligned);
  assert.equal(result.aligned.length, 2);
  assert.deepEqual(result.aligned.map((item) => item.text), ["私は学生でした。", "昨日学校に行きました。"]);
  assert.deepEqual(result.aligned.map((item) => [item.startMs, item.endMs]), [[0, 1200], [1500, 3000]]);
  assert.ok(result.confidence >= 0.8, `confidence ${result.confidence}`);
});

test("alignCorrectedSentencesToUnits: divergent or unmappable output is rejected", () => {
  const units = [
    { text: "私は", startMs: 0, endMs: 400 },
    { text: "学生", startMs: 400, endMs: 800 },
    { text: "です", startMs: 800, endMs: 1200 },
    { text: "昨日", startMs: 1500, endMs: 1900 },
    { text: "学校に", startMs: 1900, endMs: 2300 },
    { text: "行きました", startMs: 2300, endMs: 3000 }
  ];
  // A full rewrite falls below the confidence gate.
  assert.equal(alignCorrectedSentencesToUnits(units, ["彼は医者です。", "明日会社に行きます。"]).aligned, null);
  // A duplicated sentence maps to no source words.
  assert.equal(
    alignCorrectedSentencesToUnits(units, ["私は学生です。", "私は学生です。", "昨日学校に行きました。"]).aligned,
    null
  );
  // A much longer answer trips the edit-distance length guard.
  assert.equal(alignCorrectedSentencesToUnits(units, ["a".repeat(60)]).aligned, null);
  // Empty input is a failure, not a crash.
  assert.equal(alignCorrectedSentencesToUnits(units, []).aligned, null);
  assert.equal(alignCorrectedSentencesToUnits([], ["私は学生です。"]).aligned, null);
});

test("splitAndCorrectSemanticUnits: bad model output falls back (null), good output yields timed sentences", async () => {
  const units = [
    { text: "私は", startMs: 0, endMs: 400, segmentId: 1 },
    { text: "学生", startMs: 400, endMs: 800, segmentId: 1 },
    { text: "です", startMs: 800, endMs: 1200, segmentId: 1 },
    { text: "昨日", startMs: 1500, endMs: 1900, segmentId: 1 },
    { text: "学校に", startMs: 1900, endMs: 2300, segmentId: 1 },
    { text: "行きました", startMs: 2300, endMs: 3000, segmentId: 1 }
  ];
  const llmConfig = { provider: "openai", apiKey: "test-key", model: "test-model", targetLanguage: "zh-CN" };

  const ok = await splitAndCorrectSemanticUnits(units, llmConfig, "", {
    requestChat: async () => JSON.stringify(["私は学生でした。", "昨日学校に行きました。"])
  });
  assert.ok(Array.isArray(ok) && ok.length >= 1);
  assert.equal(ok[0].sourceText.startsWith("私は学生"), true);
  assert.equal(ok[0].start, "00:00:00,000");

  // Unaligned garbage -> null so ensureSemanticTranscriptForTranslation falls
  // back to the split-then-correct two-channel pipeline.
  const bad = await splitAndCorrectSemanticUnits(units, llmConfig, "", {
    requestChat: async () => JSON.stringify(["totally unrelated output", "more garbage here"])
  });
  assert.equal(bad, null);

  const unparseable = await splitAndCorrectSemanticUnits(units, llmConfig, "", {
    requestChat: async () => "sorry, I cannot do that"
  });
  assert.equal(unparseable, null);
});

test("parseAutoGlossaryTerms: fenced, prose-wrapped and broken entries are tolerated", () => {
  assert.deepEqual(parseAutoGlossaryTerms('[{"source":"心臓病","target":"心脏病"}]'), [
    { source: "心臓病", target: "心脏病" }
  ]);
  assert.deepEqual(
    parseAutoGlossaryTerms('Here you go:\n```json\n[{"source":"控訴","target":"上诉"}, {"bad": true}, {"source":"x"}]\n```'),
    [{ source: "控訴", target: "上诉" }]
  );
  // Duplicates collapse, alternate key spellings are accepted.
  assert.deepEqual(parseAutoGlossaryTerms('[{"term":"A","translation":"甲"},{"source":"A","target":"乙"}]'), [
    { source: "A", target: "甲" }
  ]);
  assert.deepEqual(parseAutoGlossaryTerms("not json at all"), []);
  assert.deepEqual(parseAutoGlossaryTerms(""), []);
  assert.deepEqual(parseAutoGlossaryTerms('{"source":"not","target":"an array"}'), []);
});

test("mergeGlossaryWithAutoTerms: user glossary wins conflicts, auto terms append", () => {
  const merged = mergeGlossaryWithAutoTerms("心臓病 → 心脏病", [
    { source: "心臓病", target: "心脏疾病" },
    { source: "控訴", target: "上诉" }
  ]);
  assert.equal(merged, "心臓病 → 心脏病\n控訴 → 上诉");
  assert.equal(mergeGlossaryWithAutoTerms("", [{ source: "控訴", target: "上诉" }]), "控訴 → 上诉");
  assert.equal(mergeGlossaryWithAutoTerms("心臓病 → 心脏病", []), "心臓病 → 心脏病");
});

test("chunkTranslationBatches: avoids cutting mid-sentence across concurrent batch seams", () => {
  const segs = Array.from({ length: 20 }, (_, i) => ({
    id: i + 1,
    start: `00:00:${String(i * 2).padStart(2, "0")},000`,
    end: `00:00:${String(i * 2 + 1).padStart(2, "0")},900`,
    sourceText: `文${i + 1}です。`,
    speaker: 6
  }));
  // Nominal cut after #10 lands mid-sentence (same speaker, 0ms gap, no terminal punct).
  segs[9].sourceText = "しかし遠いから時間があり、お年を召してるから";
  segs[9].end = "00:00:20,000";
  segs[10].start = "00:00:20,000";
  segs[10].sourceText = "体力がないと一様に決めてしまってよいのでしょうか。";

  const batches = chunkTranslationBatches(segs, 10);
  const flatIds = batches.flat().map((s) => s.id);
  assert.deepEqual(flatIds, segs.map((s) => s.id));
  // #10 and #11 must stay together in the first batch so neither side duplicates a connective.
  assert.ok(batches[0].some((s) => s.id === 10) && batches[0].some((s) => s.id === 11));
  assert.equal(batches[0].length, 11);
  assert.equal(batches[1].length, 9);
});

test("chunkTranslationBatches: avoids cutting on a trailing comma inside one speaker's sentence", () => {
  const segs = Array.from({ length: 18 }, (_, i) => ({
    id: i + 1,
    start: `00:00:${String(i * 2).padStart(2, "0")},000`,
    end: `00:00:${String(i * 2 + 1).padStart(2, "0")},800`,
    sourceText: `文${i + 1}。`,
    speaker: 6
  }));
  segs[9].sourceText = "例えば私は夜勤の担当だが、";
  segs[9].end = "00:00:19,550";
  segs[10].start = "00:00:20,000"; // 450ms gap, same speaker
  segs[10].sourceText = "あなたは私が長年の睡眠不足を抱えてる危険性を少しでも検討しましたか？";

  const batches = chunkTranslationBatches(segs, 10);
  assert.ok(batches[0].some((s) => s.id === 10) && batches[0].some((s) => s.id === 11));
});

test("chunkTranslationBatches: keeps exact batchSize at terminal punctuation, speaker change, or long pause", () => {
  const segs = Array.from({ length: 20 }, (_, i) => ({
    id: i + 1,
    start: `00:00:${String(i * 2).padStart(2, "0")},000`,
    end: `00:00:${String(i * 2 + 1).padStart(2, "0")},900`,
    sourceText: `文${i + 1}（未完）`,
    speaker: 1
  }));
  // Speaker change between #10 and #11 -> clean seam right at 10.
  segs[10].speaker = 2;
  const batches = chunkTranslationBatches(segs, 10);
  assert.deepEqual(batches.map((b) => b.length), [10, 10]);

  // Same speaker, no punct anywhere -> still bounded and deterministic.
  segs[10].speaker = 1;
  const unpunctuated = chunkTranslationBatches(segs, 10);
  assert.deepEqual(unpunctuated.flat().map((s) => s.id), segs.map((s) => s.id));
  assert.ok(unpunctuated.every((b) => b.length >= 7 && b.length <= 13));
});

test("translateWithProvider: sends unfinished multi-clause sentence in the same batch", async () => {
  const http = require("node:http");
  const seenBatchIdSets = [];
  const mockServer = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      const payload = JSON.parse(body);
      const userMsg = payload.messages.at(-1).content;
      const targetsMatch = userMsg.match(/TARGETS:\n(\[[\s\S]*?\])\n\nCONTEXT AFTER:/);
      const targets = JSON.parse(targetsMatch[1]);
      seenBatchIdSets.push(targets.map((t) => t.id));
      const answer = targets.map((t) => ({ id: t.id, translatedText: `译:${t.id}` }));
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content: JSON.stringify(answer) } }] }));
    });
  });
  await new Promise((resolve) => mockServer.listen(0, "127.0.0.1", resolve));
  try {
    const port = mockServer.address().port;
    const segs = Array.from({ length: 16 }, (_, i) => ({
      id: i + 1,
      start: `00:00:${String(i * 2).padStart(2, "0")},000`,
      end: `00:00:${String(i * 2 + 1).padStart(2, "0")},900`,
      sourceText: `文${i + 1}。`,
      speaker: 6
    }));
    segs[9].sourceText = "しかし遠いから時間があり、お年を召してるから";
    segs[9].end = "00:00:20,000";
    segs[10].start = "00:00:20,000";
    segs[10].sourceText = "体力がないと一様に決めてしまってよいのでしょうか。";

    const out = await translateWithProvider(segs, "zh-CN", {
      provider: "openai",
      baseUrl: `http://127.0.0.1:${port}`,
      apiKey: "test-key",
      model: "test-model",
      batchSize: 10,
      concurrency: 2
    });
    assert.equal(out.length, 16);
    assert.ok(
      seenBatchIdSets.some((ids) => ids.includes(10) && ids.includes(11)),
      `expected #10 and #11 in the same batch, got ${JSON.stringify(seenBatchIdSets)}`
    );
  } finally {
    await new Promise((resolve) => mockServer.close(resolve));
  }
});
