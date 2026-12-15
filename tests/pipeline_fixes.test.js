// Unit tests for the 2026-07 pipeline fix batch:
//   M1  writeSemanticTranscriptSidecar: music/speaker/correction fields pass
//       through, sentenceMode/speakerTurns survive, and a sentence-mode
//       sidecar is written even when it carries no word list
//   M7  repairSentenceModeBoundaries: second-pass repair over chunk seams
//   M8  repair parts: speaker re-attribution from speakerTurns, aux text
//       fields cleared by the readability rule, word-timing fields dropped
//   M9  splitSegmentsAtSpeakerTurns: ratio cuts snap to safe split points
//   M10 translateWithProvider: music skip runs before translation memory
//   M14 handleCorrectTranscript: failure/partial branch readability split
//   small items: per-unit time format in repair, bad segments skipped instead
//   of aborting, per-op monotonic drop, text-only backfill in
//   normalizeCorrectedSegmentShape, dense id renumbering, prompt whitespace
//   normalization
//   ♪   wrapMusicMarkers in SRT/VTT/ASS output (idempotent)
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-pipeline-fixes-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;
delete process.env.LLM_API_KEY;

const {
  repairSentenceModeBoundaries,
  splitSegmentsAtSpeakerTurns,
  splitSegmentsForReadability,
  writeCorrectedTranscriptSidecar,
  writeSemanticTranscriptSidecar,
  sidecarSegmentsToSubtitleSegments,
  isMusicSubtitleSegment,
  translateWithProvider,
  recordTranslationMemoryEntries,
  saveTranslationMemory,
  handleCorrectTranscript,
  normalizeCorrectedSegmentShape,
  toSrt,
  toVtt,
  toAss,
  wrapMusicMarkers
} = require("../server.js");

const LLM_CONFIG = { provider: "openai", apiKey: "test-key", model: "test-model" };
const fixedMockChat = (payload) => async () => JSON.stringify(payload);

function formatSrt(ms) {
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor((ms % 3600000) / 60000);
  const seconds = Math.floor((ms % 60000) / 1000);
  const millis = Math.floor(ms % 1000);
  const pad = (value, length = 2) => String(value).padStart(length, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)},${pad(millis, 3)}`;
}

function editableIndexesOf(userPrompt) {
  return [...userPrompt.matchAll(/^(\d+)\t/gm)].map((match) => Number(match[1]));
}

// ---------------------------------------------------------------------------
// M1: semantic sidecar field preservation
// ---------------------------------------------------------------------------

function semanticSidecarPath(name) {
  const dir = path.join(APP_DATA_DIR, "transcripts");
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, name);
}

test("M1: sentence-mode sidecar without words is written, fields and payload survive", () => {
  const sidecarPath = semanticSidecarPath("m1-case.semantic.segments.json");
  const sourceSidecar = {
    schema: "ai-subtitle-studio.transcript.v1",
    sentenceMode: true,
    engine: "faster-whisper-xxl",
    language: "ja",
    languageProbability: 0.97,
    duration: 8,
    speakerTurns: [
      { speaker: 0, start: 0, end: 4 },
      { speaker: 1, start: 4, end: 8 }
    ],
    config: { engine: "faster-whisper-xxl" },
    words: []
  };
  const semanticSegments = [
    {
      id: 1,
      start: "00:00:00,000",
      end: "00:00:04,000",
      sourceText: "♪夜空に輝く星♪",
      rawSourceText: "♪夜空に輝く星♪",
      translationSourceText: "♪夜空に輝く星♪",
      music: true,
      speaker: 0
    },
    {
      id: 2,
      start: "00:00:04,000",
      end: "00:00:08,000",
      sourceText: "申立人を委員長に選出する。",
      correctionText: "申立人を委員長に選出する",
      speaker: 1
    }
  ];

  writeSemanticTranscriptSidecar(sidecarPath, sourceSidecar, semanticSegments);
  assert.ok(fs.existsSync(sidecarPath), "semantic sidecar was not written for a wordless sentence-mode sidecar");
  const payload = JSON.parse(fs.readFileSync(sidecarPath, "utf8"));

  // Payload keeps engine, sentenceMode and speakerTurns for downstream passes.
  assert.equal(payload.engine, "faster-whisper-xxl");
  assert.equal(payload.sentenceMode, true);
  assert.deepEqual(payload.speakerTurns, sourceSidecar.speakerTurns);
  assert.deepEqual(payload.words, []);
  assert.equal(payload.config.semanticSegmented, true);

  const correctedSidecarPath = semanticSidecarPath("m1-case.corrected.segments.json");
  writeCorrectedTranscriptSidecar(
    correctedSidecarPath,
    { ...sourceSidecar, engine: "cohere-crispasr" },
    semanticSegments,
    { mode: "standard", correctedCount: 2, pendingCount: 0 }
  );
  const correctedPayload = JSON.parse(fs.readFileSync(correctedSidecarPath, "utf8"));
  assert.equal(correctedPayload.engine, "cohere-crispasr");

  // Segment-level fields pass through.
  assert.equal(payload.segments.length, 2);
  assert.equal(payload.segments[0].music, true);
  assert.equal(payload.segments[0].speaker, 0);
  assert.equal(payload.segments[0].rawSourceText, "♪夜空に輝く星♪");
  assert.equal(payload.segments[0].translationSourceText, "♪夜空に輝く星♪");
  assert.equal(payload.segments[1].speaker, 1);
  assert.equal(payload.segments[1].correctionText, "申立人を委員長に選出する");
  assert.ok(!("music" in payload.segments[1]), "non-music segment must not gain a music flag");
  assert.ok(!("rawSourceText" in payload.segments[1]), "empty aux fields stay absent");

  // Round-trip: a second translation reads back music/speaker/correction
  // fields, so music skipping and resume text matching keep working.
  const rebuilt = sidecarSegmentsToSubtitleSegments(payload);
  assert.equal(rebuilt.length, 2);
  assert.equal(isMusicSubtitleSegment(rebuilt[0]), true);
  assert.equal(rebuilt[0].speaker, 0);
  assert.equal(rebuilt[0].translationSourceText, "♪夜空に輝く星♪");
  assert.equal(rebuilt[1].correctionText, "申立人を委員長に選出する");
});

test("M1: non-sentence-mode sidecar without words still skips the write", () => {
  const sidecarPath = semanticSidecarPath("m1-skip.semantic.segments.json");
  writeSemanticTranscriptSidecar(
    sidecarPath,
    { schema: "ai-subtitle-studio.transcript.v1", words: [] },
    [{ id: 1, start: "00:00:00,000", end: "00:00:01,000", sourceText: "テスト" }]
  );
  assert.ok(!fs.existsSync(sidecarPath), "wordless non-sentence-mode sidecar must keep the old no-write behaviour");
});

// ---------------------------------------------------------------------------
// M7: seam second-pass repair
// ---------------------------------------------------------------------------

function makeSeamSegments() {
  const segments = [];
  for (let index = 0; index < 45; index += 1) {
    segments.push({
      start: formatSrt(index * 2000),
      end: formatSrt(index * 2000 + 1500),
      sourceText: `セリフその${index}です。`
    });
  }
  return segments;
}

test("M7: a merge straddling the chunk seam is fixed by the second pass", async () => {
  const segments = makeSeamSegments();
  // Engine cut a word exactly on the chunk boundary (unit 39 | 40).
  segments[39].sourceText = "暗い場所では隣の人に明かりを向けないのが基本のルールでありマ";
  segments[40].sourceText = "ナーだと考えませんか？";
  const merged = "暗い場所では隣の人に明かりを向けないのが基本のルールでありマナーだと考えませんか？";

  const calls = [];
  const requestChat = async (messages) => {
    const user = String(messages.find((message) => message.role === "user")?.content || "");
    calls.push(user);
    const editable = editableIndexesOf(user);
    if (editable.includes(39) && editable.includes(40)) {
      return JSON.stringify({ ops: [{ range: [39, 40], parts: [merged] }] });
    }
    return JSON.stringify({ ops: [] });
  };

  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "m7-seam-merge", { requestChat });

  // 2 first-round chunks + exactly 1 seam call (only the 39|40 junction is
  // editable for the merge; the first round can never propose it).
  assert.equal(calls.length, 3);
  assert.equal(repaired.length, 44);
  assert.equal(repaired[39].sourceText, merged);
  assert.equal(repaired[39].start, segments[39].start);
  assert.equal(repaired[39].end, segments[40].end);
  // Full text conservation across the whole file.
  assert.equal(
    repaired.map((segment) => segment.sourceText).join(""),
    segments.map((segment) => segment.sourceText).join("")
  );
});

test("M7: the seam calls run concurrently and apply exactly as one by one", async () => {
  // 125 cues: 4 first-round chunks, seams at 40, 80 and 120 — each window is
  // ±5 units, so the three seams can never touch the same cue.
  const segments = [];
  for (let index = 0; index < 125; index += 1) {
    segments.push({ start: formatSrt(index * 2000), end: formatSrt(index * 2000 + 1500), sourceText: `セリフその${index}です` });
  }
  const seams = [40, 80, 120];
  for (const boundary of seams) {
    segments[boundary - 1].sourceText = `境界${boundary}の前半で`;
    segments[boundary].sourceText = `後半です。`;
  }
  let inFlight = 0;
  let maxInFlight = 0;
  let seamCalls = 0;
  const requestChat = async (messages) => {
    const user = String(messages.find((message) => message.role === "user")?.content || "");
    const editable = editableIndexesOf(user);
    const seam = seams.find((boundary) => editable.includes(boundary - 1) && editable.includes(boundary) && editable.length < 20);
    if (seam === undefined) {
      return JSON.stringify({ ops: [] });
    }
    seamCalls += 1;
    inFlight += 1;
    maxInFlight = Math.max(maxInFlight, inFlight);
    await new Promise((resolve) => setTimeout(resolve, 40));
    inFlight -= 1;
    return JSON.stringify({ ops: [{ range: [seam - 1, seam], parts: [`境界${seam}の前半で後半です。`] }] });
  };

  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "m7-seam-concurrent", { requestChat });

  assert.equal(seamCalls, 3);
  assert.ok(maxInFlight >= 2, `seam calls ran one by one (max in flight ${maxInFlight})`);
  assert.equal(repaired.length, 122);
  for (const boundary of seams) {
    assert.ok(repaired.some((segment) => segment.sourceText === `境界${boundary}の前半で後半です。` &&
      segment.start === segments[boundary - 1].start && segment.end === segments[boundary].end), `seam ${boundary}`);
  }
  assert.equal(repaired.map((segment) => segment.sourceText).join(""), segments.map((segment) => segment.sourceText).join(""));
});

test("M7: a seam already covered by a first-round op is not repaired twice", async () => {
  const segments = makeSeamSegments();
  const text38 = segments[38].sourceText;
  const text39 = segments[39].sourceText;
  const text40 = segments[40].sourceText;

  const calls = [];
  const requestChat = async (messages) => {
    const user = String(messages.find((message) => message.role === "user")?.content || "");
    calls.push(user);
    const editable = editableIndexesOf(user);
    const ops = [];
    if (editable.includes(38) && editable.includes(39)) {
      ops.push({ range: [38, 39], parts: [text38 + text39] });
    }
    if (editable.includes(39) && editable.includes(40)) {
      ops.push({ range: [39, 40], parts: [text39 + text40] });
    }
    return JSON.stringify({ ops });
  };

  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "m7-seam-dedupe", { requestChat });

  // Round one accepts [38,39]; the seam junction (39 covered) is skipped, so
  // no third call happens and nothing is double-applied.
  assert.equal(calls.length, 2);
  assert.equal(repaired.length, 44);
  assert.equal(repaired[38].sourceText, text38 + text39);
  assert.equal(repaired[39].sourceText, text40);
  assert.equal(
    repaired.map((segment) => segment.sourceText).join(""),
    segments.map((segment) => segment.sourceText).join("")
  );
});

// ---------------------------------------------------------------------------
// M8: repair parts re-label speaker and clear aux/word fields
// ---------------------------------------------------------------------------

const M8_TEXT = "私の父は今も現役だが毎週末にデザイン教室に通っておりしかも作品の仕上がり具合からかなりの熟練者だと分かる";
const M8_PART1 = "私の父は今も現役だが毎週末にデザイン教室に通っており";
const M8_PART2 = "しかも作品の仕上がり具合からかなりの熟練者だと分かる";

function m8Segments() {
  return [
    {
      id: 1,
      start: "00:00:00,000",
      end: "00:00:06,000",
      sourceText: M8_TEXT,
      rawSourceText: "私の父は今も現役だが（訂正前の別表現）",
      correctionText: M8_TEXT,
      translationSourceText: "",
      speaker: 0,
      words: [{ text: "いえ", startMs: 0, endMs: 400 }],
      wordStart: 2,
      wordEnd: 5,
      timingSource: "word"
    },
    { id: 2, start: "00:00:06,000", end: "00:00:08,000", sourceText: "次のセリフです。", speaker: 1 }
  ];
}

test("M8: split parts are re-attributed by speakerTurns and lose whole-cue aux/word fields", async () => {
  const speakerTurns = [
    { speaker: 0, start: 0, end: 3 },
    { speaker: 1, start: 3, end: 6 }
  ];
  const repaired = await repairSentenceModeBoundaries(m8Segments(), LLM_CONFIG, "m8-parts", {
    speakerTurns,
    requestChat: fixedMockChat({ ops: [{ range: [0, 0], parts: [M8_PART1, M8_PART2] }] })
  });

  assert.equal(repaired.length, 3);
  assert.equal(repaired[0].sourceText, M8_PART1);
  assert.equal(repaired[1].sourceText, M8_PART2);
  assert.equal(repaired[0].start, "00:00:00,000");
  assert.equal(repaired[0].end, "00:00:03,000");
  assert.equal(repaired[1].start, "00:00:03,000");
  // Speaker comes from the turn covering each part's span, not the cue's.
  assert.equal(repaired[0].speaker, 0);
  assert.equal(repaired[1].speaker, 1);
  // Aux fields follow the readability rule: the field equal to the original
  // text maps onto each part; the divergent raw text is cleared.
  assert.equal(repaired[0].correctionText, M8_PART1);
  assert.equal(repaired[1].correctionText, M8_PART2);
  assert.equal(repaired[0].rawSourceText, "");
  assert.equal(repaired[1].rawSourceText, "");
  // Word-level spans of the pre-repair cue must not survive on the parts.
  for (const part of [repaired[0], repaired[1]]) {
    assert.ok(!("words" in part), "part keeps stale words");
    assert.ok(!("wordStart" in part), "part keeps stale wordStart");
    assert.ok(!("wordEnd" in part), "part keeps stale wordEnd");
    assert.ok(!("timingSource" in part), "part keeps stale timingSource");
  }
  // The untouched segment passes through with everything intact.
  assert.equal(repaired[2].sourceText, "次のセリフです。");
  assert.equal(repaired[2].speaker, 1);
});

test("M8: without speakerTurns the parts keep the inherited speaker (compatible default)", async () => {
  const repaired = await repairSentenceModeBoundaries(m8Segments(), LLM_CONFIG, "m8-no-turns", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 0], parts: [M8_PART1, M8_PART2] }] })
  });
  assert.equal(repaired.length, 3);
  assert.equal(repaired[0].speaker, 0);
  assert.equal(repaired[1].speaker, 0);
});

// ---------------------------------------------------------------------------
// M9: speaker-turn cuts snap to safe split points
// ---------------------------------------------------------------------------

test("M9: a ratio cut near a CJK grammar boundary snaps to it instead of cutting mid-word", () => {
  // 28 CJK chars, turn boundary at half the time -> ratio offset 14 lands
  // inside いる|しかも; the safe point before しかも (offset 15) is within ±10.
  const text = "彼は毎日朝早く起きて走っているしかも夜もジムで鍛えている";
  const sidecar = {
    speakerTurns: [
      { speaker: 0, start: 0, end: 5 },
      { speaker: 1, start: 5, end: 10 }
    ]
  };
  const segments = [{ start: "00:00:00,000", end: "00:00:10,000", sourceText: text, speaker: 0 }];
  const result = splitSegmentsAtSpeakerTurns(segments, sidecar, { taskId: "m9-snap" });
  assert.equal(result.length, 2);
  assert.equal(result[0].sourceText, "彼は毎日朝早く起きて走っている");
  assert.equal(result[1].sourceText, "しかも夜もジムで鍛えている");
  assert.equal(result[0].sourceText + result[1].sourceText, text);
  // The split time is still exactly the turn boundary.
  assert.equal(result[0].end, "00:00:05,000");
  assert.equal(result[1].start, "00:00:05,000");
  assert.equal(result[0].speaker, 0);
  assert.equal(result[1].speaker, 1);
});

// ---------------------------------------------------------------------------
// M10: music skip runs before translation memory
// ---------------------------------------------------------------------------

function seedMusicMemory() {
  const memoryDir = path.join(APP_DATA_DIR, "translations");
  fs.mkdirSync(memoryDir, { recursive: true });
  const memoryPath = path.join(memoryDir, ".m10-test.translation-memory.json");
  const memory = { entries: {} };
  recordTranslationMemoryEntries(
    memory,
    [
      { id: 1, sourceText: "♪夜空に輝く星♪。", translatedText: "旧记忆里的音乐译文。" },
      { id: 2, sourceText: "普通のセリフ。", translatedText: "记忆中的普通译文。" }
    ],
    "zh-CN",
    "test-model"
  );
  saveTranslationMemory(memoryPath, memory);
  return memoryPath;
}

function m10Segments() {
  return [
    { id: 1, start: "00:00:00,000", end: "00:00:01,000", sourceText: "♪夜空に輝く星♪。" },
    { id: 2, start: "00:00:01,000", end: "00:00:02,000", sourceText: "普通のセリフ。" }
  ];
}

test("M10: with skipMusicTranslation the stale music memory entry is not served", async () => {
  const memoryPath = seedMusicMemory();
  const translated = await translateWithProvider(
    m10Segments(),
    "zh-CN",
    { provider: "openai", skipMusicTranslation: true, batchSize: 10 },
    "m10-music-before-memory",
    { memoryPath }
  );
  // The music cue keeps its source text (not the memorized translation) and
  // is marked internally; the plain cue still hits the memory.
  assert.equal(translated[0].translatedText, "♪夜空に輝く星♪。");
  assert.equal(translated[0].musicSkipped, true);
  assert.equal(translated[1].translatedText, "记忆中的普通译文。");
  assert.equal(translated[1].musicSkipped, undefined);
});

test("M10: without skipMusicTranslation the same memory entry is served (control)", async () => {
  const memoryPath = seedMusicMemory();
  const translated = await translateWithProvider(
    m10Segments(),
    "zh-CN",
    { provider: "openai", batchSize: 10 },
    "m10-music-memory-control",
    { memoryPath }
  );
  assert.equal(translated[0].translatedText, "旧记忆里的音乐译文。");
  assert.equal(translated[0].musicSkipped, undefined);
});

// ---------------------------------------------------------------------------
// M14: correction failure branch runs the readability split
// ---------------------------------------------------------------------------

function mockJsonRequest(payload, taskId) {
  const req = Readable.from([Buffer.from(JSON.stringify(payload), "utf8")]);
  req.headers = { "x-task-id": taskId };
  return req;
}

function mockResponse() {
  return {
    status: 0,
    body: "",
    writeHead(status) {
      this.status = status;
    },
    end(body) {
      this.body = String(body || "");
    }
  };
}

test("M14: a failed correction still writes readability-split sentence-mode cues", async () => {
  const longText = "観測所に着くころには雨がやんでいました。雲が消えるまでここで一緒に待ちましょう！";
  const transcriptsDir = path.join(APP_DATA_DIR, "transcripts");
  fs.mkdirSync(transcriptsDir, { recursive: true });
  fs.writeFileSync(
    path.join(transcriptsDir, "m14-test.srt"),
    `1\n00:00:00,000 --> 00:00:06,400\n${longText}\n\n2\n00:00:06,400 --> 00:00:08,000\n歩けるか？\n`,
    "utf8"
  );
  fs.writeFileSync(
    path.join(transcriptsDir, "m14-test.segments.json"),
    JSON.stringify({
      schema: "ai-subtitle-studio.transcript.v1",
      sentenceMode: true,
      language: "ja",
      duration: 8,
      config: {},
      words: [],
      segments: [
        { id: 1, start: 0, end: 6.4, sourceText: longText },
        { id: 2, start: 6.4, end: 8, sourceText: "歩けるか？" }
      ]
    }),
    "utf8"
  );

  // provider openai without an API key makes the correction provider throw
  // immediately (no network); the catch branch must still split long cues.
  const req = mockJsonRequest(
    {
      file: "data/transcripts/m14-test.srt",
      mode: "standard",
      llmConfig: { provider: "openai", apiKey: "", model: "test-model" }
    },
    "m14-failure-split"
  );
  const res = mockResponse();
  await handleCorrectTranscript(req, res);

  assert.equal(res.status, 200);
  const payload = JSON.parse(res.body);
  assert.equal(payload.ok, true);
  assert.ok(payload.warning, "expected a provider-failure warning");
  assert.equal(payload.correctedCount, 0);
  assert.equal(payload.pendingCount, 2);
  // The long cue is split at its 。 boundary even though correction failed.
  assert.equal(payload.segments.length, 3);
  assert.equal(payload.segments[0].sourceText, "観測所に着くころには雨がやんでいました。");
  assert.equal(payload.segments[1].sourceText, "雲が消えるまでここで一緒に待ちましょう！");
  assert.equal(payload.segments[2].sourceText, "歩けるか？");
  assert.deepEqual(payload.segments.map((segment) => segment.id), [1, 2, 3]);
  // The corrected SRT on disk mirrors the split output.
  const correctedSrt = fs.readFileSync(path.join(transcriptsDir, "m14-test.corrected.srt"), "utf8");
  assert.ok(correctedSrt.includes("雲が消えるまでここで一緒に待ちましょう！"));
});

// ---------------------------------------------------------------------------
// Small items
// ---------------------------------------------------------------------------

test("small: repair part times follow each source segment's own format, not segments[0]'s", async () => {
  const segments = [
    { start: 0, end: 1, text: "先頭は数値時間。" },
    { start: "00:00:01,000", end: "00:00:02,500", sourceText: "先に着いた人が後から来た人に" },
    { start: "00:00:02,500", end: "00:00:04,000", sourceText: "席を譲るのが当然だ" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "small-time-format", {
    requestChat: fixedMockChat({ ops: [{ range: [1, 2], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }] })
  });
  assert.equal(repaired.length, 2);
  // The merged part inherits the SRT string format of units[1], not the
  // numeric format of segments[0].
  assert.equal(typeof repaired[1].start, "string");
  assert.equal(repaired[1].start, "00:00:01,000");
  assert.equal(repaired[1].end, "00:00:04,000");
  assert.equal(repaired[0].start, 0);
});

test("small: empty-text and time-inverted segments are skipped, not a whole-pass abort", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "あいうえお。" },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "かきくけこ。" },
    { start: "00:00:02,000", end: "00:00:03,000", sourceText: "   " },
    { start: "00:00:04,000", end: "00:00:03,000", sourceText: "逆転している。" },
    { start: "00:00:05,000", end: "00:00:06,000", sourceText: "さしすせそ。" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "small-bad-segments", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 1], parts: ["あいうえお。かきくけこ。"] }] })
  });
  assert.equal(repaired.length, 4);
  assert.equal(repaired[0].sourceText, "あいうえお。かきくけこ。");
  // The locked segments pass through untouched (same object references).
  assert.equal(repaired[1], segments[2]);
  assert.equal(repaired[2], segments[3]);
  assert.equal(repaired[3].sourceText, "さしすせそ。");
});

test("small: an op with non-monotonic part times is dropped alone, other ops still apply", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "aaaa" },
    { start: "00:00:05,000", end: "00:00:06,000", sourceText: "bbbb" },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "cccc" },
    { start: "00:00:07,000", end: "00:00:08,000", sourceText: "dddd" },
    { start: "00:00:08,000", end: "00:00:09,000", sourceText: "eeee" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "small-per-op-drop", {
    requestChat: fixedMockChat({
      ops: [
        // units[1].start (5s) > units[2].end (2s): interpolation can never be
        // monotonic, so exactly this op is dropped.
        { range: [1, 2], parts: ["bbbbcccc"] },
        { range: [3, 4], parts: ["ddddeeee"] }
      ]
    })
  });
  assert.equal(repaired.length, 4);
  assert.equal(repaired[0].sourceText, "aaaa");
  assert.equal(repaired[1].sourceText, "bbbb");
  assert.equal(repaired[2].sourceText, "cccc");
  assert.equal(repaired[3].sourceText, "ddddeeee");
  assert.equal(repaired[3].start, "00:00:07,000");
  assert.equal(repaired[3].end, "00:00:09,000");
});

test("small: normalizeCorrectedSegmentShape backfills sourceText from text-only segments", () => {
  const shaped = normalizeCorrectedSegmentShape({ start: "00:00:01,000", end: "00:00:02,000", text: "テストです。" }, 0);
  assert.ok(shaped, "text-only segment must not be dropped");
  assert.equal(shaped.sourceText, "テストです。");
  assert.equal(normalizeCorrectedSegmentShape({ start: "00:00:01,000", end: "00:00:02,000" }, 0), null);
});

test("small: readability split renumbers dense and off-sequence id lists", () => {
  const longText = "観測所に着くころには雨がやんでいました。雲が消えるまでここで一緒に待ちましょう！";
  // Dense ids: a split would duplicate id 1 without renumbering.
  const dense = splitSegmentsForReadability([
    { id: 1, start: "00:00:01,000", end: "00:00:06,400", sourceText: longText },
    { id: 2, start: "00:00:06,400", end: "00:00:08,000", sourceText: "歩けるか？" }
  ]);
  assert.equal(dense.length, 3);
  assert.deepEqual(dense.map((segment) => segment.id), [1, 2, 3]);
  // Off-sequence ids anywhere in the list (not just segments[0]) renumber too.
  const off = splitSegmentsForReadability([
    { id: 1, start: "00:00:01,000", end: "00:00:06,400", sourceText: longText },
    { id: 9, start: "00:00:06,400", end: "00:00:08,000", sourceText: "歩けるか？" }
  ]);
  assert.deepEqual(off.map((segment) => segment.id), [1, 2, 3]);
});

test("small: repair prompt collapses embedded newlines, validation still conserves text", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,500", sourceText: "先に着いた人が\n後から来た人に席を" },
    { start: "00:00:01,500", end: "00:00:03,000", sourceText: "譲るのが当然だ" }
  ];
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "small-prompt-normalize", {
    requestChat: async (messages) => {
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["先に着いた人が 後から来た人に席を譲るのが当然だ"] }] });
    }
  });
  // The cue line is a single tab-separated line (space, not newline).
  assert.ok(seenUser.includes("0\t先に着いた人が 後から来た人に席を"), seenUser);
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が 後から来た人に席を譲るのが当然だ");
});

// ---------------------------------------------------------------------------
// ♪ music markers in SRT/VTT/ASS output
// ---------------------------------------------------------------------------

test("wrapMusicMarkers: wraps, tolerates missing sides, idempotent", () => {
  assert.equal(wrapMusicMarkers("夜空に輝く星"), "♪夜空に輝く星♪");
  assert.equal(wrapMusicMarkers("♪夜空に輝く星♪"), "♪夜空に輝く星♪");
  assert.equal(wrapMusicMarkers("♫夜空に輝く星"), "♫夜空に輝く星♪");
  assert.equal(wrapMusicMarkers("夜空に輝く星♪"), "♪夜空に輝く星♪");
  assert.equal(wrapMusicMarkers(wrapMusicMarkers("夜空に輝く星")), "♪夜空に輝く星♪");
  assert.equal(wrapMusicMarkers(""), "");
  assert.equal(wrapMusicMarkers(null), "");
});

function musicOutputSegments() {
  return [
    { id: 1, start: "00:00:00,000", end: "00:00:02,000", sourceText: "夜空に輝く星", translatedText: "夜空中闪耀的星", music: true },
    { id: 2, start: "00:00:02,000", end: "00:00:04,000", sourceText: "普通のセリフ", translatedText: "普通的台词" }
  ];
}

test("♪: SRT wraps music cues in translated and bilingual modes, others untouched", () => {
  const translated = toSrt(musicOutputSegments(), "translated");
  assert.ok(translated.includes("♪夜空中闪耀的星♪"));
  assert.ok(!translated.includes("♪普通的台词♪"));
  assert.ok(translated.includes("普通的台词"));

  const bilingual = toSrt(musicOutputSegments(), "bilingual");
  assert.ok(bilingual.includes("♪夜空中闪耀的星♪\n♪夜空に輝く星♪"));
  assert.ok(bilingual.includes("普通的台词\n普通のセリフ"));
});

test("♪: VTT wraps music cues the same way", () => {
  const vtt = toVtt(musicOutputSegments(), "translated");
  assert.ok(vtt.startsWith("WEBVTT"));
  assert.ok(vtt.includes("♪夜空中闪耀的星♪"));
  assert.ok(!vtt.includes("♪普通的台词♪"));
  const bilingual = toVtt(musicOutputSegments(), "bilingual");
  assert.ok(bilingual.includes("♪夜空中闪耀的星♪\n♪夜空に輝く星♪"));
});

test("♪: ASS wraps music cues in single, inline and dual paths", () => {
  const single = toAss(musicOutputSegments(), "translated", {});
  const singleMusicLine = single.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("夜空中闪耀"));
  assert.ok(singleMusicLine.includes("♪夜空中闪耀的星♪"), singleMusicLine);
  const singlePlainLine = single.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("普通的台词"));
  assert.ok(!singlePlainLine.includes("♪"), singlePlainLine);

  const inline = toAss(musicOutputSegments(), "bilingual", {});
  const inlineMusicLine = inline.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("夜空中闪耀"));
  assert.ok(inlineMusicLine.includes("♪夜空中闪耀的星♪"), inlineMusicLine);
  assert.ok(inlineMusicLine.includes("♪夜空に輝く星♪"), inlineMusicLine);
  const inlinePlainLine = inline.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("普通的台词"));
  assert.ok(!inlinePlainLine.includes("♪"), inlinePlainLine);

  const dual = toAss(musicOutputSegments(), "bilingual", { assStyleMode: "dual" });
  const dualLines = dual.split("\n").filter((line) => line.startsWith("Dialogue:"));
  assert.equal(dualLines.length, 4);
  const dualMusicLines = dualLines.filter((line) => line.includes("夜空"));
  assert.equal(dualMusicLines.length, 2);
  for (const line of dualMusicLines) {
    assert.ok(line.includes("♪"), line);
  }
  for (const line of dualLines.filter((entry) => entry.includes("普通"))) {
    assert.ok(!line.includes("♪"), line);
  }
});

test("♪: already-wrapped text is not double-wrapped in any format", () => {
  const wrapped = [
    { id: 1, start: "00:00:00,000", end: "00:00:02,000", sourceText: "♪夜空に輝く星♪", translatedText: "♪夜空中闪耀的星♪" }
  ];
  const srt = toSrt(wrapped, "bilingual");
  assert.ok(!srt.includes("♪♪"), srt);
  assert.ok(srt.includes("♪夜空中闪耀的星♪\n♪夜空に輝く星♪"));
  const ass = toAss(wrapped, "bilingual", {});
  assert.ok(!ass.includes("♪♪"), ass);
  const vtt = toVtt(wrapped, "translated");
  assert.ok(!vtt.includes("♪♪"), vtt);
  assert.ok(vtt.includes("♪夜空中闪耀的星♪"));
});
