// Regression tests for defects found by the 2026-10-08 real-LLM A/B run
// (gemini-3-flash-preview on a Japanese dialogue sample):
//   1. translation: a hard-coded legal term list appended "，上诉"/"，自白" to
//      translations that already rendered the term (控訴審 -> 二审, 自白 ->
//      供词) — 15/15 firings across 7 real outputs were junk;
//   2. sentence-boundary repair: the model's echo drifts (Japanese kanji ->
//      simplified Chinese, ?! -> ？！), which failed text conservation and, with
//      one bad op, discarded every repair of the 40-cue chunk (2-3 of 4 chunks
//      lost per run); transient transport errors skipped a chunk silently;
//   3. correction: a one-character Hangul injection (植物の勉強 ->
//      植物의勉強) passed every similarity check into the Japanese line;
//   4. correction latency: ~2% of correction calls hang until the 120s
//      timeout (4 of 9 full runs sat idle for two minutes).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-llm-ab-findings-test-"));

const http = require("node:http");
const {
  mergeTranslations,
  repairSentenceModeBoundaries,
  validateCorrectionHint,
  correctTranscriptSegments,
  createLlmStallLimit,
  fetchJsonWithTimeout
} = require("../server.js");

const LLM_CONFIG = { provider: "openai", apiKey: "test-key", model: "test-model" };
const fixedChat = (payload) => async () => JSON.stringify(payload);
const cue = (index, text, extra = {}) => ({
  start: `00:00:${String(index * 2).padStart(2, "0")},000`,
  end: `00:00:${String(index * 2 + 1).padStart(2, "0")},900`,
  sourceText: text,
  ...extra
});

// ---------------------------------------------------------------------------
// 1. Translation keeps the model's rendering of legal terms
// ---------------------------------------------------------------------------

test("translation: a correctly rendered term is not followed by an appended glossary word", () => {
  const batch = [
    { id: 1, sourceText: "控訴審で新たな資料を示せます。" },
    { id: 2, sourceText: "担当の代理人が控訴審に出るのは。" },
    { id: 3, sourceText: "自白の録音には雑音があり..." }
  ];
  const merged = mergeTranslations(batch, [
    { id: 1, translatedText: "二审时可以提交新材料。" },
    { id: 2, translatedText: "代理人要出席二审，" },
    { id: 3, translatedText: "供词录音里也有杂音……" }
  ], "zh-CN");
  assert.deepEqual(merged.map((segment) => segment.translatedText), [
    "二审时可以提交新材料。",
    "代理人要出席二审，",
    "供词录音里也有杂音……"
  ]);
});

// ---------------------------------------------------------------------------
// 2. Sentence-boundary repair
// ---------------------------------------------------------------------------

// A sample cues 51-53: an engine cut inside どころ|か and まで|以上.
const SAMPLE_CUES = [
  cue(0, "わずか2分ほどの観測区間ならば台を動かす必要もないどころ"),
  cue(1, "か夜空の観察を余計に妨げるだけと考えて照明を消した"),
  cue(2, "まで以上、ほかに反論は?")
];

test("boundary repair: kanji/width echo drift keeps the op and the ORIGINAL text", async () => {
  // Verbatim gemini-3-flash parts: 区間->区间, 反論->反论, ? kept / ？ variants.
  const repaired = await repairSentenceModeBoundaries(SAMPLE_CUES, LLM_CONFIG, "ab-echo-drift", {
    requestChat: fixedChat({
      ops: [{
        range: [0, 2],
        parts: [
          "わずか2分ほどの観測区间ならば台を動かす必要もないどころか",
          "夜空の観察を余計に妨げるだけと考えて照明を消したまで",
          "以上、ほかに反论は？"
        ]
      }]
    })
  });
  assert.deepEqual(repaired.map((segment) => segment.sourceText), [
    "わずか2分ほどの観測区間ならば台を動かす必要もないどころか",
    "夜空の観察を余計に妨げるだけと考えて照明を消したまで",
    "以上、ほかに反論は?"
  ]);
  assert.equal(repaired[0].start, SAMPLE_CUES[0].start);
  assert.equal(repaired.at(-1).end, SAMPLE_CUES[2].end);
});

test("boundary repair: a genuinely rewritten echo is still rejected", async () => {
  const rewrites = [
    // Inserted characters (length changes).
    ["わずか2分ほどの観測区間ならば、台を動かす必要もないどころか", "夜空の観察を余計に妨げるだけと考えて照明を消したまで", "以上、ほかに反論は?"],
    // Same length, kana rewritten.
    ["わずか2分ほどの観測区間ならば台を動かす必要もないところか", "夜空の観察を余計に妨げるだけと考えて照明を消したまで", "以上、ほかに反論は?"]
  ];
  for (const parts of rewrites) {
    const repaired = await repairSentenceModeBoundaries(SAMPLE_CUES, LLM_CONFIG, "ab-rewrite", {
      requestChat: fixedChat({ ops: [{ range: [0, 2], parts }] })
    });
    assert.deepEqual(repaired.map((segment) => segment.sourceText), SAMPLE_CUES.map((segment) => segment.sourceText));
  }
  // Same length but most kanji replaced: beyond the drift budget.
  const kanjiCues = [cue(0, "東京都特許許可局長"), cue(1, "今日急遽休暇許可拒否")];
  const swapped = await repairSentenceModeBoundaries(kanjiCues, LLM_CONFIG, "ab-drift-budget", {
    requestChat: fixedChat({ ops: [{ range: [0, 1], parts: ["西京府专利许可局长今日急遽休假许可拒绝"] }] })
  });
  assert.deepEqual(swapped.map((segment) => segment.sourceText), kanjiCues.map((segment) => segment.sourceText));
});

test("boundary repair: one invalid op no longer discards the chunk's valid ops", async () => {
  const cues = [
    cue(0, "暗い場所では隣の人に明かりを向けないのが基本のルールでありマ"),
    cue(1, "ナーだと考えませんか?"),
    cue(2, "え、あの、この席では遠いですが、"),
    cue(3, "あなたは?")
  ];
  const repaired = await repairSentenceModeBoundaries(cues, LLM_CONFIG, "ab-per-op", {
    requestChat: fixedChat({
      ops: [
        { range: [0, 1], parts: ["暗い場所では隣の人に明かりを向けないのが基本のルールでありマナーだと考えませんか？"] },
        // Invalid: rewrites the text.
        { range: [2, 3], parts: ["ええ、あの、この席は遠いですが、あなたは？"] }
      ]
    })
  });
  assert.deepEqual(repaired.map((segment) => segment.sourceText), [
    "暗い場所では隣の人に明かりを向けないのが基本のルールでありマナーだと考えませんか?",
    "え、あの、この席では遠いですが、",
    "あなたは?"
  ]);
});

test("boundary repair: overlapping ops are all dropped, unrelated ops still apply", async () => {
  const cues = [cue(0, "ルールでありマ"), cue(1, "ナーだと"), cue(2, "考えませんか?"), cue(3, "どころ"), cue(4, "か立ち座り")];
  const repaired = await repairSentenceModeBoundaries(cues, LLM_CONFIG, "ab-overlap", {
    requestChat: fixedChat({
      ops: [
        { range: [3, 4], parts: ["どころか", "立ち座り"] },
        { range: [0, 1], parts: ["ルールでありマナーだと"] },
        { range: [1, 2], parts: ["ナーだと考えませんか?"] }
      ]
    })
  });
  assert.deepEqual(repaired.map((segment) => segment.sourceText), [
    "ルールでありマ", "ナーだと", "考えませんか?", "どころか", "立ち座り"
  ]);
});

test("boundary repair: a no-op echo op is ignored and does not block the seam round", async () => {
  // A sample response: chunk 1 echoed [39,39] unchanged; the actual fix
  // (もら|って) can only be proposed by the seam call across the chunk edge.
  const cues = Array.from({ length: 39 }, (_, index) => ({
    start: (index * 2).toFixed(1),
    end: (index * 2 + 1.5).toFixed(1),
    sourceText: `第${index}文です。`
  }));
  cues.push({ start: 78, end: 80, sourceText: "午後は広報企画担当、特に自然観察のスペシャリストになってもら" });
  cues.push({ start: 80, end: 83, sourceText: "って、ウイジンは大きな拍手で迎えてあげたいと考えてたんだ。" });
  cues.push({ start: 84, end: 85, sourceText: "はい。" });
  const seen = [];
  const repaired = await repairSentenceModeBoundaries(cues, LLM_CONFIG, "ab-noop", {
    requestChat: async (messages) => {
      const user = messages.find((message) => message.role === "user")?.content || "";
      const editable = [...user.matchAll(/^(\d+)\t/gm)].map((match) => Number(match[1]));
      const min = Math.min(...editable);
      seen.push(min);
      if (min === 0) {
        return JSON.stringify({ ops: [{ range: [39, 39], parts: [cues[39].sourceText] }] });
      }
      if (min === 40) {
        return JSON.stringify({ ops: [] });
      }
      return JSON.stringify({
        ops: [{
          range: [39, 40],
          parts: ["午後は广报企画担当、特に自然観察のスペシャリストになってもらって、", "ウイジンは大きな拍手で迎えてあげたいと考えてたんだ。"]
        }]
      });
    }
  });
  assert.ok(seen.some((min) => min > 0 && min < 40), `seam call missing: ${seen}`);
  assert.equal(repaired[39].sourceText, "午後は広報企画担当、特に自然観察のスペシャリストになってもらって、");
  assert.equal(repaired[40].sourceText, "ウイジンは大きな拍手で迎えてあげたいと考えてたんだ。");
  assert.equal(repaired.length, cues.length);
});

test("boundary repair: a transient transport error is retried once", async () => {
  const cues = [cue(0, "ルールでありマ"), cue(1, "ナーだと考えませんか?")];
  let calls = 0;
  const repaired = await repairSentenceModeBoundaries(cues, LLM_CONFIG, "ab-retry", {
    requestChat: async () => {
      calls += 1;
      if (calls === 1) {
        throw new Error("fetch failed");
      }
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["ルールでありマナーだと考えませんか?"] }] });
    }
  });
  assert.equal(calls, 2);
  assert.deepEqual(repaired.map((segment) => segment.sourceText), ["ルールでありマナーだと考えませんか?"]);

  // Content errors are not retried; the cues keep the engine boundaries.
  let contentCalls = 0;
  const untouched = await repairSentenceModeBoundaries(cues, LLM_CONFIG, "ab-no-retry", {
    requestChat: async () => {
      contentCalls += 1;
      throw new Error("Invalid API key provided");
    }
  });
  assert.equal(contentCalls, 1);
  assert.deepEqual(untouched.map((segment) => segment.sourceText), cues.map((segment) => segment.sourceText));
});

// ---------------------------------------------------------------------------
// 3. Correction may not introduce a foreign writing system
// ---------------------------------------------------------------------------

test("validateCorrectionHint: writing-system guard against the transcript inventory", () => {
  const japanese = new Set(["Han", "Kana"]);
  const source = "海辺の動物の研究を続けて、科学館の職員になりたい。";
  assert.equal(validateCorrectionHint(source, "海辺の動物의研究を続けて、科学館の職員になりたい。", { transcriptScripts: japanese }), source);
  // Katakana -> kanji is fine when the transcript uses kanji elsewhere.
  assert.equal(
    validateCorrectionHint("だからアキ先生が話してくれたんだよ。", "だから秋野先生が話してくれたんだよ。", { transcriptScripts: japanese }),
    "だから秋野先生が話してくれたんだよ。"
  );
  // A Chinese transcript gains no kana.
  assert.equal(validateCorrectionHint("我们去学校", "我们の去学校", { transcriptScripts: new Set(["Han"]) }), "我们去学校");
  // Without the inventory the validator behaves as before.
  assert.equal(validateCorrectionHint(source, "海辺の動物의研究を続けて、科学館の職員になりたい。"), "海辺の動物의研究を続けて、科学館の職員になりたい。");
});

test("correctTranscriptSegments: Hangul injection is rejected, real corrections still apply", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const replies = new Map([
    ["海辺の動物の研究を続けて、科学館の職員になりたい。", "海辺の動物의研究を続けて、科学館の職員になりたい。"],
    ["校長からも別の指紋を見つけたんだ!", "包丁からも別の指紋を見つけたんだ！"]
  ]);
  globalThis.fetch = async (_url, options) => {
    const body = JSON.parse(options.body);
    const user = body.messages.filter((message) => message.role === "user").map((message) => message.content).join("\n");
    const match = user.match(/<input_subtitle>(\{[\s\S]*?\})<\/input_subtitle>/);
    const input = match ? JSON.parse(match[1]) : {};
    const output = Object.fromEntries(Object.entries(input).map(([key, value]) => [key, replies.get(value) || value]));
    return new Response(JSON.stringify({
      choices: [{ index: 0, message: { role: "assistant", content: JSON.stringify(output) }, finish_reason: "stop" }]
    }), { status: 200, headers: { "Content-Type": "application/json" } });
  };
  const segments = [
    { id: 1, start: "00:00:43,380", end: "00:00:45,500", sourceText: "校長からも別の指紋を見つけたんだ!" },
    { id: 2, start: "00:05:32,940", end: "00:05:36,000", sourceText: "海辺の動物の研究を続けて、科学館の職員になりたい。" }
  ];
  const corrected = await correctTranscriptSegments(segments, { ...LLM_CONFIG, baseUrl: "http://stub.invalid/v1" }, "standard", "ab-hangul");
  assert.equal(corrected[0].sourceText, "包丁からも別の指紋を見つけたんだ！");
  assert.equal(corrected[1].sourceText, "海辺の動物の研究を続けて、科学館の職員になりたい。");
  assert.ok(!corrected.some((segment) => /\p{Script=Hangul}/u.test(`${segment.sourceText}${segment.translationSourceText || ""}${segment.correctionText || ""}`)));
});

// ---------------------------------------------------------------------------
// 4. Adaptive stall limit for correction calls
// ---------------------------------------------------------------------------

test("createLlmStallLimit: full limit until 4 answers, then 10x median clamped to [45s, base]", () => {
  const fast = createLlmStallLimit(120000);
  assert.equal(fast.limitMs(), 120000);
  [1800, 2000, 2300].forEach((ms) => fast.record(ms));
  assert.equal(fast.limitMs(), 120000, "3 samples are not enough");
  fast.record(3300);
  assert.equal(fast.limitMs(), 45000, "fast provider: floor");
  // A slow provider (local / reasoning model) keeps the full limit.
  const slow = createLlmStallLimit(120000);
  [18000, 21000, 25000, 30000].forEach((ms) => slow.record(ms));
  assert.equal(slow.limitMs(), 120000);
  // In between: 10x the median.
  const medium = createLlmStallLimit(120000);
  [6000, 7000, 8000, 9000].forEach((ms) => medium.record(ms));
  assert.equal(medium.limitMs(), 80000);
});

test("fetchJsonWithTimeout: a dynamic limit cuts a request that is already in flight", async (t) => {
  const server = http.createServer(() => {}); // never answers
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => {
    server.closeAllConnections?.();
    server.close();
  });
  let limitMs = 60000;
  setTimeout(() => {
    limitMs = 1000;
  }, 300);
  const startedAt = Date.now();
  await assert.rejects(
    () => fetchJsonWithTimeout(`http://127.0.0.1:${server.address().port}/`, { method: "POST", body: "{}" }, () => limitMs, "Stub request timed out."),
    /Stub request timed out\. \(no answer within 1s\)/
  );
  assert.ok(Date.now() - startedAt < 10000, "aborted long before the original 60s limit");
});

test("correctTranscriptSegments: a hung batch is cut at the adaptive limit, not 120s", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval", "setTimeout", "Date"] });
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const hungAt = [];
  globalThis.fetch = async (_url, options) => {
    const body = JSON.parse(options.body);
    const user = body.messages.filter((message) => message.role === "user").map((message) => message.content).join("\n");
    const input = JSON.parse(user.match(/<input_subtitle>(\{[\s\S]*?\})<\/input_subtitle>/)[1]);
    if (Object.keys(input).includes("60") && Object.keys(input).length > 5) {
      // The full last batch hangs until aborted; its halves answer.
      hungAt.push(Date.now());
      return new Promise((_resolve, reject) => {
        options.signal.addEventListener("abort", () => {
          hungAt.push(Date.now());
          reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        });
      });
    }
    return new Response(JSON.stringify({
      choices: [{ index: 0, message: { role: "assistant", content: JSON.stringify(input) }, finish_reason: "stop" }]
    }), { status: 200, headers: { "Content-Type": "application/json" } });
  };
  const segments = Array.from({ length: 60 }, (_, index) => ({
    id: index + 1,
    start: `00:00:${String(index).padStart(2, "0")},000`,
    end: `00:00:${String(index).padStart(2, "0")},800`,
    sourceText: `これは${index + 1}番目の字幕です。`
  }));
  // Gemini-sized batches: 6 x 10 cues, so 5 answers arrive before the hang.
  const run = correctTranscriptSegments(segments, { ...LLM_CONFIG, baseUrl: "http://stub.invalid/v1", correctionBatchSize: 10 }, "standard", "ab-stall");
  for (let second = 0; second < 130 && hungAt.length < 2; second += 1) {
    await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(1000);
  }
  for (let spin = 0; spin < 20; spin += 1) {
    await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(100);
  }
  const corrected = await run;
  assert.equal(hungAt.length, 2, "the hung batch was aborted");
  const waitedMs = hungAt[1] - hungAt[0];
  assert.ok(waitedMs >= 45000 && waitedMs <= 47000, `aborted after ${waitedMs}ms`);
  assert.equal(corrected.length, 60);
});
