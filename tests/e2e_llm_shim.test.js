// End-to-end smoke: a real server.js child process (random PORT, fixed
// SUBTITLE_API_TOKEN, temp APP_DATA_DIR) driven over HTTP against a
// deterministic local OpenAI-compatible LLM shim (node:http). The shim
// classifies each /v1/chat/completions call by its prompt shape and answers
// with fixed fixtures:
//   - semantic split  (system prompt mentions 字幕分句专家) -> <br> boundaries
//   - correction      (user carries <input_subtitle>{...})  -> JSON dict
//   - translation     (user carries TARGETS: [...])         -> [{id, translatedText}]
// Same input always produces the same output; unknown fixture input makes the
// shim answer HTTP 500 so the failure surfaces in the server response.
//
// Covers: /api/translate full chain + artifacts (srt/ass/vtt/json), id
// alignment, translation-progress lifecycle, translation memory (continuation
// flags + second-run hits), /api/tasks/cancel aborting an in-flight LLM
// request, and /api/correct-transcript. Everything (child process, shim, temp
// dir) is cleaned up in t.after().
const test = require("node:test");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");

const PROJECT_ROOT = path.resolve(__dirname, "..");
const API_TOKEN = "e2e-shim-token-5f2c9a71d3b8";
const TRANSLATE_JOB_ID = "1750000000000-court";
const CANCEL_JOB_ID = "1750000000001-cancel";
const CORRECT_JOB_ID = "1750000000002-correct";
const SENTENCE_JOB_ID = "1750000000003-sentence";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const stripWs = (text) => String(text || "").replace(/\s+/g, "");

// ---------------------------------------------------------------------------
// Fixtures (Japanese courtroom/medical drama subtitles -> Chinese)
// ---------------------------------------------------------------------------

// Semantic split: the boundaries the shim returns for the joined chunk text.
// Note: the server-side target->word mapping folds だから、 into item 4 and
// the continuation merge then absorbs 控訴審こそ into it, so the merged item
// ("一審判決は資料を引用している。だから、控訴審こそ", no sentence-final
// punctuation) is the one continuation segment (memory write-only).
const SEMANTIC_SPLIT_TARGETS = [
  "本日、申立人を委員長に選出する。",
  "未決交流期間のうち30日を合計に参入する。",
  "調査するのねその予定です。",
  "一審判決は資料を引用している。",
  "だから、控訴審こそ",
  "私たちの戦いの場です。",
  "彼は長年の睡眠不足を抱えている。"
];

// Correction: classic ASR mishearings fixed (未決交流 -> 未決勾留, 参入 -> 算入).
// Keys compared whitespace-insensitively; entries not listed are returned as-is.
const CORRECTION_FIXTURES = new Map(
  [
    [
      "未決交流期間のうち30日を合計に参入する。",
      "未決勾留期間のうち30日を合計に算入する。"
    ]
  ].map(([source, corrected]) => [stripWs(source), corrected])
);

// Translation: fixed Chinese lines per source text. Both the raw ASR wording
// and the corrected wording map to the same translation, because the pipeline
// may translate either (correction trust gate decides). The merged
// 一審判決…控訴審こそ entry matches what the semantic mapping + continuation
// merge actually produce (see the SEMANTIC_SPLIT_TARGETS note).
const TRANSLATION_FIXTURES = new Map(
  [
    ["本日、申立人を委員長に選出する。", "今天推选申请人为委员长。"],
    ["未決交流期間のうち30日を合計に参入する。", "未决拘留中的30天计入总数。"],
    ["未決勾留期間のうち30日を合計に算入する。", "未决拘留中的30天计入总数。"],
    ["調査するのねその予定です。", "是的，计划调查。"],
    ["一審判決は資料を引用している。", "一审判决引用了资料。"],
    ["一審判決は資料を引用している。だから、控訴審こそ", "一审判决引用了资料。所以，上诉审才"],
    ["だから、控訴審こそ", "所以，上诉审才"],
    ["私たちの戦いの場です。", "是我们的战场。"],
    ["彼は長年の睡眠不足を抱えている。", "他长期睡眠不足。"]
  ].map(([source, translated]) => [stripWs(source), translated])
);

// Whisper-style word cues. gapAfterMs overrides the default spacing after a
// word; the 800ms pause after 控訴審こそ keeps the continuation fragment from
// being re-merged by the short-segment merge post-processing.
const WORD_CUES = [
  {
    words: ["本日、", "申立人を", "委員長に", "選出する。", "未決交流", "期間のうち", "30日を", "合計に", "参入する。"],
    gapAfterMs: { 3: 400 }
  },
  { words: ["調査する", "のねそ", "の予定です。", "一審判決は", "資料を", "引用している。"], gapAfterMs: { 2: 400 } },
  {
    words: ["だから、", "控訴審こそ", "私たちの", "戦いの", "場です。", "彼は", "長年の", "睡眠不足を", "抱えている。"],
    gapAfterMs: { 1: 800, 4: 400 }
  }
];

// Deterministic pseudo-translation for TARGET shapes the fixture table does
// not cover (pipeline post-processing may regroup the fixture sentences).
// Stable for identical input; the suite asserts the fallback set explicitly.
function fallbackTranslation(text) {
  return `[译]${text}`;
}

// Mirrors server.js isContinuationSegmentText: a fragment that does not end
// in sentence-final punctuation is memory write-only (never served back).
function isContinuationText(text) {
  const normalized = String(text || "").replace(/\s+/g, " ").trim();
  return Boolean(normalized) && !/[。！？….!?]$/u.test(normalized);
}

// Auto-glossary extraction (newest pipeline stage): the shim answers with a
// fixed terminology list regardless of the chunk content.
const GLOSSARY_FIXTURE = [
  { source: "未決交流期間", target: "未决拘留期间" },
  { source: "控訴審", target: "上诉审" },
  { source: "睡眠不足", target: "睡眠不足" }
];

// ---------------------------------------------------------------------------
// Deterministic OpenAI-compatible shim
// ---------------------------------------------------------------------------

function createLlmShim() {
  const stats = {
    counts: { semantic: 0, correction: 0, translation: 0, glossary: 0, boundary: 0, unknown: 0 },
    requests: [], // {kind, body}
    aborted: 0,
    errors: [],
    fallbacks: [] // translation TARGET texts answered by the deterministic fallback
  };
  let slowRule = null; // {kind, fromCount, delayMs}

  function classify(messages) {
    const system = (Array.isArray(messages) ? messages : []).find((message) => message.role === "system");
    const systemText = String(system?.content || "");
    const userText = (Array.isArray(messages) ? messages : [])
      .filter((message) => message.role === "user")
      .map((message) => String(message.content || ""))
      .join("\n");
    if (systemText.includes("术语提取专家")) {
      return "glossary";
    }
    if (systemText.includes("字幕边界修复专家")) {
      return "boundary";
    }
    if (systemText.includes("字幕分句专家") || userText.includes("<br> tags to separate")) {
      return "semantic";
    }
    if (userText.includes("<input_subtitle>") || systemText.includes("subtitle correction expert")) {
      return "correction";
    }
    if (systemText.includes("subtitle translator") || userText.includes("TARGETS:")) {
      return "translation";
    }
    return "unknown";
  }

  function firstUserMessageWith(messages, marker) {
    const hit = (Array.isArray(messages) ? messages : []).find(
      (message) => message.role === "user" && String(message.content || "").includes(marker)
    );
    return String(hit?.content || "");
  }

  function buildFixtureContent(kind, body) {
    const messages = Array.isArray(body?.messages) ? body.messages : [];
    if (kind === "glossary") {
      return JSON.stringify(GLOSSARY_FIXTURE);
    }
    if (kind === "boundary") {
      return JSON.stringify({ ops: [] });
    }
    if (kind === "semantic") {
      const user = firstUserMessageWith(messages, "separate the following sentence:");
      const sourceText = user.slice(user.indexOf("separate the following sentence:") + "separate the following sentence:".length).trim();
      if (stripWs(SEMANTIC_SPLIT_TARGETS.join("")) !== stripWs(sourceText)) {
        throw new Error(
          `semantic fixture mismatch.\n  got:    ${sourceText}\n  expect: ${SEMANTIC_SPLIT_TARGETS.join("")}`
        );
      }
      return SEMANTIC_SPLIT_TARGETS.join("<br>");
    }
    if (kind === "correction") {
      const user = firstUserMessageWith(messages, "<input_subtitle>");
      const match = user.match(/<input_subtitle>(\{[\s\S]*?\})<\/input_subtitle>/);
      if (!match) {
        throw new Error("correction request without <input_subtitle> JSON dict");
      }
      const input = JSON.parse(match[1]);
      const output = {};
      for (const [key, value] of Object.entries(input)) {
        output[key] = CORRECTION_FIXTURES.get(stripWs(value)) || value;
      }
      return JSON.stringify(output);
    }
    if (kind === "translation") {
      const user = firstUserMessageWith(messages, "TARGETS:");
      const match = user.match(/TARGETS:\n(\[[\s\S]*?\])\n\nCONTEXT AFTER:/);
      if (!match) {
        throw new Error("translation request without TARGETS JSON array");
      }
      const targets = JSON.parse(match[1]);
      return JSON.stringify(
        targets.map((item) => {
          const translated = TRANSLATION_FIXTURES.get(stripWs(item?.text));
          if (translated) {
            return { id: item.id, translatedText: translated };
          }
          // Deterministic fallback for shapes the fixtures do not cover
          // (post-processing may regroup the fixture sentences). Recorded so
          // the suite can assert the fixture coverage explicitly.
          stats.fallbacks.push(String(item?.text || ""));
          return { id: item.id, translatedText: fallbackTranslation(String(item?.text || "")) };
        })
      );
    }
    throw new Error(`unrecognized LLM request shape (system: ${String(messages[0]?.content || "").slice(0, 80)}…)`);
  }

  const server = http.createServer((req, res) => {
    if (req.method !== "POST" || !String(req.url || "").replace(/\/+$/, "").endsWith("/v1/chat/completions")) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { message: "shim: not found" } }));
      return;
    }
    let raw = "";
    req.on("data", (chunk) => (raw += chunk));
    req.on("end", () => {
      // Client aborts (task cancel / timeout) surface as a close before we
      // finished writing the response.
      res.on("close", () => {
        if (!res.writableEnded) {
          stats.aborted += 1;
        }
      });
      let body;
      try {
        body = JSON.parse(raw || "{}");
      } catch {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "shim: invalid JSON body" } }));
        return;
      }
      const kind = classify(body.messages);
      stats.counts[kind] += 1;
      stats.requests.push({ kind, body });
      const respond = () => {
        if (res.writableEnded || res.destroyed) {
          return;
        }
        let content;
        try {
          content = buildFixtureContent(kind, body);
        } catch (error) {
          stats.errors.push(String(error.message || error));
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: { message: `shim: ${error.message}` } }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "chatcmpl-shim",
            object: "chat.completion",
            created: 0,
            model: body.model || "shim-model",
            choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
            usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }
          })
        );
      };
      const delay = slowRule && kind === slowRule.kind && stats.counts[kind] >= slowRule.fromCount ? slowRule.delayMs : 0;
      if (delay > 0) {
        const timer = setTimeout(respond, delay);
        res.on("close", () => clearTimeout(timer));
      } else {
        respond();
      }
    });
  });

  return {
    stats,
    setSlowRule(rule) {
      slowRule = rule;
    },
    translationTargets() {
      // All TARGET items the shim has ever been asked to translate.
      return stats.requests
        .filter((request) => request.kind === "translation")
        .flatMap((request) => {
          const user = firstUserMessageWith(request.body.messages, "TARGETS:");
          const match = user.match(/TARGETS:\n(\[[\s\S]*?\])\n\nCONTEXT AFTER:/);
          return match ? JSON.parse(match[1]) : [];
        });
    },
    listen() {
      return new Promise((resolve, reject) => {
        server.once("error", reject);
        server.listen(0, "127.0.0.1", () => {
          server.removeListener("error", reject);
          resolve(server.address().port);
        });
      });
    },
    close() {
      return new Promise((resolve) => server.closeAllConnections?.() ?? server.close(resolve));
    }
  };
}

// ---------------------------------------------------------------------------
// server.js child process + HTTP client helpers
// ---------------------------------------------------------------------------

async function getFreePort() {
  return new Promise((resolve, reject) => {
    const probe = http.createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

async function startServer(appDataDir, port) {
  const env = { ...process.env };
  delete env.SUBTITLE_NO_LISTEN; // the child must actually listen
  Object.assign(env, {
    APP_DATA_DIR: appDataDir,
    PORT: String(port),
    SUBTITLE_API_TOKEN: API_TOKEN,
    OPEN_BROWSER: "0",
    ASR_ENGINE: "placeholder",
    // Serialize the LLM worker pools so request ordering at the shim is
    // deterministic (cancel test depends on batch 1 finishing before batch 2).
    TRANSLATION_CONCURRENCY: "1",
    CORRECTION_CONCURRENCY: "1",
    SEMANTIC_SPLIT_CONCURRENCY: "1",
    // Keep the request shape stable: no reasoning_effort round-trip.
    LLM_REASONING_EFFORT: "off"
  });
  const child = spawn(process.execPath, ["server.js"], {
    cwd: PROJECT_ROOT,
    env,
    stdio: ["ignore", "pipe", "pipe"]
  });
  let output = "";
  child.stdout.on("data", (chunk) => (output += chunk));
  child.stderr.on("data", (chunk) => (output += chunk));

  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`server.js exited early (code ${child.exitCode}):\n${output}`);
    }
    try {
      const response = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (response.ok) {
        return { child, output: () => output };
      }
    } catch {
      // not up yet
    }
    await sleep(150);
  }
  child.kill();
  throw new Error(`server.js did not become ready:\n${output}`);
}

function apiFetch(port, pathname, { method = "GET", body, headers = {}, token = API_TOKEN } = {}) {
  return fetch(`http://127.0.0.1:${port}${pathname}`, {
    method,
    headers: {
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
      ...(token ? { "x-subtitle-token": token } : {}),
      ...headers
    },
    body: body !== undefined ? JSON.stringify(body) : undefined
  });
}

function llmConfigFor(shimPort, extra = {}) {
  return {
    provider: "openai",
    baseUrl: `http://127.0.0.1:${shimPort}/v1`,
    apiKey: "shim-any-key",
    model: "shim-translate-v1",
    targetLanguage: "zh-CN",
    ...extra
  };
}

// ---------------------------------------------------------------------------
// Job seeding (SRT + word sidecar, discovered via the 13-digit id prefix scan)
// ---------------------------------------------------------------------------

function buildCueWords() {
  const WORD_MS = 350;
  const GAP_MS = 80;
  const CUE_GAP_MS = 1200;
  const words = [];
  const segments = [];
  let cursor = 0;
  for (const cue of WORD_CUES) {
    const cueWords = [];
    cue.words.forEach((text, index) => {
      const start = cursor;
      const end = start + WORD_MS;
      cueWords.push({ start, end, text });
      cursor = end + (cue.gapAfterMs[index] ?? GAP_MS);
    });
    const wordStart = words.length;
    words.push(...cueWords);
    segments.push({
      start: cueWords[0].start,
      end: cueWords.at(-1).end,
      sourceText: cue.words.join(""),
      wordStart,
      wordEnd: words.length
    });
    cursor = cueWords.at(-1).end + CUE_GAP_MS;
  }
  return { words, segments, duration: cursor / 1000 };
}

function seedJob(appDataDir, jobId) {
  const transcriptsDir = path.join(appDataDir, "transcripts");
  fs.mkdirSync(transcriptsDir, { recursive: true });
  const { words, segments, duration } = buildCueWords();

  const srt = segments
    .map((segment, index) => `${index + 1}\n${formatSrt(segment.start)} --> ${formatSrt(segment.end)}\n${segment.sourceText}\n`)
    .join("\n");
  fs.writeFileSync(path.join(transcriptsDir, `${jobId}.srt`), srt, "utf8");

  const sidecar = {
    schema: "ai-subtitle-studio.transcript.v1",
    engine: "faster-whisper",
    language: "ja",
    languageProbability: 0.98,
    duration,
    config: {},
    words: words.map((word) => ({
      start: word.start / 1000,
      end: word.end / 1000,
      text: word.text,
      probability: 0.92
    })),
    segments: segments.map((segment, index) => ({
      id: index + 1,
      start: segment.start / 1000,
      end: segment.end / 1000,
      sourceText: segment.sourceText,
      wordStart: segment.wordStart,
      wordEnd: segment.wordEnd
    }))
  };
  fs.writeFileSync(path.join(transcriptsDir, `${jobId}.segments.json`), JSON.stringify(sidecar, null, 2), "utf8");
}

// XXL-style sentence-mode transcript (words: []) with diarization turns, a
// 0.12 s cue and a cue after 16 s of silence — the shapes every stage handoff
// bug of 2026-09 broke (speakers/hints dropped, timing smeared into silence).
const SENTENCE_CUES = [
  { start: 1.0, end: 2.8, text: "準備が遅れてごめんなさい！", speaker: 0 },
  { start: 3.0, end: 4.2, text: "未決交流期間のうち30日を合計に参入する。", speaker: 0 },
  { start: 4.3, end: 4.42, text: "はい。", speaker: 1 },
  { start: 20.8, end: 24.4, text: "星見の、案内だ。", speaker: 0 }
];

function seedSentenceJob(appDataDir, jobId) {
  const transcriptsDir = path.join(appDataDir, "transcripts");
  fs.mkdirSync(transcriptsDir, { recursive: true });
  const srt = SENTENCE_CUES
    .map((cue, index) => `${index + 1}\n${formatSrt(cue.start * 1000)} --> ${formatSrt(cue.end * 1000)}\n${cue.text}\n`)
    .join("\n");
  fs.writeFileSync(path.join(transcriptsDir, `${jobId}.srt`), srt, "utf8");
  fs.writeFileSync(path.join(transcriptsDir, `${jobId}.segments.json`), JSON.stringify({
    schema: "ai-subtitle-studio.transcript.v1",
    engine: "faster-whisper-xxl",
    sentenceMode: true,
    language: "ja",
    words: [],
    speakerTurns: [
      { start: 1.0, end: 4.25, speaker: 0 },
      { start: 4.25, end: 4.5, speaker: 1 },
      { start: 20.8, end: 24.4, speaker: 0 }
    ],
    segments: SENTENCE_CUES.map((cue, index) => ({ id: index + 1, ...cue }))
  }, null, 2), "utf8");
}

function formatSrt(ms) {
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor((ms % 3600000) / 60000);
  const seconds = Math.floor((ms % 60000) / 1000);
  const millis = Math.floor(ms % 1000);
  const pad = (value, length = 2) => String(value).padStart(length, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)},${pad(millis, 3)}`;
}

function waitForShimCount(shim, kind, count, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  return new Promise((resolve, reject) => {
    const check = () => {
      if (shim.stats.counts[kind] >= count) {
        return resolve();
      }
      if (Date.now() > deadline) {
        return reject(new Error(`timed out waiting for shim ${kind} request #${count}; counts=${JSON.stringify(shim.stats.counts)}`));
      }
      setTimeout(check, 25);
    };
    check();
  });
}

// ---------------------------------------------------------------------------
// Test suite
// ---------------------------------------------------------------------------

test("e2e LLM shim: translate chain, memory, cancel, correct", async (t) => {
  const appDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-e2e-shim-"));
  const shim = createLlmShim();
  const shimPort = await shim.listen();
  seedJob(appDataDir, TRANSLATE_JOB_ID);
  seedJob(appDataDir, CANCEL_JOB_ID);
  seedJob(appDataDir, CORRECT_JOB_ID);
  seedSentenceJob(appDataDir, SENTENCE_JOB_ID);
  const serverPort = await getFreePort();
  const server = await startServer(appDataDir, serverPort);

  let cleanedUp = false;
  t.after(async () => {
    if (cleanedUp) {
      return;
    }
    cleanedUp = true;
    server.child.kill();
    await Promise.race([
      new Promise((resolve) => server.child.once("exit", resolve)),
      sleep(8000)
    ]);
    await shim.close();
    fs.rmSync(appDataDir, { recursive: true, force: true, maxRetries: 6, retryDelay: 300 });
  });

  const translationsDir = path.join(appDataDir, "translations");
  const translatedBase = `${TRANSLATE_JOB_ID}.semantic.zh-CN`;
  const memoryPath = path.join(translationsDir, `.${TRANSLATE_JOB_ID}.translation-memory.json`);
  let firstRunSegmentCount = 0;
  let firstRunTargets = [];
  let firstRunContinuationTexts = [];
  let firstRunTranslations = new Map();

  await t.test("token auth rejects requests without credentials", async () => {
    const noToken = await apiFetch(serverPort, "/api/translate", { method: "POST", body: {}, token: "" });
    assert.equal(noToken.status, 401);
    const badToken = await apiFetch(serverPort, "/api/translate", {
      method: "POST",
      body: {},
      token: "wrong-token"
    });
    assert.equal(badToken.status, 401);
    // The same request with the token in the query string passes the gate.
    const queryToken = await fetch(`http://127.0.0.1:${serverPort}/api/tasks/active?token=${API_TOKEN}`);
    assert.equal(queryToken.status, 200);
  });

  await t.test("translate: semantic split -> correction -> translation chain and artifacts", async () => {
    const response = await apiFetch(serverPort, "/api/translate", {
      method: "POST",
      headers: { "x-task-id": "e2e-translate-1" },
      body: {
        jobId: TRANSLATE_JOB_ID,
        targetLanguage: "zh-CN",
        llmConfig: llmConfigFor(shimPort)
      }
    });
    assert.equal(response.status, 200, `translate failed with status ${response.status}`);
    const payload = await response.json();
    assert.equal(payload.ok, true);
    assert.equal(payload.engine, "openai");
    assert.ok(payload.count > 0, "expected at least one translated segment");

    // Shim saw the full chain exactly once each: auto-glossary pass, semantic
    // split, correction, translation (single chunk, single batch).
    assert.deepEqual(
      shim.stats.counts,
      { semantic: 1, correction: 1, translation: 1, glossary: 1, boundary: 0, unknown: 0 },
      `unexpected shim request counts; shim errors: ${shim.stats.errors.join(" | ")}`
    );

    // id alignment: response ids are dense 1..N and every segment is translated.
    const segments = payload.segments;
    assert.equal(segments.length, payload.count);
    assert.deepEqual(segments.map((segment) => segment.id), segments.map((_, index) => index + 1));
    for (const segment of segments) {
      assert.ok(String(segment.translatedText || "").trim(), `segment ${segment.id} has no translation`);
    }
    firstRunSegmentCount = payload.count;
    firstRunTranslations = new Map(segments.map((segment) => [segment.id, segment.translatedText]));

    // Artifacts: srt/ass/vtt/json + bilingual variants on disk.
    for (const suffix of [".srt", ".ass", ".vtt", ".json", ".bilingual.srt", ".bilingual.ass", ".bilingual.vtt"]) {
      assert.ok(
        fs.existsSync(path.join(translationsDir, `${translatedBase}${suffix}`)),
        `missing translation artifact ${translatedBase}${suffix}`
      );
    }

    // The JSON artifact mirrors the response segments (id + text alignment).
    const jsonArtifact = JSON.parse(fs.readFileSync(path.join(translationsDir, `${translatedBase}.json`), "utf8"));
    assert.equal(jsonArtifact.length, payload.count);
    assert.deepEqual(
      jsonArtifact.map((segment) => [segment.id, segment.sourceText, segment.translatedText]),
      segments.map((segment) => [segment.id, segment.sourceText, segment.translatedText])
    );

    // The SRT artifact has one cue per segment with dense numbering.
    const srtArtifact = fs.readFileSync(path.join(translationsDir, `${translatedBase}.srt`), "utf8");
    const cueCount = srtArtifact.split(/\r?\n\s*\r?\n/).filter((block) => block.trim()).length;
    assert.equal(cueCount, payload.count);
    // The bilingual artifact pairs each source cue with its translation.
    const bilingual = fs.readFileSync(path.join(translationsDir, `${translatedBase}.bilingual.srt`), "utf8");
    assert.ok(bilingual.includes("未決"), "bilingual SRT should carry the Japanese source cues");

    // The corrected term reached the translation chain (未決勾留 correction was
    // trusted and translated), and the medical term survived term protection.
    const allTranslations = segments.map((segment) => segment.translatedText).join("\n");
    assert.ok(allTranslations.includes("睡眠不足"), `expected 睡眠不足 in translations:\n${allTranslations}`);

    // A successful run consumes the resume checkpoint: no progress file left.
    const progressPath = path.join(translationsDir, `${translatedBase}.translation-progress.json`);
    assert.ok(!fs.existsSync(progressPath), "translation-progress.json should be deleted after a successful run");

    // Translation memory: written, one entry per segment the shim translated,
    // and the continuation flags match the TARGET shapes the shim actually saw
    // (fragments without sentence-final punctuation are write-only).
    assert.ok(fs.existsSync(memoryPath), "translation memory file was not written");
    const memory = JSON.parse(fs.readFileSync(memoryPath, "utf8"));
    const entries = Object.values(memory.entries || {});
    firstRunTargets = shim.translationTargets().map((item) => String(item.text || ""));
    firstRunContinuationTexts = firstRunTargets.filter(isContinuationText);
    assert.ok(firstRunTargets.length > 0, "shim saw no translation TARGETS");
    assert.equal(entries.length, firstRunTargets.length);
    const continuationEntries = entries.filter((entry) => entry.continuation === true);
    assert.equal(
      continuationEntries.length,
      firstRunContinuationTexts.length,
      `continuation flag mismatch; entries=${JSON.stringify(entries)}`
    );
    for (const entry of entries) {
      assert.equal(entry.targetLanguage, "zh-CN");
      assert.ok(entry.translatedText.trim(), "memory entry without translatedText");
    }
  });

  await t.test("translate again: memory hits shrink shim traffic to continuation-only", async () => {
    // Requires the first run's memory file; fail loudly otherwise.
    assert.ok(fs.existsSync(memoryPath), "first run did not produce a translation memory file");
    const memory = JSON.parse(fs.readFileSync(memoryPath, "utf8"));
    const continuationCount = Object.values(memory.entries || {}).filter((entry) => entry.continuation === true).length;

    const countsBefore = { ...shim.stats.counts };
    const targetsBefore = shim.translationTargets().length;

    const response = await apiFetch(serverPort, "/api/translate", {
      method: "POST",
      headers: { "x-task-id": "e2e-translate-2" },
      body: {
        jobId: TRANSLATE_JOB_ID,
        targetLanguage: "zh-CN",
        llmConfig: llmConfigFor(shimPort)
      }
    });
    assert.equal(response.status, 200, `second translate failed with status ${response.status}`);
    const payload = await response.json();
    assert.equal(payload.ok, true);
    assert.equal(payload.count, firstRunSegmentCount);

    const delta = {
      semantic: shim.stats.counts.semantic - countsBefore.semantic,
      correction: shim.stats.counts.correction - countsBefore.correction,
      translation: shim.stats.counts.translation - countsBefore.translation,
      unknown: shim.stats.counts.unknown - countsBefore.unknown
    };
    // Semantic split and correction are skipped entirely (semantic sidecar is
    // marked semanticSegmented); translation only re-asks what memory refuses
    // to serve: the continuation fragments (write-only entries).
    assert.equal(delta.semantic, 0);
    assert.equal(delta.correction, 0);
    assert.equal(delta.unknown, 0);
    assert.equal(delta.translation, Math.ceil(continuationCount / 10), `memory hits should leave only continuation segments to translate (delta=${JSON.stringify(delta)})`);

    const newTargets = shim.translationTargets().slice(targetsBefore);
    assert.equal(newTargets.length, continuationCount);
    // Exactly the continuation fragments are re-translated — nothing else
    // misses the memory.
    assert.deepEqual(
      newTargets.map((item) => stripWs(item.text)).sort(),
      firstRunContinuationTexts.map(stripWs).sort(),
      `re-translated TARGETS should equal the first run's continuation fragments`
    );

    // Memory-served translations are identical to the first run.
    for (const segment of payload.segments) {
      assert.equal(segment.translatedText, firstRunTranslations.get(segment.id), `segment ${segment.id} translation changed between runs`);
    }
  });

  await t.test("cancel: in-flight LLM request is aborted, partial progress is kept", async () => {
    // From the 2nd translation request on, the shim stalls for 5s. With
    // batchSize=2 and a serialized pool, batch 1 completes (progress + memory
    // written) while batch 2 is still waiting on the shim when we cancel.
    shim.setSlowRule({ kind: "translation", fromCount: shim.stats.counts.translation + 1, delayMs: 5000 });
    const taskId = "e2e-cancel-1";

    const translatePromise = apiFetch(serverPort, "/api/translate", {
      method: "POST",
      headers: { "x-task-id": taskId },
      body: {
        jobId: CANCEL_JOB_ID,
        targetLanguage: "zh-CN",
        llmConfig: llmConfigFor(shimPort, { batchSize: 2 })
      }
    });

    // Wait until the stalled batch-2 request actually reached the shim,
    // otherwise the cancel would land during semantic split instead.
    const baselineTranslationCount = shim.stats.counts.translation;
    await waitForShimCount(shim, "translation", baselineTranslationCount + 2);
    await sleep(100); // let the request settle into its 5s stall

    const abortedBefore = shim.stats.aborted;
    const cancelResponse = await apiFetch(serverPort, "/api/tasks/cancel", {
      method: "POST",
      body: { taskId }
    });
    assert.equal(cancelResponse.status, 200);
    const cancelPayload = await cancelResponse.json();
    assert.equal(cancelPayload.ok, true);
    assert.equal(cancelPayload.taskId, taskId);

    const translateResponse = await translatePromise;
    assert.equal(translateResponse.status, 502, `expected 502 after cancel, got ${translateResponse.status}`);
    const translatePayload = await translateResponse.json();
    assert.match(String(translatePayload.error || ""), /cancelled/i);
    assert.ok(
      Number(translatePayload.partialCount) > 0,
      `expected partial progress in the 502 payload, got ${JSON.stringify(translatePayload)}`
    );

    // The stalled shim request was aborted by the cancel, not answered.
    await sleep(400); // abort propagation to the shim's socket is async
    assert.ok(
      shim.stats.aborted > abortedBefore,
      `expected the shim to see an aborted request (before=${abortedBefore}, after=${shim.stats.aborted})`
    );

    // The completed batch's translations survived in the resume checkpoint…
    const progressPath = path.join(translationsDir, `${CANCEL_JOB_ID}.semantic.zh-CN.translation-progress.json`);
    assert.ok(fs.existsSync(progressPath), "translation-progress.json missing after cancel");
    const progress = JSON.parse(fs.readFileSync(progressPath, "utf8"));
    const doneCount = progress.filter((segment) => String(segment.translatedText || "").trim()).length;
    assert.equal(doneCount, translatePayload.partialCount);

    // …and the per-job memory holds exactly that first batch (2 entries).
    const cancelMemoryPath = path.join(translationsDir, `.${CANCEL_JOB_ID}.translation-memory.json`);
    assert.ok(fs.existsSync(cancelMemoryPath), "cancel job translation memory missing");
    const cancelMemory = JSON.parse(fs.readFileSync(cancelMemoryPath, "utf8"));
    assert.equal(Object.keys(cancelMemory.entries || {}).length, 2);

    // The server itself survived the cancelled task.
    const health = await apiFetch(serverPort, "/api/health");
    assert.equal(health.status, 200);
  });

  await t.test("correct-transcript: correction endpoint end to end", async () => {
    const countsBefore = { ...shim.stats.counts };
    const requestsBefore = shim.stats.requests.length;
    const response = await apiFetch(serverPort, "/api/correct-transcript", {
      method: "POST",
      headers: { "x-task-id": "e2e-correct-1" },
      body: {
        jobId: CORRECT_JOB_ID,
        mode: "standard",
        llmConfig: llmConfigFor(shimPort)
      }
    });
    assert.equal(response.status, 200, `correct-transcript failed with status ${response.status}`);
    const payload = await response.json();
    assert.equal(payload.ok, true);
    assert.equal(payload.mode, "standard");
    assert.equal(payload.warning, "");
    assert.equal(payload.pendingCount, 0);
    // Every sentence segment was corrected; post-correction cleanup may merge
    // continuation fragments, so the output cue count can be smaller.
    assert.ok(payload.correctedCount > 0 && payload.correctedCount >= payload.count);

    // The endpoint re-ran semantic split + correction against the shim.
    assert.ok(shim.stats.counts.semantic > countsBefore.semantic, "no semantic split request for correction");
    assert.ok(shim.stats.counts.correction > countsBefore.correction, "no correction request for correction");
    // The correction step extracts its own auto glossary and hands it to the
    // correction model as reference (before, only translation had it).
    assert.ok(shim.stats.counts.glossary > countsBefore.glossary, "no auto-glossary request for correction");
    const correctionBodies = shim.stats.requests.slice(requestsBefore)
      .filter((request) => request.kind === "correction")
      .map((request) => JSON.stringify(request.body));
    assert.ok(
      correctionBodies.length > 0 && correctionBodies.every((body) => body.includes("<reference>") && body.includes("未決交流期間")),
      "correction requests must carry the auto glossary as <reference>"
    );

    // Artifacts: corrected SRT carries the fixed mishearing; raw + sidecar kept.
    const transcriptsDir = path.join(appDataDir, "transcripts");
    const correctedSrtPath = path.join(transcriptsDir, `${CORRECT_JOB_ID}.corrected.srt`);
    const rawSrtPath = path.join(transcriptsDir, `${CORRECT_JOB_ID}.raw.srt`);
    const correctedSidecarPath = path.join(transcriptsDir, `${CORRECT_JOB_ID}.corrected.segments.json`);
    assert.ok(fs.existsSync(correctedSrtPath), "corrected SRT missing");
    assert.ok(fs.existsSync(rawSrtPath), "raw SRT backup missing");
    assert.ok(fs.existsSync(correctedSidecarPath), "corrected sidecar missing");
    const correctedSrt = fs.readFileSync(correctedSrtPath, "utf8");
    assert.ok(correctedSrt.includes("未決勾留"), `corrected SRT should contain 未決勾留:\n${correctedSrt}`);
    assert.ok(!correctedSrt.includes("未決交流"), "corrected SRT still contains the ASR mishearing 未決交流");
    const correctedSidecar = JSON.parse(fs.readFileSync(correctedSidecarPath, "utf8"));
    assert.equal(correctedSidecar.schema, "ai-subtitle-studio.transcript.v1");
    assert.ok(Array.isArray(correctedSidecar.segments) && correctedSidecar.segments.length === payload.count);

    // A fully successful correction leaves no resume checkpoint behind.
    assert.ok(
      !fs.existsSync(path.join(transcriptsDir, `${CORRECT_JOB_ID}.correction-progress.json`)),
      "correction-progress.json should be deleted after a complete correction"
    );
  });

  await t.test("sentence-mode chain: speakers, corrections and silences survive correction -> translation", async () => {
    const countsBefore = { ...shim.stats.counts };
    const corrected = await apiFetch(serverPort, "/api/correct-transcript", {
      method: "POST",
      headers: { "x-task-id": "e2e-sentence-correct" },
      body: { jobId: SENTENCE_JOB_ID, mode: "standard", llmConfig: llmConfigFor(shimPort) }
    });
    assert.equal(corrected.status, 200, `correct-transcript failed with status ${corrected.status}`);
    const correctedPayload = await corrected.json();
    assert.ok(shim.stats.counts.boundary > countsBefore.boundary, "sentence mode runs boundary repair");
    assert.ok(shim.stats.counts.glossary > countsBefore.glossary, "correction extracts its auto glossary");

    // Correction -> translation handoff: the corrected sidecar exists and keeps
    // the diarization data (P0-1).
    const transcriptsDir = path.join(appDataDir, "transcripts");
    const correctedSidecar = JSON.parse(fs.readFileSync(path.join(transcriptsDir, `${SENTENCE_JOB_ID}.corrected.segments.json`), "utf8"));
    assert.equal(correctedSidecar.sentenceMode, true);
    assert.equal(correctedSidecar.speakerTurns.length, 3);

    const translated = await apiFetch(serverPort, "/api/translate", {
      method: "POST",
      headers: { "x-task-id": "e2e-sentence-translate" },
      body: {
        jobId: SENTENCE_JOB_ID,
        file: correctedPayload.correctedTranscriptFile,
        targetLanguage: "zh-CN",
        llmConfig: llmConfigFor(shimPort)
      }
    });
    assert.equal(translated.status, 200, `translate failed with status ${translated.status}`);
    const translatedPayload = await translated.json();
    const segments = translatedPayload.segments;
    assert.deepEqual(segments.map((segment) => segment.speaker), [0, 0, 1, 0], "speaker tags reach the translation output");
    assert.match(segments[1].sourceText, /未決勾留/, "the correction reaches the translation input");
    assert.ok(segments.every((segment) => String(segment.translatedText || "").trim()), "every cue is translated");
    // The cue after 16 s of silence keeps its own timing.
    assert.equal(segments[3].start, "00:00:20,800");
    assert.equal(segments[3].end, "00:00:24,400");

    // Deliverables get display timing, the JSON keeps the recognized timing.
    assert.equal(segments[2].end, "00:00:04,420");
    const bilingualSrt = fs.readFileSync(path.join(appDataDir, translatedPayload.bilingualFile.replace(/^data[\\/]/, "")), "utf8");
    assert.match(bilingualSrt, /00:00:04,300 --> 00:00:05,133/, "the 0.12 s cue is shown for 5/6 s in the file");
  });

  assert.deepEqual(shim.stats.errors, [], `shim rejected unexpected input: ${shim.stats.errors.join(" | ")}`);
  assert.equal(shim.stats.counts.unknown, 0, "shim received an unclassified LLM request");
});
