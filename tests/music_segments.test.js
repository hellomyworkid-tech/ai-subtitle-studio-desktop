// Unit tests for the music-segment features:
//   - isMusicCueText / isMusicSubtitleSegment detection (♪/♫ marks, music flag)
//   - repairSentenceModeBoundaries: music entries are a hard merge boundary
//   - translateWithProvider: skipMusicTranslation keeps music cues out of the
//     LLM batches and fills translatedText with the source text
//   - toAss: music cues get {\i1} + grey {\c&H9A9A9A&} inline overrides
// The translation tests run the real batch layer against a tiny in-process
// OpenAI-compatible shim (node:http) — no network, fully deterministic.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-music-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  isMusicCueText,
  isMusicSubtitleSegment,
  getAssMusicOverrideTags,
  repairSentenceModeBoundaries,
  translateWithProvider,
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
// Detection helpers
// ---------------------------------------------------------------------------

test("isMusicCueText: ♪/♫ anywhere in the text marks the cue as music", () => {
  assert.equal(isMusicCueText("♪前奏♪"), true);
  assert.equal(isMusicCueText("歌词里带着♪符号"), true);
  assert.equal(isMusicCueText("ends with a note ♫"), true);
  assert.equal(isMusicCueText("普通对白"), false);
  assert.equal(isMusicCueText("plain dialogue"), false);
  assert.equal(isMusicCueText(""), false);
  assert.equal(isMusicCueText(null), false);
  assert.equal(isMusicCueText(undefined), false);
});

test("isMusicSubtitleSegment: music flag wins, ♪/♫ text also matches", () => {
  assert.equal(isMusicSubtitleSegment({ music: true, sourceText: "无符号文本" }), true);
  assert.equal(isMusicSubtitleSegment({ sourceText: "♪歌♪" }), true);
  assert.equal(isMusicSubtitleSegment({ text: "含♫标记" }), true);
  assert.equal(isMusicSubtitleSegment({ sourceText: "普通" }), false);
  assert.equal(isMusicSubtitleSegment({ music: false, sourceText: "普通" }), false);
});

// ---------------------------------------------------------------------------
// Boundary repair: music is a hard merge boundary
// ---------------------------------------------------------------------------

function musicRepairSegments() {
  return [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "♪夜空に輝く" },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "星を見上げて♪" },
    { start: "00:00:02,000", end: "00:00:03,000", sourceText: "普通のセリフです" }
  ];
}

test("boundary repair: ops mixing music and non-music entries are rejected, the chunk falls back", async () => {
  const segments = musicRepairSegments();
  let seenSystem = "";
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "music-mixed-reject", {
    requestChat: async (messages) => {
      seenSystem = String(messages.find((message) => message.role === "system")?.content || "");
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      // Text-conserving merge of a music cue with a plain cue: only the music
      // rule can reject this op.
      return JSON.stringify({ ops: [{ range: [1, 2], parts: ["星を見上げて♪普通のセリフです"] }] });
    }
  });
  assert.deepEqual(triples(repaired), triples(segments));
  // The LLM payload carries the music markers and the music rule.
  assert.match(seenUser, /\{"music": true\}/);
  assert.match(seenSystem, /music 为 true 的条目是音乐\/歌词/);
});

test("boundary repair: the sidecar music:true flag (no ♪ in text) is also a hard boundary", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "間奏", music: true },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "次のセリフ" }
  ];
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "music-flag-reject", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 1], parts: ["間奏次のセリフ"] }] })
  });
  assert.deepEqual(triples(repaired), triples(segments));
});

test("boundary repair: music+music merges are allowed", async () => {
  const segments = musicRepairSegments();
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "music-merge-ok", {
    requestChat: fixedMockChat({ ops: [{ range: [0, 1], parts: ["♪夜空に輝く星を見上げて♪"] }] })
  });
  assert.equal(repaired.length, 2);
  assert.equal(repaired[0].sourceText, "♪夜空に輝く星を見上げて♪");
  assert.equal(repaired[0].start, "00:00:00,000");
  assert.equal(repaired[0].end, "00:00:02,000");
  assert.equal(repaired[1].sourceText, "普通のセリフです");
});

test("boundary repair: entries without music markers behave as before", async () => {
  const segments = [
    { start: "00:00:00,000", end: "00:00:01,000", sourceText: "先に着いた人が後から来た人に" },
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "席を譲るのが当然だ" }
  ];
  let seenUser = "";
  const repaired = await repairSentenceModeBoundaries(segments, LLM_CONFIG, "no-music-merge", {
    requestChat: async (messages) => {
      seenUser = String(messages.find((message) => message.role === "user")?.content || "");
      return JSON.stringify({ ops: [{ range: [0, 1], parts: ["先に着いた人が後から来た人に席を譲るのが当然だ"] }] });
    }
  });
  assert.equal(repaired.length, 1);
  assert.equal(repaired[0].sourceText, "先に着いた人が後から来た人に席を譲るのが当然だ");
  assert.doesNotMatch(seenUser, /music/);
});

// ---------------------------------------------------------------------------
// skipMusicTranslation in the translation batch layer
// ---------------------------------------------------------------------------

function createTranslationShim() {
  const targets = [];
  const server = http.createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk) => (raw += chunk));
    req.on("end", () => {
      let items = [];
      try {
        const body = JSON.parse(raw || "{}");
        const user = (body.messages || []).find((message) => message.role === "user")?.content || "";
        const match = user.match(/TARGETS:\n(\[[\s\S]*?\])\n\nCONTEXT AFTER:/);
        items = match ? JSON.parse(match[1]) : [];
      } catch {
        items = [];
      }
      targets.push(...items.map((item) => String(item.text || "")));
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          id: "chatcmpl-music-shim",
          object: "chat.completion",
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: JSON.stringify(items.map((item) => ({ id: item.id, translatedText: `译:${item.text}` })))
              },
              finish_reason: "stop"
            }
          ]
        })
      );
    });
  });
  return {
    targets,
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

function shimLlmConfig(port, extra = {}) {
  return {
    provider: "openai",
    baseUrl: `http://127.0.0.1:${port}/v1`,
    apiKey: "test-key",
    model: "test-model",
    batchSize: 10,
    ...extra
  };
}

test("skipMusicTranslation: music cues skip the LLM and keep the source text", async (t) => {
  const shim = createTranslationShim();
  const port = await shim.listen();
  t.after(() => shim.close());

  const segments = [
    { id: 1, start: "00:00:00,000", end: "00:00:01,000", sourceText: "♪夜空に輝く星♪" },
    { id: 2, start: "00:00:01,000", end: "00:00:02,000", sourceText: "普通のセリフ" },
    { id: 3, start: "00:00:02,000", end: "00:00:03,000", sourceText: "instrumental break", music: true },
    { id: 4, start: "00:00:03,000", end: "00:00:04,000", sourceText: "もう一つのセリフ" }
  ];
  const taskId = "music-skip-translate";
  const translated = await translateWithProvider(
    segments,
    "zh-CN",
    shimLlmConfig(port, { skipMusicTranslation: true }),
    taskId,
    {}
  );

  // Music cues keep the source text; plain cues go through the LLM.
  assert.equal(translated[0].translatedText, "♪夜空に輝く星♪");
  assert.equal(translated[2].translatedText, "instrumental break");
  assert.equal(translated[1].translatedText, "译:普通のセリフ");
  assert.equal(translated[3].translatedText, "译:もう一つのセリフ");

  // The LLM only ever saw the two non-music cues.
  assert.deepEqual([...shim.targets].sort(), ["もう一つのセリフ", "普通のセリフ"].sort());

  // The skip is logged with its count.
  const logPath = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  assert.ok(fs.existsSync(logPath), "task log file missing");
  assert.match(fs.readFileSync(logPath, "utf8"), /音乐段跳过翻译：2 条/);
});

test("skipMusicTranslation defaults off: music cues are translated like any other", async (t) => {
  const shim = createTranslationShim();
  const port = await shim.listen();
  t.after(() => shim.close());

  const segments = [
    { id: 1, start: "00:00:00,000", end: "00:00:01,000", sourceText: "♪夜空に輝く星♪" },
    { id: 2, start: "00:00:01,000", end: "00:00:02,000", sourceText: "普通のセリフ" }
  ];
  const translated = await translateWithProvider(segments, "zh-CN", shimLlmConfig(port), "music-no-skip", {});

  assert.equal(translated[0].translatedText, "译:♪夜空に輝く星♪");
  assert.equal(translated[1].translatedText, "译:普通のセリフ");
  assert.equal(shim.targets.length, 2);
});

// ---------------------------------------------------------------------------
// ASS music styling
// ---------------------------------------------------------------------------

test("getAssMusicOverrideTags: music cues get the tags, others get an empty string", () => {
  assert.equal(getAssMusicOverrideTags({ sourceText: "♪歌♪" }), "{\\i1}{\\c&H9A9A9A&}");
  assert.equal(getAssMusicOverrideTags({ music: true, sourceText: "plain" }), "{\\i1}{\\c&H9A9A9A&}");
  assert.equal(getAssMusicOverrideTags({ sourceText: "plain" }), "");
});

function assTestSegments() {
  return [
    { id: 1, start: "00:00:00,000", end: "00:00:02,000", sourceText: "♪夜空に輝く星♪", translatedText: "♪夜空中闪耀的星♪" },
    { id: 2, start: "00:00:02,000", end: "00:00:04,000", sourceText: "普通のセリフ", translatedText: "普通的台词" }
  ];
}

test("toAss inline mode: music dialogue lines carry {\\i1} and the grey override", () => {
  const ass = toAss(assTestSegments(), "bilingual", {});
  const musicLine = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("夜空中闪耀"));
  const plainLine = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("普通的台词"));
  assert.ok(musicLine, "music dialogue line missing");
  assert.ok(plainLine, "plain dialogue line missing");
  assert.ok(musicLine.includes("{\\i1}"), musicLine);
  assert.ok(musicLine.includes("{\\c&H9A9A9A&}"), musicLine);
  assert.ok(!plainLine.includes("{\\i1}"), plainLine);
  assert.ok(!plainLine.includes("&H9A9A9A"), plainLine);
});

test("toAss dual mode: both source and translated music lines carry the overrides", () => {
  const ass = toAss(assTestSegments(), "bilingual", { assStyleMode: "dual" });
  const lines = ass.split("\n").filter((line) => line.startsWith("Dialogue:"));
  assert.equal(lines.length, 4);
  const musicLines = lines.filter((line) => line.includes("夜空"));
  const plainLines = lines.filter((line) => line.includes("普通"));
  assert.equal(musicLines.length, 2);
  assert.equal(plainLines.length, 2);
  for (const line of musicLines) {
    assert.ok(line.includes("{\\i1}"), line);
    assert.ok(line.includes("{\\c&H9A9A9A&}"), line);
  }
  for (const line of plainLines) {
    assert.ok(!line.includes("{\\i1}"), line);
    assert.ok(!line.includes("&H9A9A9A"), line);
  }
});

test("toAss single mode: translated-only output also marks music cues", () => {
  const ass = toAss(assTestSegments(), "translated", {});
  const musicLine = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("夜空中闪耀"));
  const plainLine = ass.split("\n").find((line) => line.startsWith("Dialogue:") && line.includes("普通的台词"));
  assert.ok(musicLine.includes("{\\i1}") && musicLine.includes("{\\c&H9A9A9A&}"), musicLine);
  assert.ok(!plainLine.includes("{\\i1}") && !plainLine.includes("&H9A9A9A"), plainLine);
});
