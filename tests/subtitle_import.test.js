// Opening a subtitle file with the app (Finder "Open With", double-click,
// drag onto the exe): the file becomes a job at the proofreading step.
// Cues keep their boundaries, our own bilingual exports come back as
// source + translation, legacy encodings decode, and a same-named video next
// to the subtitle is attached for burn-in.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");

process.env.SUBTITLE_NO_LISTEN = "1";
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-import-test-"));
process.env.APP_DATA_DIR = DATA_DIR;

const {
  decodeSubtitleBuffer,
  finalizeTranslatedSubtitleSegments,
  findSiblingVideoForSubtitle,
  handleCorrectTranscript,
  handleImportSubtitle,
  importSubtitleFile,
  loadTranscriptSegments,
  parseImportedSubtitleCues,
  toAss,
  toSrt
} = require("../server.js");

const INBOX = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-import-inbox-"));

function writeInbox(name, content) {
  const filePath = path.join(INBOX, name);
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
  return filePath;
}

function dataPath(clientPath) {
  return path.join(DATA_DIR, clientPath.replace(/^data[\\/]/, ""));
}

function sourceRows(job) {
  return loadTranscriptSegments(dataPath(job.transcriptFile)).segments.map(({ start, end, sourceText }) => ({ start, end, sourceText }));
}

function translationRows(job) {
  return JSON.parse(fs.readFileSync(dataPath(job.jsonFile), "utf8")).map(({ start, end, sourceText, translatedText }) => ({ start, end, sourceText, translatedText }));
}

function mockJsonRequest(payload) {
  const req = Readable.from([Buffer.from(JSON.stringify(payload), "utf8")]);
  req.headers = { "content-type": "application/json" };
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
    },
    json() {
      return JSON.parse(this.body);
    }
  };
}

const BILINGUAL_SEGMENTS = [
  { id: 1, start: "00:00:01,000", end: "00:00:03,000", sourceText: "星見野先生はどちらに？", translatedText: "星见野律师在哪里？" },
  { id: 2, start: "00:00:03,500", end: "00:00:05,000", sourceText: "留守でございます。", translatedText: "他不在。" },
  { id: 3, start: "00:00:06,000", end: "00:00:08,000", sourceText: "お引き取りください。", translatedText: "请回吧。" },
  // Short Japanese without kana reads as the same script as the Chinese line
  // (the sample: 自分/你这家伙, 日本語？/日语？, 彼？/他？); the pair is still a pair.
  { id: 4, start: "00:00:08,500", end: "00:00:09,500", sourceText: "日本語？", translatedText: "日语？" }
];

test("a plain SRT becomes a transcribed job whose cues keep their boundaries", () => {
  const filePath = writeInbox(
    "plain.srt",
    "﻿1\r\n00:00:01.000 --> 00:00:02.500\r\n<i>今日は</i>\r\nいい天気ですね\r\n\r\n" +
      "2\r\n00:00:02,600 --> 00:00:04,000\r\n{\\an8}散歩に行こう\r\n\r\n" +
      "3\r\n00:00:05,000 --> 00:00:06,000\r\nOK, let's\r\ngo now\r\n"
  );
  const { job, cueCount, bilingual } = importSubtitleFile(filePath, { targetLanguage: "zh-CN" });
  assert.equal(cueCount, 3);
  assert.equal(bilingual, false);
  assert.equal(job.status, "transcribed");
  assert.equal(job.sourceName, "plain.srt");
  assert.equal(job.jsonFile, "");
  assert.deepEqual(sourceRows(job), [
    // Lines of one cue join (no space between CJK, a space between words);
    // markup tags are dropped.
    { start: "00:00:01,000", end: "00:00:02,500", sourceText: "今日はいい天気ですね" },
    { start: "00:00:02,600", end: "00:00:04,000", sourceText: "散歩に行こう" },
    { start: "00:00:05,000", end: "00:00:06,000", sourceText: "OK, let's go now" }
  ]);
});

test("our bilingual exports (SRT, inline ASS, dual-style ASS) come back as source + translation", () => {
  const exports = {
    "bi.srt": toSrt(BILINGUAL_SEGMENTS, "bilingual"),
    "bi-inline.ass": toAss(BILINGUAL_SEGMENTS, "bilingual", { assStyleMode: "inline" }),
    "bi-dual.ass": toAss(BILINGUAL_SEGMENTS, "bilingual", { assStyleMode: "dual" })
  };
  for (const [name, content] of Object.entries(exports)) {
    const { job, bilingual } = importSubtitleFile(writeInbox(name, content), { targetLanguage: "zh-CN" });
    assert.equal(bilingual, true, name);
    assert.equal(job.status, "translated", name);
    const rows = translationRows(job);
    assert.deepEqual(rows.map((row) => row.sourceText), BILINGUAL_SEGMENTS.map((segment) => segment.sourceText), name);
    assert.deepEqual(rows.map((row) => row.translatedText), BILINGUAL_SEGMENTS.map((segment) => segment.translatedText), name);
    assert.deepEqual(sourceRows(job).map((row) => row.sourceText), BILINGUAL_SEGMENTS.map((segment) => segment.sourceText), name);
    // ASS keeps centiseconds; the times stay within 10 ms of the original.
    rows.forEach((row, index) => assert.match(row.start, new RegExp(`^${BILINGUAL_SEGMENTS[index].start.slice(0, 10)}`), name));
    assert.ok(job.translatedFile && job.bilingualAssFile, name);
  }
});

test("the translation side is the line in the target language, wherever it sits", () => {
  // Source first, translation second (the opposite of our own order).
  const content = BILINGUAL_SEGMENTS.map((segment, index) =>
    `${index + 1}\n${segment.start} --> ${segment.end}\n${segment.sourceText}\n${segment.translatedText}\n`
  ).join("\n");
  const { job, bilingual } = importSubtitleFile(writeInbox("source-first.srt", content), { targetLanguage: "zh-CN" });
  assert.equal(bilingual, true);
  assert.deepEqual(translationRows(job).map((row) => row.translatedText), BILINGUAL_SEGMENTS.map((segment) => segment.translatedText));
  // English-Japanese pair, English target.
  const english = [
    "1\n00:00:01,000 --> 00:00:02,000\nWhere is he?\nどこにいるの？\n",
    "2\n00:00:03,000 --> 00:00:04,000\nHe is out.\n留守です。\n"
  ].join("\n");
  const pair = importSubtitleFile(writeInbox("en-ja.srt", english), { targetLanguage: "en" });
  assert.equal(pair.bilingual, true);
  assert.deepEqual(translationRows(pair.job).map((row) => [row.sourceText, row.translatedText]), [
    ["どこにいるの？", "Where is he?"],
    ["留守です。", "He is out."]
  ]);
});

test("a single-language subtitle with wrapped lines is not mistaken for bilingual", () => {
  // Japanese two-line cues; one line is kanji only (no kana), the rest mix.
  const cues = [
    ["星見野法律事務所", "お待ちしておりました"],
    ["本日はどのような", "ご用件でしょうか"],
    ["こちらへどうぞ", "先生がお待ちです"],
    ["お茶をお持ちします", "少々お待ちください"]
  ];
  const content = cues.map((lines, index) => `${index + 1}\n00:00:0${index * 2 + 1},000 --> 00:00:0${index * 2 + 2},000\n${lines.join("\n")}\n`).join("\n");
  const { job, bilingual } = importSubtitleFile(writeInbox("wrapped-ja.srt", content), { targetLanguage: "zh-CN" });
  assert.equal(bilingual, false);
  assert.deepEqual(sourceRows(job).map((row) => row.sourceText), cues.map((lines) => lines.join("")));
});

test("fansub ASS: typesetting, drawings, karaoke and comments are skipped, tags stripped", () => {
  const content = [
    "[Script Info]",
    "ScriptType: v4.00+",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\b1}本当に{\\b0}\\Nありがとう",
    "Dialogue: 1,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\b1}本当に{\\b0}\\Nありがとう",
    "Dialogue: 0,0:00:01.00,0:00:03.00,Sign,,0,0,0,,{\\pos(320,40)}第一話",
    "Dialogue: 0,0:00:02.00,0:00:03.00,Sign,,0,0,0,,{\\p1}m 0 0 l 100 0 100 100",
    "Dialogue: 0,0:00:04.00,0:00:06.00,OP,,0,0,0,,{\\k20}ra{\\k30}la",
    "Comment: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,メモ",
    "Dialogue: 0,0:00:07.00,0:00:08.50,Default,,0,0,0,,Mr.\\hSmith,\\Nyes, 100\\{%\\}",
    ""
  ].join("\r\n");
  const result = importSubtitleFile(writeInbox("fansub.ass", content), { targetLanguage: "zh-CN" });
  assert.equal(result.cueCount, 2);
  assert.equal(result.skippedCount, 3);
  assert.deepEqual(sourceRows(result.job), [
    { start: "00:00:01,000", end: "00:00:03,000", sourceText: "本当にありがとう" },
    { start: "00:00:07,000", end: "00:00:08,500", sourceText: "Mr. Smith, yes, 100{%}" }
  ]);
});

test("legacy encodings decode: GB18030, Shift_JIS, Big5, UTF-16 with BOM", () => {
  const gbk = Buffer.from("310d0a30303a30303a30312c303030202d2d3e2030303a30303a30322c3530300d0ac4e3bac3a3accac0bde7a1a30d0a0d0a320d0a30303a30303a30332c303030202d2d3e2030303a30303a30342c3030300d0abdf1ccecccecc6f8badcbac3a1a30d0a", "hex");
  const sjis = Buffer.from("310d0a30303a30303a30312c303030202d2d3e2030303a30303a30322c3530300d0a82b182f182c982bf82cd814190a28a4581420d0a0d0a320d0a30303a30303a30332c303030202d2d3e2030303a30303a30342c3030300d0a8da193fa82cd82a282a293568b4382c582b782cb81420d0a", "hex");
  const big5 = Buffer.from("310d0a30303a30303a30312c303030202d2d3e2030303a30303a30322c3530300d0aa741a66ea141a540acc9a1430d0a0d0a320d0a30303a30303a30332c303030202d2d3e2030303a30303a30342c3030300d0aa4b5a4d1a4d1aef0abdca66ea1430d0a", "hex");
  assert.match(decodeSubtitleBuffer(gbk).text, /你好，世界。[\s\S]*今天天气很好。/);
  assert.match(decodeSubtitleBuffer(sjis).text, /こんにちは、世界。[\s\S]*今日はいい天気ですね。/);
  assert.match(decodeSubtitleBuffer(big5).text, /你好，世界。[\s\S]*今天天氣很好。/);
  const utf16 = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from("1\n00:00:01,000 --> 00:00:02,000\n안녕하세요\n", "utf16le")]);
  assert.equal(decodeSubtitleBuffer(utf16).encoding, "utf-16le");
  assert.match(decodeSubtitleBuffer(utf16).text, /^1\n.*\n안녕하세요/);
  const { job } = importSubtitleFile(writeInbox("gbk.srt", gbk), { targetLanguage: "zh-CN" });
  assert.deepEqual(sourceRows(job).map((row) => row.sourceText), ["你好，世界。", "今天天气很好。"]);
});

test("a same-named video next to the subtitle is attached; a language tag may sit in between", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-import-video-"));
  for (const name of ["Show.E01.mkv", "Show.mkv", "Movie.mp4", "Movie.txt"]) {
    fs.writeFileSync(path.join(dir, name), "x");
  }
  assert.equal(findSiblingVideoForSubtitle(path.join(dir, "Movie.srt")), path.join(dir, "Movie.mp4"));
  assert.equal(findSiblingVideoForSubtitle(path.join(dir, "Show.E01.chs.ass")), path.join(dir, "Show.E01.mkv"));
  assert.equal(findSiblingVideoForSubtitle(path.join(dir, "Show.E01.zh-CN.srt")), path.join(dir, "Show.E01.mkv"));
  // Only language-tag shaped segments are stripped: E02 is not one.
  assert.equal(findSiblingVideoForSubtitle(path.join(dir, "Show.E02.ass")), "");

  const subtitle = path.join(dir, "Movie.srt");
  fs.writeFileSync(subtitle, "1\n00:00:01,000 --> 00:00:02,000\nHello\n");
  const { job, video } = importSubtitleFile(subtitle, { targetLanguage: "zh-CN" });
  assert.equal(video, path.join(dir, "Movie.mp4"));
  assert.equal(job.inputIsExternal, true);
  assert.ok(job.inputDisplayPath);
});

test("job ids never carry the dots that artifact indexing strips (.zh-CN, .raw)", () => {
  const { job } = importSubtitleFile(writeInbox("movie.zh-CN.raw.srt", "1\n00:00:01,000 --> 00:00:02,000\nHello\n"), {});
  assert.doesNotMatch(job.id, /\./);
  assert.equal(path.parse(dataPath(job.transcriptFile)).name, job.id);
});

test("unsupported, missing, empty and oversized files are refused", () => {
  assert.throws(() => importSubtitleFile(writeInbox("notes.txt", "hello"), {}), /\.srt|\.ass/);
  assert.throws(() => importSubtitleFile(path.join(INBOX, "missing.srt"), {}), /找不到|not found/i);
  assert.throws(() => importSubtitleFile(writeInbox("empty.srt", "\n\n"), {}), /没有可用的字幕/);
  const big = writeInbox("big.srt", Buffer.alloc(21 * 1024 * 1024, 0x41));
  assert.throws(() => importSubtitleFile(big, {}), /太大/);
});

test("POST /api/import-subtitle returns the job for the client to open", async () => {
  const filePath = writeInbox("api.srt", "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n");
  const res = mockResponse();
  await handleImportSubtitle(mockJsonRequest({ filePath, targetLanguage: "zh-CN" }), res);
  assert.equal(res.status, 200);
  const body = res.json();
  assert.equal(body.ok, true);
  assert.equal(body.job.sourceName, "api.srt");
  assert.equal(body.cueCount, 1);
  const bad = mockResponse();
  await handleImportSubtitle(mockJsonRequest({ filePath: path.join(INBOX, "nope.srt") }), bad);
  assert.equal(bad.status, 400);
});

test("parseImportedSubtitleCues keeps every cue's text blocks for the bilingual check", () => {
  const cues = parseImportedSubtitleCues(toAss(BILINGUAL_SEGMENTS, "bilingual", { assStyleMode: "dual" }), ".ass");
  assert.equal(cues.length, 4);
  assert.deepEqual(cues[0].blocks, ["星见野律师在哪里？", "星見野先生はどちらに？"]);
});

test("correction keeps an imported subtitle's cues instead of re-segmenting them", async () => {
  // Two unpunctuated cues 0.1 s apart: local sentence segmentation merges
  // such ASR fragments, but a subtitle file's cue boundaries are deliberate.
  const content = "1\n00:00:01,000 --> 00:00:02,000\n今日は\n\n2\n00:00:02,100 --> 00:00:03,500\nいい天気ですね\n";
  const { job } = importSubtitleFile(writeInbox("keep-cues.srt", content), { targetLanguage: "zh-CN" });
  const res = mockResponse();
  await handleCorrectTranscript(mockJsonRequest({ jobId: job.id, mode: "off", llmConfig: { provider: "openai", correctionMode: "off" } }), res);
  assert.equal(res.status, 200, res.body);
  const corrected = loadTranscriptSegments(dataPath(res.json().correctedTranscriptFile)).segments;
  assert.deepEqual(corrected.map((segment) => [segment.start, segment.end, segment.sourceText]), [
    ["00:00:01,000", "00:00:02,000", "今日は"],
    ["00:00:02,100", "00:00:03,500", "いい天気ですね"]
  ]);
});

test("translation keeps an imported subtitle's cues: no readability reflow into more cues", () => {
  // One human-made cue holding two sentences; the reflow after translation
  // splits such cues for ASR transcripts.
  const segments = [
    { id: 1, start: "00:00:01,000", end: "00:00:05,000", sourceText: "待ってください！どういうことですか？", translatedText: "请等一下！这是怎么回事？" }
  ];
  assert.equal(finalizeTranslatedSubtitleSegments(segments).length, 2, "ASR transcripts are still reflowed");
  const kept = finalizeTranslatedSubtitleSegments(segments, { keepCues: true });
  assert.deepEqual(kept.map((segment) => [segment.start, segment.end, segment.translatedText]), [
    ["00:00:01,000", "00:00:05,000", "请等一下！这是怎么回事？"]
  ]);
  const source = require("node:fs").readFileSync(require("node:path").join(__dirname, "..", "server.js"), "utf8");
  assert.match(source, /finalizeTranslatedSubtitleSegments\(translatedSegments, \{ keepCues: Boolean\(job\?\.importedSubtitle\) \|\| keepWordTimes \}\)/);
});

// Browser mode (npm run dev) has no local file paths: the page uploads the
// file content instead. Uploads get the same parsing, with no folder to look
// for a same-named video in.
test("POST /api/import-subtitle accepts an uploaded file's content", async () => {
  const content = BILINGUAL_SEGMENTS.map((segment, index) =>
    `${index + 1}\n${segment.start} --> ${segment.end}\n${segment.translatedText}\n${segment.sourceText}\n`
  ).join("\n");
  const res = mockResponse();
  await handleImportSubtitle(mockJsonRequest({
    fileName: "上传的字幕.srt",
    contentBase64: Buffer.from(content, "utf8").toString("base64"),
    targetLanguage: "zh-CN"
  }), res);
  assert.equal(res.status, 200, res.body);
  const body = res.json();
  assert.equal(body.job.sourceName, "上传的字幕.srt");
  assert.equal(body.cueCount, BILINGUAL_SEGMENTS.length);
  assert.equal(body.bilingual, true);
  assert.equal(body.uploaded, true);
  assert.equal(body.video, "");
  assert.deepEqual(translationRows(body.job).map((row) => row.translatedText), BILINGUAL_SEGMENTS.map((segment) => segment.translatedText));
});

test("uploads larger than the generic 2 MB JSON limit still import", async () => {
  const cues = [];
  for (let index = 0; index < 40000; index += 1) {
    const ms = index * 1000;
    const time = (value) => new Date(value).toISOString().slice(11, 23).replace(".", ",");
    cues.push(`${index + 1}\n${time(ms)} --> ${time(ms + 900)}\n台词第${index}句です\n`);
  }
  const content = Buffer.from(cues.join("\n"), "utf8");
  const contentBase64 = content.toString("base64");
  assert.ok(contentBase64.length > 2 * 1024 * 1024, "the body must exceed the generic JSON limit");
  const res = mockResponse();
  await handleImportSubtitle(mockJsonRequest({ fileName: "long.srt", contentBase64 }), res);
  assert.equal(res.status, 200, res.body.slice(0, 200));
  assert.equal(res.json().cueCount, 40000);
});

test("bad uploads are refused with a reason", async () => {
  for (const [payload, pattern] of [
    [{ fileName: "notes.txt", contentBase64: Buffer.from("hello").toString("base64") }, /\.srt|\.ass/],
    [{ fileName: "empty.srt", contentBase64: "" }, /没有可用的字幕/],
    [{ fileName: "", contentBase64: Buffer.from("1\n00:00:01,000 --> 00:00:02,000\nx\n").toString("base64") }, /\.srt|\.ass/]
  ]) {
    const res = mockResponse();
    await handleImportSubtitle(mockJsonRequest(payload), res);
    assert.equal(res.status, 400);
    assert.match(res.json().error, pattern);
  }
});

test("editing a source invalidates the published paths without touching any of the seven translations", async () => {
  const api = require("../server.js");
  const {job} = importSubtitleFile(writeInbox("preserve.srt", toSrt(BILINGUAL_SEGMENTS, "bilingual")));
  const files = ["translatedFile", "bilingualFile", "translatedAssFile", "bilingualAssFile",
    "translatedVttFile", "bilingualVttFile", "jsonFile"];
  const before = files.map(k => fs.readFileSync(dataPath(job[k])));
  const rows = sourceRows(job);
  rows[1].sourceText = "本日は不在です。";
  const res = mockResponse();
  await api.handleSaveTranscript(mockJsonRequest({jobId:job.id,file:job.transcriptFile,segments:rows}), res);
  assert.equal(res.status, 200);
  assert.equal(sourceRows(job)[1].sourceText, rows[1].sourceText);
  const persisted = JSON.parse(fs.readFileSync(path.join(DATA_DIR,"jobs.json"))).find(j => j.id === job.id);
  assert.equal(persisted.status, "transcribed");
  const current = () => api.getVisibleJobs().find(j => j.id === job.id);
  assert.deepEqual(current().pendingTranslationRows, [2]);
  for (const k of files) assert.equal(current()[k], "");
  const empty = mockResponse();
  await api.handleSaveSubtitles(mockJsonRequest({jobId:job.id,translatedFile:job.translatedFile,segments:rows}),empty);
  assert.equal(empty.status, 400);
  assert.deepEqual(files.map(k => fs.readFileSync(dataPath(job[k]))),before);
  const translated = mockResponse();
  await api.handleSaveSubtitles(mockJsonRequest({jobId:job.id,segments:rows.map((r,i)=>({...r,translatedText:"译文"+i}))}),translated);
  assert.equal(translated.status,200);
  assert.equal(current().status,"edited");
  assert.ok(current().jsonFile);
  assert.equal(current().pendingTranslationRows, undefined);
});

test("reindexing a legacy edited job with only blank translations restores the source stage", () => {
  const {execFileSync} = require("node:child_process");
  const make = name => importSubtitleFile(writeInbox(name,toSrt(BILINGUAL_SEGMENTS,"bilingual"))).job;
  const legacy = make("legacy.srt");
  const valid = make("still-translated.srt");
  const file = dataPath(legacy.jsonFile);
  const blank = JSON.stringify(translationRows(legacy).map(r=>({...r,translatedText:"  "})));
  fs.writeFileSync(file,blank);
  const store = path.join(DATA_DIR,"jobs.json");
  const jobs = JSON.parse(fs.readFileSync(store));
  for (const job of jobs) if ([legacy.id,valid.id].includes(job.id)) job.status = "edited";
  fs.writeFileSync(store,JSON.stringify(jobs));
  const list = JSON.parse(execFileSync(process.execPath,["-e",
    'process.stdout.write(JSON.stringify(require("./server.js").getVisibleJobs()))'
  ],{cwd:path.join(__dirname,".."),encoding:"utf8"}));
  const restored = list.find(j=>j.id===legacy.id);
  assert.equal(restored.status,"transcribed");
  assert.equal(restored.jsonFile,"");
  assert.equal(restored.translatedFile,"");
  assert.equal(restored.transcriptFile,legacy.transcriptFile);
  assert.equal(fs.readFileSync(file,"utf8"),blank);
  assert.equal(list.find(j=>j.id===valid.id).jsonFile,valid.jsonFile);
});

test("a WMV companion is found by the same video whitelist as direct imports", t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-wmv-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const video = path.join(dir, "短片.WMV");
  fs.writeFileSync(video, "fixture");
  assert.equal(findSiblingVideoForSubtitle(path.join(dir, "短片.zh-CN.srt")), video);
});
