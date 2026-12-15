// Source edits made in the subtitle table before translation are written back
// into the transcript the translation step reads (P1-5b).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");

process.env.SUBTITLE_NO_LISTEN = "1";
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-transcript-edits-test-"));
process.env.APP_DATA_DIR = DATA_DIR;

const {
  applyTranscriptEdits,
  handleSaveTranscript,
  loadTranscriptSegments,
  prepareWordTimedSegmentsForCorrection,
  toSourceSrt
} = require("../server.js");

const TRANSCRIPTS = path.join(DATA_DIR, "transcripts");
fs.mkdirSync(TRANSCRIPTS, { recursive: true });

let counter = 0;
function writeTranscript({ name, sidecar = null, srtSegments = null, rawBackup = false }) {
  const base = `${name}-${counter += 1}`;
  const srtPath = path.join(TRANSCRIPTS, `${base}.srt`);
  const segments = srtSegments || sidecar.segments.map((segment) => ({
    start: formatTime(segment.start),
    end: formatTime(segment.end),
    sourceText: segment.sourceText || segment.text
  }));
  fs.writeFileSync(srtPath, toSourceSrt(segments), "utf8");
  if (sidecar) {
    fs.writeFileSync(path.join(TRANSCRIPTS, `${base}.segments.json`), JSON.stringify({ schema: "ai-subtitle-studio.transcript.v1", ...sidecar }));
  }
  if (rawBackup) {
    fs.writeFileSync(path.join(TRANSCRIPTS, `${base}.raw.srt`), toSourceSrt(segments), "utf8");
  }
  return { base, srtPath };
}

function formatTime(seconds) {
  return new Date(Math.round(seconds * 1000)).toISOString().slice(11, 23).replace(".", ",");
}

function rowsOf(srtPath) {
  return loadTranscriptSegments(srtPath).segments.map(({ start, end, sourceText }) => ({ start, end, sourceText }));
}

const SENTENCE_SIDECAR = {
  engine: "faster-whisper-xxl",
  sentenceMode: true,
  words: [],
  speakerTurns: [{ start: 0, end: 10, speaker: 0 }],
  segments: [
    { id: 1, start: 1.0, end: 2.0, text: "星見の先生もお待ちです。", speaker: 0 },
    { id: 2, start: 2.5, end: 3.5, text: "はい。", speaker: 1 }
  ]
};

test("sentence-mode transcript: the edit lands in SRT and sidecar, the rest is untouched", () => {
  const { base, srtPath } = writeTranscript({ name: "sentence", sidecar: SENTENCE_SIDECAR, rawBackup: true });
  const rows = rowsOf(srtPath);
  rows[0].sourceText = "星見野先生もお待ちです。";
  const result = applyTranscriptEdits(srtPath, rows);
  assert.deepEqual(result, { changed: 1, derived: false, convertedToSentenceMode: false });

  const reloaded = loadTranscriptSegments(srtPath);
  assert.equal(reloaded.source, "word-sidecar");
  assert.deepEqual(reloaded.segments.map((segment) => segment.sourceText), ["星見野先生もお待ちです。", "はい。"]);
  assert.deepEqual(reloaded.segments.map((segment) => segment.speaker), [0, 1], "speakers kept");
  assert.deepEqual(reloaded.sidecar.speakerTurns, SENTENCE_SIDECAR.speakerTurns);
  assert.match(fs.readFileSync(srtPath, "utf8"), /星見野先生もお待ちです。/);
  // The pre-correction backup mirrors the base transcript.
  assert.match(fs.readFileSync(path.join(TRANSCRIPTS, `${base}.raw.srt`), "utf8"), /星見野先生もお待ちです。/);
  // Unchanged rows are a no-op.
  assert.equal(applyTranscriptEdits(srtPath, rowsOf(srtPath)).changed, 0);
});

test("corrected transcript: stale correction texts are dropped so the hand edit is what gets translated", () => {
  const base = `ep-${counter += 1}`;
  const srtPath = path.join(TRANSCRIPTS, `${base}.corrected.srt`);
  const rawPath = path.join(TRANSCRIPTS, `${base}.raw.srt`);
  const sidecar = {
    schema: "ai-subtitle-studio.transcript.v1",
    sentenceMode: true,
    segments: [{
      id: 1,
      start: 7.5,
      end: 9.0,
      rawSourceText: "盛先生、アキに相談する時間はありますか?",
      sourceText: "盛先生、空きに相談する時間はありますか？",
      correctionText: "",
      translationSourceText: "盛先生、空きに相談する時間はありますか？",
      correctionTrusted: true
    }]
  };
  fs.writeFileSync(path.join(TRANSCRIPTS, `${base}.corrected.segments.json`), JSON.stringify(sidecar));
  fs.writeFileSync(srtPath, toSourceSrt([{ start: "00:00:07,500", end: "00:00:09,000", sourceText: sidecar.segments[0].sourceText }]));
  fs.writeFileSync(rawPath, "raw recognition backup");
  const rows = rowsOf(srtPath);
  rows[0].sourceText = "森先生、秋野に相談する時間はありますか？";
  assert.deepEqual(applyTranscriptEdits(srtPath, rows), { changed: 1, derived: true, convertedToSentenceMode: false });

  const [segment] = loadTranscriptSegments(srtPath).segments;
  assert.equal(segment.sourceText, "森先生、秋野に相談する時間はありますか？");
  assert.equal(segment.translationSourceText, "", "stale corrected text would be translated instead of the edit");
  assert.equal(segment.correctionTrusted, false);
  assert.equal(segment.rawSourceText, "盛先生、アキに相談する時間はありますか?", "original recognition kept");
  assert.equal(fs.readFileSync(rawPath, "utf8"), "raw recognition backup", "a corrected transcript never rewrites the raw backup");
});

test("word-timed transcript switches to sentence mode so the edit is not re-segmented away", async () => {
  const sidecar = {
    engine: "faster-whisper",
    sentenceMode: false,
    words: [
      { text: "校長", start: 1.0, end: 1.4 },
      { text: "からも", start: 1.4, end: 1.8 },
      { text: "指紋が", start: 1.8, end: 2.4 },
      { text: "出てる", start: 2.4, end: 3.0 }
    ],
    segments: [{ id: 1, start: 1.0, end: 3.0, text: "校長からも指紋が出てる", wordStart: 0, wordEnd: 4 }]
  };
  const { srtPath } = writeTranscript({ name: "word", sidecar });
  const rows = rowsOf(srtPath);
  rows[0].sourceText = "包丁からも指紋が出てる";
  assert.equal(applyTranscriptEdits(srtPath, rows).convertedToSentenceMode, true);

  const loaded = loadTranscriptSegments(srtPath);
  assert.equal(loaded.sidecar.sentenceMode, true);
  assert.deepEqual(loaded.sidecar.words, []);
  // Correction preparation now works from the edited segment text.
  const prepared = await prepareWordTimedSegmentsForCorrection(
    loaded.segments, loaded.sidecar, { provider: "openai", apiKey: "k", model: "m", boundaryRepair: false }, "word-edit"
  );
  assert.deepEqual(prepared.map((segment) => segment.sourceText), ["包丁からも指紋が出てる"]);
});

test("rows that no longer match the transcript are refused and nothing is written", () => {
  const { srtPath } = writeTranscript({ name: "mismatch", sidecar: SENTENCE_SIDECAR });
  const before = fs.readFileSync(srtPath, "utf8");
  const rows = rowsOf(srtPath);
  rows[0].sourceText = "edited";
  assert.ok(applyTranscriptEdits(srtPath, rows.slice(0, 1)).error, "cue count mismatch");
  rows[1].start = "00:00:02,600";
  assert.ok(applyTranscriptEdits(srtPath, rows).error, "time mismatch");
  assert.equal(fs.readFileSync(srtPath, "utf8"), before);
});

test("plain SRT transcript (no sidecar) is updated too", () => {
  const { srtPath } = writeTranscript({
    name: "plain",
    srtSegments: [{ start: "00:00:01,000", end: "00:00:02,000", sourceText: "戦車もまともにできない" }]
  });
  const rows = rowsOf(srtPath);
  rows[0].sourceText = "準備も満足にできない";
  assert.equal(applyTranscriptEdits(srtPath, rows).changed, 1);
  assert.equal(loadTranscriptSegments(srtPath).segments[0].sourceText, "準備も満足にできない");
});

test("/api/save-transcript only accepts transcripts inside the transcript folder", async () => {
  const call = async (body) => {
    const req = Readable.from([Buffer.from(JSON.stringify(body))]);
    req.headers = { "content-type": "application/json" };
    const res = { status: 0, body: "", writeHead(status) { this.status = status; }, end(text) { this.body = text; } };
    await handleSaveTranscript(req, res);
    return { status: res.status, json: JSON.parse(res.body) };
  };
  const { base, srtPath } = writeTranscript({ name: "api", sidecar: SENTENCE_SIDECAR });
  const rows = rowsOf(srtPath);
  rows[1].sourceText = "はい、どうぞ。";
  const ok = await call({ file: `data/transcripts/${base}.srt`, segments: rows });
  assert.equal(ok.status, 200);
  assert.equal(ok.json.changed, 1);
  const translations = path.join(DATA_DIR, "translations");
  fs.mkdirSync(translations, { recursive: true });
  fs.writeFileSync(path.join(translations, "x.zh-CN.srt"), "1\n00:00:01,000 --> 00:00:02,000\nx\n");
  assert.equal((await call({ file: "data/translations/x.zh-CN.srt", segments: [] })).status, 404);
  assert.equal((await call({ file: "../outside.srt", segments: [] })).status, 404);
});

// ---------------------------------------------------------------------------
// Frontend wiring
// ---------------------------------------------------------------------------

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
const fnSource = (name) => {
  const match = APP_SOURCE.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  assert.ok(match, `${name} not found`);
  return match[0];
};

test("app.js: saving an untranslated table writes back to the transcript first; translating saves first", () => {
  const save = fnSource("persistSubtitleEdits");
  assert.ok(save.indexOf("await saveTranscriptEdits()") > 0);
  assert.ok(save.indexOf("await saveTranscriptEdits()") < save.indexOf("/api/save-subtitles"), "write-back runs before the deliverable save");
  assert.match(save, /tableIsTranscript = Boolean\(currentTranscriptFile\) &&\s*!currentSubtitleSegments\.some/);
  const translate = fnSource("translateSubtitles");
  assert.match(translate, /currentStage === "transcribed" && !\(await ensureSubtitleEditsSaved\(\)\)/);
  assert.match(translate, /keepHandEditedCorrection = !options\.restart &&/);
  assert.match(translate, /if \(!options\.skipCorrection && !keepHandEditedCorrection\)/);
  assert.match(fnSource("saveTranscriptEdits"), /fetch\("\/api\/save-transcript"/);
});
