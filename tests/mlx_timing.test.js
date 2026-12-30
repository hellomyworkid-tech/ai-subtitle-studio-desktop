"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const timing = require("../electron/whisper-timing");

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-mlx-timing-"));
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));
process.env.APP_DATA_DIR = path.join(dir, "data");
process.env.APP_SETTINGS_DIR = dir;
process.env.SUBTITLE_NO_LISTEN = "1";
const srv = require("../server.js");
const data = () => ({
  schema:"ai-subtitle-studio.transcript.v1", engine:"whisper-mlx-sentence", sentenceMode:true,
  language:"ja", duration:4, config:{backend:"mlx", wordTimestamps:true},
  words: [[0,1,"本当？"],[1.04,1.6,"いえ"],[2.5,3,"私が弁償する。"],[3.8,3.92,"戦車も？"]]
    .map(([start,end,text]) => ({start,end,text,probability:0.91})),
  segments: [
    {id:1,start:0,end:1,sourceText:"本当？",wordStart:0,wordEnd:1},
    {id:2,start:1.04,end:3,sourceText:"いえ私が弁償する。",wordStart:1,wordEnd:3,no_speechProb:0.08},
    {id:3,start:3.8,end:3.92,sourceText:"戦車も？",wordStart:3,wordEnd:4}
  ]
});

function files(name, payload) {
  const transcriptPath = path.join(dir, name + ".srt");
  const transcriptJsonPath = path.join(dir, name + ".segments.json");
  const srt = payload.segments.map(({id,start,end,sourceText}) => [
    id, srv.formatSrtTime(1000*start)+" --> "+srv.formatSrtTime(1000*end),sourceText,""
  ].join("\n")).join("\n");
  fs.writeFileSync(transcriptPath, srt);
  fs.writeFileSync(transcriptJsonPath, JSON.stringify(payload));
  return { transcriptPath, transcriptJsonPath, model: "", jobId:name, taskId:"" };
}

test("MLX Japanese timing keeps native indices, raw text, confidence, short answers and downstream metadata", async () => {
  const payload = data();
  const paths = files("valid", payload);
  assert.equal(await srv.refineMlxTranscript(paths), 4);
  const result = JSON.parse(fs.readFileSync(paths.transcriptJsonPath));
  assert.ok(result.mlxWordTiming && !result.xxlWordTiming);
  assert.equal(result.engine, "whisper-mlx-sentence");
  assert.deepEqual(result.words, payload.words);
  assert.deepEqual(result.segments.map(r => r.sourceText), ["本当？","いえ","私が弁償する。","洗車も？"]);
  assert.deepEqual(result.segments.map(r => r.wordStart), [0,1,2,3]);
  assert.equal(result.segments[2].no_speechProb, 0.08);
  assert.equal(result.segments[3].rawSourceText, "戦車も？");
  assert.match(result.segments[3].sourceReview, /戦車/);
  assert.equal(result.segments[3].end, 4);
  assert.match(fs.readFileSync(paths.transcriptPath,"utf8"), /00:00:04,000\n洗車も？/);
  result.segments.forEach((row,i) => row.speaker = i < 2 ? 5 : 6);
  timing.checkReplies(result, [{speaker:5,start:0,end:1.3},{speaker:6,start:2.5,end:4}]);
  assert.equal(result.segments[1].speaker, 6);
  assert.match(result.segments[1].sourceReview, /短答/);
  const rows = srv.sidecarSegmentsToSubtitleSegments(result);
  for (const write of [srv.writeSemanticTranscriptSidecar, srv.writeCorrectedTranscriptSidecar]) {
    const out = path.join(process.env.APP_DATA_DIR, write.name + ".json");
    write(out, result, rows);
    const saved = JSON.parse(fs.readFileSync(out));
    assert.equal(saved.mlxWordTiming, true);
    assert.equal(saved.segments[1].speaker, 6);
    assert.match(saved.segments[3].sourceReview, /戦車/);
  }
});

test("MLX leaves disabled, stale or incomplete timing files untouched", async () => {
  for (const change of [
    p => p.config.wordTimestamps = false, p => p.engine = "other",
    p => p.segments[1].wordEnd = null, p => p.words[1].end = 1,
    p => p.words[1].text = "違う", p => p.segments[1].wordStart = 0,
    p => p.words[1].start = null, p => p.duration = 3
  ]) {
    const payload = data();
    change(payload);
    assert.equal(timing.fromMlx(payload), null);
  }
  const paths = files("stale", data());
  fs.writeFileSync(paths.transcriptPath,"updated");
  const original = fs.readFileSync(paths.transcriptJsonPath);
  assert.equal(await srv.refineMlxTranscript(paths), null);
  assert.equal(fs.readFileSync(paths.transcriptPath, "utf8"), "updated");
  assert.deepEqual(fs.readFileSync(paths.transcriptJsonPath), original);
});

test("MLX keeps spaces, music and existing segmentation outside Japanese", () => {
  const payload = data();
  payload.language = "en";
  payload.words[1].text = "New";
  payload.words[2].text = "York";
  payload.segments[1].sourceText = "New York";
  payload.segments[1].music = true;
  const timed = timing.fromMlx(payload);
  assert.equal(timed.segments.length, 3);
  assert.equal(timed.segments[1].text, "New York");
  assert.equal(timed.segments[1].music, true);
});