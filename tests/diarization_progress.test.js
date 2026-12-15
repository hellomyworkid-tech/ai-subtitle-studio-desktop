// pyannote / cam++ progress in the task status. A long video's diarization
// took minutes while the app only said 「说话人分离收尾中…」; the scripts now
// report diarization-progress lines (diarize_pyannote.py make_progress_hook,
// diarize_funasr.py attach_progress) and the server shows them:
//   - while ASR still runs alongside, ASR owns the status line; diarization
//     progress only goes to the task log (every 10% and each new step)
//   - once ASR is done and the app waits for diarization, the status line
//     shows the latest diarization progress and follows it
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-diarization-progress-test-"));
process.env.APP_DATA_DIR = DATA_DIR;

const {
  attachSpeakerDiarization,
  handleTaskStatus,
  runPython,
  updateAsrProgressFromOutput,
  updateDiarizationProgressFromOutput
} = require("../server.js");

function taskStatus(taskId) {
  let body = "";
  handleTaskStatus(taskId, { writeHead() {}, end(text) { body = text; } });
  return JSON.parse(body);
}

const progressLine = (percent, stage = "embeddings", completed = 0, total = 0) =>
  JSON.stringify({ event: "diarization-progress", stage, percent, ...(total ? { completed, total } : {}) }) + "\n";

function writeSidecar(name) {
  const transcriptJsonPath = path.join(DATA_DIR, `${name}.segments.json`);
  fs.writeFileSync(transcriptJsonPath, JSON.stringify({
    schema: "ai-subtitle-studio.transcript.v1",
    sentenceMode: true,
    segments: [{ id: 1, start: 0, end: 2, text: "海野さん" }]
  }));
  return transcriptJsonPath;
}

test("ASR keeps the status line while diarization runs alongside; the log gets the diarization steps", () => {
  const taskId = "diar-progress-alongside";
  const options = { taskId, diarizationProgress: true };
  updateAsrProgressFromOutput({ taskId }, JSON.stringify({ event: "asr-progress", stage: "Recognizing", percent: 40, current: 100, duration: 641 }) + "\n");
  updateDiarizationProgressFromOutput(options, progressLine(5, "segmentation", 300, 633));
  for (let percent = 12; percent <= 60; percent += 1) {
    updateDiarizationProgressFromOutput(options, progressLine(percent, "embeddings", percent, 99));
  }
  const status = taskStatus(taskId);
  assert.match(status.progress.detail, /^ASR: Recognizing/);
  const diarizationLogs = status.logs.filter((line) => /说话人分离/.test(line));
  // Each new step, then each 10%: segmentation 5, embeddings 12, 20, 30, 40, 50, 60.
  assert.equal(diarizationLogs.length, 7, diarizationLogs.join("\n"));
  assert.ok(diarizationLogs.some((line) => /提取声纹 60%/.test(line)));
  assert.ok(!status.logs.some((line) => line.includes("diarization-progress")), "no raw JSON in the log box");
});

test("waiting for diarization after ASR shows its progress and follows it", async () => {
  const taskId = "diar-progress-collect";
  const options = { taskId, diarizationProgress: true };
  updateDiarizationProgressFromOutput(options, progressLine(40, "embeddings", 24, 60));
  let finish;
  const pendingTurns = new Promise((resolve) => {
    finish = resolve;
  });
  const transcriptJsonPath = writeSidecar("collect");
  const attached = attachSpeakerDiarization({
    job: { id: "collect", audioPath: "missing.wav" },
    asrConfig: { diarize: true, diarizationEngine: "pyannote" },
    transcriptJsonPath,
    taskId,
    pendingTurns
  });
  assert.match(taskStatus(taskId).progress.detail, /说话人分离.*提取声纹 40%.*24\/60/);
  updateDiarizationProgressFromOutput(options, progressLine(75, "embeddings", 45, 60));
  const status = taskStatus(taskId).progress;
  assert.match(status.detail, /提取声纹 75%.*45\/60/);
  assert.equal(status.percent, 97, "the overall bar stays at the diarization step");
  finish([{ start: 0, end: 2, speaker: 0 }]);
  await attached;
  assert.equal(JSON.parse(fs.readFileSync(transcriptJsonPath, "utf8")).segments[0].speaker, 0);
  // Collected: later lines (a stray one from a finished child) no longer
  // touch the status line.
  updateDiarizationProgressFromOutput(options, progressLine(99, "embeddings", 60, 60));
  assert.doesNotMatch(taskStatus(taskId).progress.detail, /99%/);
});

test("both diarization engines ask for progress; cam++ names its VAD step", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  for (const name of ["runPyannoteSpeakerDiarization", "runFunAsrSpeakerDiarization"]) {
    const body = source.match(new RegExp(`async function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`))[0];
    assert.match(body, /diarizationProgress: true/, name);
  }
  assert.equal((source.match(/diarizationProgress: true/g) || []).length, 2);
  assert.match(source, /updateDiarizationProgressFromOutput\(options, text\);/);
  const taskId = "diar-progress-campp";
  updateDiarizationProgressFromOutput({ taskId, diarizationProgress: true }, progressLine(4, "vad"));
  assert.ok(taskStatus(taskId).logs.some((line) => /说话人分离：语音检测 4%/.test(line)));
});

test("overlapped diarization finishing before ASR does not jump the ASR bar to 100%", async () => {
  const taskId = "diar-finish-early";
  updateAsrProgressFromOutput(
    { taskId },
    JSON.stringify({ event: "asr-progress", stage: "Recognizing", percent: 32, current: 80, duration: 641 }) + "\n"
  );
  const result = await runPython(
    process.execPath,
    ["-e", 'console.log(JSON.stringify({ ok: true, turns: [{ speaker: 0, start: 0, end: 2 }] }))'],
    { taskId, diarizationProgress: true }
  );
  assert.equal(result.ok, true);
  const status = taskStatus(taskId).progress;
  assert.equal(status.percent, 32, "ASR progress percent must stay intact when diarization ends early");
  assert.match(status.detail, /^ASR: Recognizing/);
});

test("overlapped diarization failing does not mark the running ASR task as terminal failed", async () => {
  const taskId = "diar-fail-alongside";
  updateAsrProgressFromOutput(
    { taskId },
    JSON.stringify({ event: "asr-progress", stage: "Recognizing", percent: 45, current: 120, duration: 641 }) + "\n"
  );
  await assert.rejects(
    runPython(
      process.execPath,
      ["-e", 'console.error(JSON.stringify({ ok: false, error: "pyannote boom" })); process.exit(47)'],
      { taskId, diarizationProgress: true }
    ),
    /pyannote boom/
  );
  const status = taskStatus(taskId).progress;
  assert.equal(status.terminal, undefined, "a best-effort diarization failure must not abort the main ASR poll");
  assert.equal(status.percent, 45);
  assert.match(status.detail, /^ASR: Recognizing/);
});
