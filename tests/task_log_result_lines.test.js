// A script's final JSON result line is for the server, which logs its own
// summary of it ("Speaker diarization: 6 speakers, 122 turns, ..."). In the
// log box it was a wall of text (every diarization turn) re-sent on each
// status poll, and stdout was logged per pipe chunk, so a long line came out
// cut in two mid-token ('"tart": 5181.5, ...'). Logs keep a short outcome, not the private result payload.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "task-log-result-lines-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const { runPython, handleTaskStatus } = require("../server.js");

function fakePython(chunks, code = 0) {
  const originalSpawn = childProcess.spawn;
  childProcess.spawn = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.pid = undefined;
    child.kill = () => {};
    process.nextTick(() => {
      for (const chunk of chunks) {
        child.stdout.emit("data", chunk);
      }
      child.emit("close", code);
    });
    return child;
  };
  return () => {
    childProcess.spawn = originalSpawn;
  };
}

function statusLogs(taskId) {
  let body = "";
  handleTaskStatus(taskId, { writeHead() {}, end(text) { body = text; } });
  return JSON.parse(body).logs;
}

const RESULT = '{"ok": true, "turns": [{"start": 1.0, "end": 2.0, "speaker": 0}, {"start": 3.0, "end": 4.0, "speaker": 1}], "speakerCount": 2}';

test("a split result is parsed whole but the file retains only the outcome", async () => {
  const taskId = "result-line-split";
  const cut = RESULT.indexOf('{"start": 3.0');
  const restore = fakePython(["Clustering...\n", RESULT.slice(0, cut), `${RESULT.slice(cut)}\n`]);
  let result;
  try {
    result = await runPython("python3", ["diarize.py"], { taskId });
  } finally {
    restore();
  }
  assert.equal(result.speakerCount, 2);
  const logs = statusLogs(taskId);
  assert.ok(logs.some((line) => line.endsWith("Clustering...")), logs.join("\n"));
  assert.ok(!logs.some((line) => line.includes('"speaker"')), logs.join("\n"));
  const fileLines = fs.readFileSync(path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`), "utf8").trim().split("\n");
  assert.equal(fileLines.filter((line) => line.includes('"speaker"')).length, 0);
  assert.ok(fileLines.some((line) => line.endsWith('{"ok":true}')));
});

test("ordinary output split across chunks is logged as whole lines", async () => {
  const taskId = "plain-line-split";
  const restore = fakePython(["modelscope - INFO - Extracting emb", "eddings...\nPost processing...", "\n"]);
  try {
    await runPython("python3", ["diarize.py"], { taskId, failFastOnJsonError: false }).catch(() => {});
  } finally {
    restore();
  }
  const logs = statusLogs(taskId).map((line) => line.replace(/^\S+(?: [AP]M)? /, ""));
  assert.ok(logs.includes("modelscope - INFO - Extracting embeddings..."), logs.join("\n"));
  assert.ok(logs.includes("Post processing..."), logs.join("\n"));
});

test("a last line without a newline is still logged when the process ends", async () => {
  const taskId = "unterminated-last-line";
  const restore = fakePython(["Done without newline"]);
  try {
    await runPython("python3", ["tool.py"], { taskId }).catch(() => {});
  } finally {
    restore();
  }
  assert.ok(statusLogs(taskId).some((line) => line.endsWith("Done without newline")));
});
