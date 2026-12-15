// A stop from the UI must leave a trace in the task log. The log of a
// 2-hour recognition the user stopped (twice) just ended with Python's
// resource_tracker shutdown warnings, printed twice: the stream copy, then
// the whole stderr again as the "error" of the killed process.
const test = require("node:test");
const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const { EventEmitter } = require("node:events");
const { Readable } = require("node:stream");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "task-cancel-log-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const { handleCancelTask, runPython } = require("../server.js");

const SHUTDOWN_WARNING = "resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown";

function readTaskLog(taskId) {
  return fs.readFileSync(path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`), "utf8");
}

function cancel(taskId) {
  const req = Readable.from([Buffer.from(JSON.stringify({ taskId }))]);
  return handleCancelTask(req, { writeHead() {}, end() {} });
}

// A python child that prints the shutdown warning and dies from the kill.
function fakeKilledPython() {
  const originalSpawn = childProcess.spawn;
  childProcess.spawn = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.pid = undefined;
    child.kill = () => {};
    process.nextTick(() => {
      child.stderr.emit("data", `${SHUTDOWN_WARNING}\n`);
      child.emit("close", null);
    });
    return child;
  };
  return () => {
    childProcess.spawn = originalSpawn;
  };
}

test("a cancelled task says so in its log", async () => {
  const taskId = "cancel-log-record";
  await cancel(taskId);
  assert.match(readTaskLog(taskId), /Task cancelled by the user/);
});

test("a killed python task of a cancelled task reports the cancel, not its stderr", async () => {
  const taskId = "cancel-log-killed-python";
  await cancel(taskId);
  const restore = fakeKilledPython();
  try {
    await assert.rejects(runPython("python3", ["transcribe.py"], { taskId }), /^Error: Python task was cancelled\.$/);
  } finally {
    restore();
  }
  const lines = readTaskLog(taskId).trim().split("\n");
  assert.equal(lines.filter((line) => line.includes("leaked semaphore")).length, 1, "the warning is logged once, as streamed");
  assert.match(lines.at(-1), /Python task was cancelled\.$/);
});

test("a python task that crashes on its own still reports its stderr", async () => {
  const taskId = "cancel-log-real-crash";
  const restore = fakeKilledPython();
  try {
    await assert.rejects(runPython("python3", ["transcribe.py"], { taskId }), /leaked semaphore/);
  } finally {
    restore();
  }
});
