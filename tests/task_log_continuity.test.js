// Task log box (app.js): a 1 s audio extraction logs between two status
// polls and then chains straight into recognition, which used to start a
// fresh task log: the user never saw a single extraction line. The real
// functions are extracted from app.js and driven against a fake
// /api/tasks/status with stub timers.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");

function extractFunction(name, { optional = false } = {}) {
  const match = APP_SOURCE.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  if (!match && optional) {
    return "";
  }
  assert.ok(match, `${name} not found in app.js`);
  return match[0];
}

function loadTaskLog() {
  const serverLogs = new Map();
  const intervals = [];
  const pending = [];
  let holdResponses = false;
  const env = {
    window: {
      setInterval: (fn) => { intervals.push(fn); return intervals.length; },
      clearInterval: () => {},
      setTimeout: () => 0,
      clearTimeout: () => {}
    },
    fetch: (url) => {
      const taskId = new URL(url, "http://local").searchParams.get("taskId");
      const respond = () => ({ ok: true, json: async () => ({ ok: true, taskId, logs: [...(serverLogs.get(taskId) || [])], progress: null }) });
      if (holdResponses) {
        return new Promise((resolve) => pending.push(() => resolve(respond())));
      }
      return Promise.resolve(respond());
    },
    taskLog: { textContent: "", classList: { remove() {}, add() {} }, scrollTop: 0, scrollHeight: 0, clientHeight: 0 },
    taskDetail: { textContent: "" },
    taskStatus: { textContent: "" },
    taskName: { textContent: "" },
    progressBar: { style: { width: "0%" } },
    xxlEngineStatus: { textContent: "" },
    retranslateButton: { disabled: false }
  };
  const timeoutConstant = APP_SOURCE.match(/const TASK_STATUS_POLL_TIMEOUT_MS = \d+;/);
  assert.ok(timeoutConstant, "TASK_STATUS_POLL_TIMEOUT_MS missing");
  const names = ["beginTask", "endTask", "resetTaskLog", "appendTaskLogLine", "startTaskLogPolling", "stopTaskLogPolling"];
  // Helpers the fix may add; absent before it.
  const optionalNames = ["renderTaskLogs", "flushTaskLog"];
  const factory = new Function(
    "env",
    `const { window, fetch, taskLog, taskDetail, taskStatus, taskName, progressBar, xxlEngineStatus, retranslateButton } = env;
    let activeTaskController = null, activeTaskId = "", activeTaskJobId = "", resumeAction = null, stoppingTask = false;
    let currentJobId = "job-1", selectedFile = null, batchMode = false, xxlDownloadInProgress = false;
    let taskLogPollTimer = null, taskLogPollFailures = 0, taskLogServerUnreachable = false, taskLogPollInFlight = false;
    let taskLogEntries = [];
    ${timeoutConstant[0]}
    const text = { translating: "translating", transcribing: "transcribing" };
    const isTaskLogPinnedToBottom = () => true;
    const scheduleResourceRefresh = () => {};
    const clearUtilityProgress = () => {};
    const finishUtilityProgress = () => {};
    const setTaskControl = () => {};
    const showTaskWarning = () => {};
    const updateActionButtons = () => {};
    const getActiveTaskDisplayName = () => "";
    ${names.map((name) => extractFunction(name)).join("\n")}
    ${optionalNames.map((name) => extractFunction(name, { optional: true })).join("\n")}
    return {
      beginTask, endTask, appendTaskLogLine,
      activeTaskId: () => activeTaskId,
      switchBatchTask: (id) => { activeTaskId = id; }
    };`
  );
  const api = factory(env);
  return {
    api,
    serverLogs,
    log: () => env.taskLog.textContent,
    tick: async () => {
      intervals.at(-1)();
      await settle();
    },
    hold: () => { holdResponses = true; },
    release: async () => {
      holdResponses = false;
      pending.splice(0).forEach((resolve) => resolve());
      await settle();
    }
  };
}

const settle = async () => {
  for (let round = 0; round < 5; round += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
};

test("a step that chains into the next keeps its lines although no poll ran", async () => {
  const box = loadTaskLog();
  const extraction = box.api.beginTask("job-1");
  const extractionId = box.api.activeTaskId();
  // ffmpeg is done (0.7 s) before the first status poll.
  box.serverLogs.set(extractionId, ["Task started: ffmpeg", "提取音频: 00:10:41 / 00:10:41, about 99%"]);
  box.api.endTask(extraction);
  // extractAudio -> transcribeAudio: recognition begins right away.
  box.api.beginTask("job-1", { continueLog: true });
  const recognitionId = box.api.activeTaskId();
  await settle();
  box.serverLogs.set(recognitionId, ["ASR: Preparing ASR"]);
  await box.tick();
  assert.equal(box.log(), ["Task started: ffmpeg", "提取音频: 00:10:41 / 00:10:41, about 99%", "ASR: Preparing ASR"].join("\n"));
});

test("the lines a task logs after the last poll are shown when it ends", async () => {
  const box = loadTaskLog();
  const recognition = box.api.beginTask("job-1");
  const id = box.api.activeTaskId();
  box.serverLogs.set(id, ["ASR: Recognizing"]);
  await box.tick();
  box.serverLogs.set(id, ["ASR: Recognizing", "ASR: Recognition complete"]);
  box.api.endTask(recognition);
  await settle();
  assert.equal(box.log(), "ASR: Recognizing\nASR: Recognition complete");
});

test("a fresh step clears the box and a late final fetch cannot bring old lines back", async () => {
  const box = loadTaskLog();
  const first = box.api.beginTask("job-1");
  const firstId = box.api.activeTaskId();
  box.serverLogs.set(firstId, ["old task line"]);
  await box.tick();
  box.hold();
  box.api.endTask(first);
  box.api.beginTask("job-1");
  const secondId = box.api.activeTaskId();
  await box.release();
  assert.equal(box.log(), "");
  box.serverLogs.set(secondId, ["new task line"]);
  await box.tick();
  assert.equal(box.log(), "new task line");
});

test("local notes keep their place among the server lines and survive the final fetch", async () => {
  const box = loadTaskLog();
  const task = box.api.beginTask("job-1");
  const id = box.api.activeTaskId();
  box.serverLogs.set(id, ["s1"]);
  await box.tick();
  box.api.appendTaskLogLine("note after s1");
  box.serverLogs.set(id, ["s1", "s2"]);
  await box.tick();
  assert.equal(box.log(), "s1\nnote after s1\ns2");
  box.api.appendTaskLogLine("任务已停止。");
  box.api.endTask(task, { stopped: true });
  await settle();
  assert.equal(box.log(), "s1\nnote after s1\ns2\n任务已停止。");
});

test("batch sub-tasks (activeTaskId switched without beginTask) still show one file at a time", async () => {
  const box = loadTaskLog();
  box.api.beginTask("");
  box.api.switchBatchTask("batch-file-1");
  box.serverLogs.set("batch-file-1", ["file 1 line"]);
  await box.tick();
  assert.equal(box.log(), "file 1 line");
  box.api.switchBatchTask("batch-file-2");
  box.serverLogs.set("batch-file-2", ["file 2 line"]);
  await box.tick();
  assert.equal(box.log(), "file 2 line");
});

test("extraction hands its log on to the recognition it starts", () => {
  const extractAudio = extractFunction("extractAudio");
  assert.match(extractAudio, /await transcribeAudio\(\{ continueLog: true \}\);/);
  const transcribeAudio = extractFunction("transcribeAudio");
  assert.match(transcribeAudio, /beginTask\(currentJobId, \{ continueLog: Boolean\(options\.continueLog\) \}\)/);
});
