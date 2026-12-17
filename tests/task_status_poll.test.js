// Task status polling (app.js): a backend that stops answering — e.g. its
// event loop blocked by a synchronous dependency probe — must be noticed.
// The real functions are extracted from app.js and driven with stub timers.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");

function extract(name) {
  const match = APP_SOURCE.match(new RegExp(`function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  assert.ok(match, `${name} not found in app.js`);
  return match[0];
}

function loadPolling(fetchImpl) {
  const intervals = [];
  const timeouts = [];
  const env = {
    window: {
      setInterval: (fn) => { intervals.push(fn); return intervals.length; },
      clearInterval: () => {},
      setTimeout: (fn) => { timeouts.push(fn); return timeouts.length; },
      clearTimeout: () => {}
    },
    fetch: fetchImpl,
    taskLog: { textContent: "", classList: { remove() {}, add() {} }, scrollTop: 0, scrollHeight: 0, clientHeight: 0 },
    taskDetail: { textContent: "" },
    taskStatus: { textContent: "" },
    progressBar: { style: { width: "0%" } },
    xxlEngineStatus: { textContent: "" }
  };
  const timeoutConstant = APP_SOURCE.match(/const TASK_STATUS_POLL_TIMEOUT_MS = \d+;/);
  assert.ok(timeoutConstant, "TASK_STATUS_POLL_TIMEOUT_MS missing");
  const factory = new Function(
    "env",
    `const { window, fetch, taskLog, taskDetail, taskStatus, progressBar, xxlEngineStatus } = env;
    let activeTaskId = "task-1", batchMode = false, xxlDownloadInProgress = false, installingCuda = false, currentDownload = null;
    let taskLogPollTimer = null, taskLogPollFailures = 0, taskLogServerUnreachable = false, taskLogPollInFlight = false;
    ${timeoutConstant[0]}
    const text = { translating: "translating", transcribing: "transcribing" };
    const isTaskLogPinnedToBottom = () => true;
    const clearUtilityProgress = () => {};
    const finishUtilityProgress = () => {};
    ${extract("startTaskLogPolling")}
    ${extract("stopTaskLogPolling")}
    return { startTaskLogPolling, failures: () => taskLogPollFailures, unreachable: () => taskLogServerUnreachable };`
  );
  return { api: factory(env), env, intervals, timeouts };
}

// A fetch that never answers until its signal aborts (a blocked backend).
function hangingFetch(calls) {
  return (url, init = {}) => {
    calls.push(url);
    return new Promise((_resolve, reject) => {
      init.signal?.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
    });
  };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("a backend that never answers is reported after 5 timed-out polls", async () => {
  const calls = [];
  const { api, env, intervals, timeouts } = loadPolling(hangingFetch(calls));
  api.startTaskLogPolling();
  const tick = intervals[0];
  for (let poll = 1; poll <= 5; poll += 1) {
    tick();
    await flush();
    timeouts.at(-1)(); // the poll timeout fires
    await flush();
    assert.equal(api.failures(), poll);
  }
  assert.equal(api.unreachable(), true);
  assert.match(env.taskDetail.textContent, /本地服务未响应/);
  assert.match(env.taskDetail.textContent, /重启应用/);
  assert.equal(calls.length, 5);
});

test("polls do not pile up while one is still waiting", async () => {
  const calls = [];
  const { api, intervals } = loadPolling(hangingFetch(calls));
  api.startTaskLogPolling();
  intervals[0]();
  intervals[0]();
  intervals[0]();
  await flush();
  assert.equal(calls.length, 1, "only one status request in flight");
});

test("an answer resets the failure count and clears the warning", async () => {
  let answer = false;
  const calls = [];
  const fetchImpl = (url, init) => (answer
    ? Promise.resolve({ ok: true, json: async () => ({ logs: [] }) })
    : hangingFetch(calls)(url, init));
  const { api, env, intervals, timeouts } = loadPolling(fetchImpl);
  api.startTaskLogPolling();
  for (let poll = 0; poll < 5; poll += 1) {
    intervals[0]();
    await flush();
    timeouts.at(-1)();
    await flush();
  }
  assert.equal(api.unreachable(), true);
  answer = true;
  intervals[0]();
  await flush();
  await flush();
  assert.equal(api.failures(), 0);
  assert.equal(api.unreachable(), false);
  assert.equal(env.taskDetail.textContent, "");
});
