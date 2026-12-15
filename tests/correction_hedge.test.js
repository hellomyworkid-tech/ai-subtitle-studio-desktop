// Hedged correction requests. A correction call occasionally hangs until the
// stall limit (45 s on gemini-3-flash) although the same batch, halved,
// answers in 1-4 s (example: cues 131-140 took 47.8 s, the halves 1.2 s
// and 3.9 s). Once a call runs past 5x the run's median (at least 12 s), the
// halved retry starts alongside it and whichever succeeds first is used; the
// slow call is not killed, so a healthy-but-slow answer can still win.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-correction-hedge-test-"));

const { createLlmStallLimit, runWithHedge } = require("../server.js");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const after = (ms, value) => sleep(ms).then(() => value);
const failAfter = (ms, message) => sleep(ms).then(() => {
  throw new Error(message);
});

test("hedge delay: none until 4 answers, then 5x median with a 12 s floor, never at or past the stall limit", () => {
  const fast = createLlmStallLimit(120000);
  assert.equal(fast.hedgeMs(), null);
  [1800, 2000, 2300].forEach((ms) => fast.record(ms));
  assert.equal(fast.hedgeMs(), null, "3 samples are not enough");
  fast.record(3300);
  assert.equal(fast.hedgeMs(), 12000, "fast provider: floor");
  const medium = createLlmStallLimit(120000);
  [4000, 4500, 5000, 6000].forEach((ms) => medium.record(ms));
  assert.equal(medium.hedgeMs(), 25000);
  // Slow providers (local / reasoning models): 5x median reaches the stall
  // limit, so nothing changes for them.
  const slow = createLlmStallLimit(120000);
  [18000, 21000, 25000, 30000].forEach((ms) => slow.record(ms));
  assert.equal(slow.hedgeMs(), null);
});

test("a fast primary never starts the hedge", async () => {
  let hedged = 0;
  const value = await runWithHedge(() => after(5, "primary"), () => {
    hedged += 1;
    return after(1, "hedge");
  }, 50);
  assert.equal(value, "primary");
  await sleep(80);
  assert.equal(hedged, 0);
});

test("a hanging primary is overtaken by the hedge", async () => {
  const started = Date.now();
  const notices = [];
  const value = await runWithHedge(() => after(5000, "primary"), () => after(10, "hedge"), 40, () => notices.push("hedge"));
  assert.equal(value, "hedge");
  assert.ok(Date.now() - started < 500);
  assert.deepEqual(notices, ["hedge"]);
});

test("a slow but healthy primary still wins over a slower hedge", async () => {
  const value = await runWithHedge(() => after(60, "primary"), () => after(400, "hedge"), 20);
  assert.equal(value, "primary");
});

test("failures: before the hedge the primary error surfaces; after it the other attempt decides", async () => {
  await assert.rejects(() => runWithHedge(() => failAfter(5, "primary broke"), () => after(1, "hedge"), 50), /primary broke/);
  assert.equal(await runWithHedge(() => failAfter(80, "primary broke"), () => after(10, "hedge"), 20), "hedge");
  assert.equal(await runWithHedge(() => after(80, "primary"), () => failAfter(5, "hedge broke"), 20), "primary");
  await assert.rejects(() => runWithHedge(() => failAfter(80, "primary broke"), () => failAfter(5, "hedge broke"), 20), /primary broke/);
});

test("a call started before enough answers still gets hedged once the delay is known", async () => {
  // In this scenario the hung call was one of the first six, started when the
  // run had no samples yet; the delay must be re-read while it runs.
  let known = null;
  setTimeout(() => {
    known = 30;
  }, 40);
  const started = Date.now();
  const value = await runWithHedge(() => after(5000, "primary"), () => after(5, "hedge"), () => known, null, { pollMs: 10 });
  assert.equal(value, "hedge");
  assert.ok(Date.now() - started < 500);
});

test("without a hedge delay the primary runs alone", async () => {
  assert.equal(await runWithHedge(() => after(5, "primary"), () => {
    throw new Error("must not run");
  }, null), "primary");
});

test("the correction retry layer hedges its first attempt with the halved retry", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const retry = source.match(/async function requestCorrectionBatchWithRetry\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(retry, /options\.stallLimit\?\.hedgeMs\(\)/);
  assert.match(retry, /runWithHedge\(/);
});
