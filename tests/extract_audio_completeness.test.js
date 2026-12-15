// ffmpeg ends a read that stops early (a network share dropping out) like a
// finished one: exit 0 and a valid, short WAV. Check the WAV against the
// source's audio length, retries once, and refuses an unstable read.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "extract-completeness-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const childProcess = require("node:child_process");
const { Readable } = require("node:stream");

const { extractCompleteAudio, handleExtractAudio } = require("../server.js");

const SOURCE = 6923; // 01:55:23

// Each run "writes" a WAV of the next length; measure() reads the last one.
function fakeExtraction(lengths, stderrs = []) {
  let run = -1;
  return {
    runs: () => run + 1,
    runExtraction: async () => {
      run += 1;
      return { stderr: stderrs[run] || "" };
    },
    measure: () => lengths[run]
  };
}

function taskLog(taskId) {
  const file = path.join(APP_DATA_DIR, "logs", `task-${taskId}.log`);
  return fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "";
}

test("a complete extraction runs once", async () => {
  const fake = fakeExtraction([SOURCE - 0.3]);
  const result = await extractCompleteAudio(fake.runExtraction, { expectedSeconds: SOURCE, measure: fake.measure, taskId: "complete" });
  assert.equal(fake.runs(), 1);
  assert.equal(result.seconds, SOURCE - 0.3);
});

test("a read that stops early is retried, and the complete retry is used", async () => {
  const fake = fakeExtraction([1143, SOURCE]);
  const result = await extractCompleteAudio(fake.runExtraction, { expectedSeconds: SOURCE, measure: fake.measure, taskId: "retry-ok" });
  assert.equal(fake.runs(), 2);
  assert.equal(result.seconds, SOURCE);
  assert.match(taskLog("retry-ok"), /stopped early at 00:19:03 of 01:55:23; retrying once/);
});

test("two reads that stop at different points fail, with the advice to copy the video locally", async () => {
  const fake = fakeExtraction([1143, 2710]);
  await assert.rejects(
    extractCompleteAudio(fake.runExtraction, { expectedSeconds: SOURCE, measure: fake.measure, taskId: "unstable" }),
    (error) => /音频提取不完整/.test(error.message) && /00:19:03/.test(error.message) && /00:45:10/.test(error.message) && /01:55:23/.test(error.message) && /复制到本机/.test(error.message)
  );
  assert.equal(fake.runs(), 2);
});

test("two reads that end at the same point: the file's audio ends there, kept with a log line", async () => {
  const fake = fakeExtraction([6800, 6800.4]);
  const result = await extractCompleteAudio(fake.runExtraction, { expectedSeconds: SOURCE, measure: fake.measure, taskId: "short-audio" });
  assert.equal(result.seconds, 6800.4);
  assert.equal(result.short, true);
  assert.match(taskLog("short-audio"), /both reads end at 01:53:20/);
});

test("without a known source length nothing is checked", async () => {
  const fake = fakeExtraction([1143]);
  await extractCompleteAudio(fake.runExtraction, { expectedSeconds: 0, measure: fake.measure, taskId: "unknown" });
  assert.equal(fake.runs(), 1);
});

test("ffmpeg's own error behind an early stop goes to the log", async () => {
  const stderr = [
    "size=   35712kB time=00:19:01.12 bitrate= 256.0kbits/s speed=9.58x",
    "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x7f8] stream 1, offset 0x5d3f1a2: partial file",
    "Error during demuxing: Input/output error",
    "size=   35734kB time=00:19:03.04 bitrate= 256.0kbits/s speed=9.58x"
  ].join("\n");
  const fake = fakeExtraction([1143, SOURCE], [stderr]);
  await extractCompleteAudio(fake.runExtraction, { expectedSeconds: SOURCE, measure: fake.measure, taskId: "reason" });
  const log = taskLog("reason");
  assert.match(log, /partial file/);
  assert.match(log, /Input\/output error/);
  assert.doesNotMatch(log, /bitrate=/);
});

test("handleExtractAudio checks the WAV against the selected audio stream", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const handler = source.slice(source.indexOf("async function handleExtractAudio("), source.indexOf("async function readDirectVideoFile("));
  assert.match(handler, /await extractCompleteAudio\(/);
  assert.match(handler, /expectedSeconds: audioStream \? audioStream\.duration : 0/);
  assert.match(handler, /measure: \(\) => getMediaDurationSeconds\(audioPath\)/);
});

test("a short source is reported: the extract response carries a warning the UI puts in the log box", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const handler = source.slice(source.indexOf("async function handleExtractAudio("), source.indexOf("async function readDirectVideoFile("));
  assert.match(handler, /extraction\.short/);
  assert.match(handler, /audioWarning: audioWarning \|\| undefined/);
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const extractAudio = app.slice(app.indexOf("async function extractAudio("), app.indexOf("function createVideoFormData("));
  assert.match(extractAudio, /if \(result\.audioWarning\) \{\s*appendTaskLogLine\(`⚠ \$\{result\.audioWarning\}`\);/);
});

const HAS_FFMPEG = ["ffmpeg", "ffprobe"].every((tool) => !childProcess.spawnSync(tool, ["-version"]).error);

test("real ffmpeg: a cut-off file (container says 20 s) is read twice and kept with a warning", { skip: !HAS_FFMPEG && "needs ffmpeg/ffprobe on PATH" }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "extract-cutoff-"));
  const full = path.join(dir, "full.mp4");
  const cut = path.join(dir, "cut.mp4");
  const made = childProcess.spawnSync("ffmpeg", [
    "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=20", "-f", "lavfi", "-i", "color=c=black:s=160x120:d=20",
    "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-movflags", "+faststart", full
  ]);
  assert.equal(made.status, 0, String(made.stderr));
  const bytes = fs.readFileSync(full);
  fs.writeFileSync(cut, bytes.subarray(0, Math.floor(bytes.length * 0.3)));

  const taskId = "real-cutoff";
  const req = Readable.from([Buffer.from(JSON.stringify({ filePath: cut, name: "cut.mp4" }))]);
  req.headers = { "content-type": "application/json", "x-task-id": taskId };
  let status = 0;
  let body = "";
  await handleExtractAudio(req, { writeHead(code) { status = code; }, end(text) { body = text; } });
  const result = JSON.parse(body);
  assert.equal(status, 200, body);
  assert.match(result.audioWarning, /源文件的音频只到 00:00:0\d（标称 00:00:20）/);
  const log = taskLog(taskId);
  assert.match(log, /stopped early at 00:00:0\d of 00:00:20; retrying once/);
  assert.match(log, /ffmpeg: .*partial file/);
  assert.match(log, /both reads end at/);
});
