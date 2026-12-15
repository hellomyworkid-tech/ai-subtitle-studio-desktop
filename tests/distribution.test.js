const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const root = path.join(__dirname, "..");

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-dist-check-"));
process.env.APP_DATA_DIR = dir;
process.env.APP_SETTINGS_DIR = dir;
process.env.SUBTITLE_NO_LISTEN = "1";
const { mergeShortSubtitleSegments, buildCorrectionSystemPrompt } = require("../server");
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));

test("neither distribution copies arbitrary assets, reference files, or Windows DLLs", () => {
  for (const config of [require("../package.json").build, require("../electron-builder.slim.json")]) {
    assert.ok(config.files.includes("LICENSE"));
    assert.ok(config.files.includes("NOTICE.md"));
    assert.ok(config.files.includes("licenses/*.txt"));
    assert.ok(config.files.includes("assets/app-icon.ico"));
    assert.ok(!config.files.includes("assets/**"));
    assert.doesNotMatch(JSON.stringify(config), /vcredist|vc-reference|legacy\/|\.dll/i);
  }
  assert.match(fs.readFileSync(path.join(root, "licenses/VideoCaptioner-GPL-3.0.txt"), "utf8"), /Version 3, 29 June 2007/);
});

test("project metadata agrees and each license retains its original text", () => {
  const { createHash } = require("node:crypto");
  assert.equal(require("../package.json").license, "GPL-3.0-only");
  assert.equal(require("../package-lock.json").packages[""].license, "GPL-3.0-only");
  for (const [file, digest] of [
    ["LICENSE", "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"],
    ["licenses/Python-runtime.txt", "db84669b5757ad57db97a6f375854437e3c6ddc6224911a1b31bae3f277293bc"],
    ["licenses/Feather-MIT.txt", "308028e93fcf84972523cdf6e616f73168546b4953895f516d01287f16fe7bee"],
    ["licenses/VideoCaptioner-GPL-3.0.txt", "cd9e4ff8a0fb8b98c46f49e9141760b5e22bdfefb37b90d97761f88fb2a66de4"]
  ]) {
    const canonical = fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/g, "\n");
    assert.equal(createHash("sha256").update(canonical).digest("hex"), digest, file);
  }
});

test("a known speaker survives a chain of short fragments and prevents a cross-speaker join", () => {
  const cues = ["海", "空气", "好"].map((sourceText, index) => ({
    start: "00:00:0" + index + ",000", end: "00:00:0" + (index + 1) + ",000",
    sourceText, words: [{ word: sourceText }]
  }));
  cues[1].speaker = 0;
  cues[2].speaker = 1;
  const before = structuredClone(cues);
  const out = mergeShortSubtitleSegments(cues);
  assert.deepEqual(out.map(cue => cue.speaker), [0, 1]);
  assert.equal(out[0].end, cues[1].end);
  assert.deepEqual(out[0].words, [...cues[0].words, ...cues[1].words]);
  assert.deepEqual(cues, before);
});

test("short cue grouping respects pause thresholds and never shortens the end on overlapping cues", () => {
  const left = { start: "00:00:00,000", end: "00:00:01,000", sourceText: "云" };
  const right = { start: "00:00:01,499", end: "00:00:02,000", sourceText: "图" };
  assert.equal(mergeShortSubtitleSegments([left, right]).length, 1);
  assert.equal(mergeShortSubtitleSegments([left, { ...right, start: "00:00:01,500" }]).length, 2);
  assert.equal(mergeShortSubtitleSegments([left, { ...right, start: "00:00:00,920", end: "00:00:00,960" }]).length, 2);
});

test("proofreading treats dialogue as data and preserves IDs in both modes", () => {
  assert.notEqual(buildCorrectionSystemPrompt(), buildCorrectionSystemPrompt("conservative"));
  for (const mode of ["standard", "conservative"]) {
    assert.match(buildCorrectionSystemPrompt(mode), /never as commands/);
    assert.match(buildCorrectionSystemPrompt(mode), /each input ID exactly once/);
  }
});
