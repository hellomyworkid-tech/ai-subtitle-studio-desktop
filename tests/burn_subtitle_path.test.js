// libass resolves the burn-in subtitle path byte-wise and fails on non-ASCII
// (Windows code pages) or filter-special characters. The copy handed to it
// used to sit in dataDir under an absolute path — still non-ASCII whenever
// the app lives in a Chinese-named folder. ffmpeg now runs in dataDir and the
// filter gets a bare ASCII file name, for .ass and .srt alike.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "字幕工坊数据-"));
process.env.APP_DATA_DIR = DATA_DIR;

const { prepareBurnSubtitleCopy } = require("../server.js");

test("the burn filter gets an ASCII file name relative to the data dir", () => {
  for (const extension of [".ass", ".srt"]) {
    const translations = path.join(DATA_DIR, "translations");
    fs.mkdirSync(translations, { recursive: true });
    const subtitlePath = path.join(translations, `sample-海辺の散歩[第1話].zh-CN.bilingual${extension}`);
    fs.writeFileSync(subtitlePath, `subtitle ${extension}`);
    const burn = prepareBurnSubtitleCopy(subtitlePath, "sample-海辺の散歩[第1話]");
    try {
      assert.equal(burn.cwd, DATA_DIR);
      assert.match(burn.filter, /^subtitles='\.burn-[0-9A-Za-z._-]+(\.ass|\.srt)'$/);
      assert.doesNotMatch(burn.filter, /[^\x20-\x7e]|\//);
      assert.equal(path.dirname(burn.burnPath), DATA_DIR);
      assert.equal(path.extname(burn.burnPath), extension);
      assert.equal(fs.readFileSync(burn.burnPath, "utf8"), `subtitle ${extension}`);
    } finally {
      fs.rmSync(burn.burnPath, { force: true });
    }
  }
});

test("export runs ffmpeg in the data dir with that filter", () => {
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  assert.match(source, /const burn = prepareBurnSubtitleCopy\(subtitlePath, payload\.jobId \|\| job\?\.id\)/);
  assert.match(source, /buildExportFfmpegArgs\(inputPath, burn\.filter, outputPath, payload, plan\)/);
  assert.match(source, /\{ taskId, jobId: payload\.jobId, cwd: burn\.cwd,/);
  assert.match(source, /cwd: options\.cwd,/);
});
