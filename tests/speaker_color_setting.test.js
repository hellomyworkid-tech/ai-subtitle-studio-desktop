// 字幕样式「说话人颜色」: with diarization every cue carries a speaker, and
// the per-speaker color used to override both lines of a bilingual cue, so
// the user's 译文颜色 / 原文颜色 never showed. Now a setting:
//   both (default, unchanged) | translated (translation line only) | off.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-speaker-colors-test-"));

const { toAss, sanitizeAppSettings } = require("../server.js");

const SPEAKER_TAG = "{\\c&H5B8FF9&}";
const segments = [
  { id: 1, start: "00:00:01,000", end: "00:00:02,000", sourceText: "留守でございます。", translatedText: "他不在。", speaker: 0 }
];

function dialogue(ass) {
  return ass.split("\n").filter((line) => line.startsWith("Dialogue:"));
}

function parts(line) {
  // Inline bilingual: translation \N source.
  return line.slice(line.indexOf(",,") + 2).split("\\N");
}

test("default (both): unchanged — the speaker color on both lines", () => {
  for (const style of [{}, { speakerColors: "both" }, { speakerColors: "nonsense" }]) {
    const [translation, source] = parts(dialogue(toAss(segments, "bilingual", style))[0]);
    assert.ok(translation.includes(SPEAKER_TAG) && source.includes(SPEAKER_TAG));
  }
});

test("translated: only the translation line takes the speaker color", () => {
  const [translation, source] = parts(dialogue(toAss(segments, "bilingual", { speakerColors: "translated" }))[0]);
  assert.ok(translation.includes(SPEAKER_TAG));
  assert.ok(!source.includes(SPEAKER_TAG), source);
  // Dual-style output: the Default (translation) event only.
  const dual = dialogue(toAss(segments, "bilingual", { speakerColors: "translated", assStyleMode: "dual" }));
  assert.ok(dual.find((line) => line.includes(",Default,")).includes(SPEAKER_TAG));
  assert.ok(!dual.find((line) => line.includes(",Secondary,")).includes(SPEAKER_TAG));
  // Translation-only output keeps it.
  assert.ok(dialogue(toAss(segments, "translated", { speakerColors: "translated" }))[0].includes(SPEAKER_TAG));
});

test("off: no speaker colors anywhere, music styling still applies", () => {
  const music = [{ ...segments[0], sourceText: "♪歌♪", translatedText: "♪歌♪", music: true }];
  for (const mode of ["bilingual", "translated"]) {
    const lines = dialogue(toAss([...segments, ...music], mode, { speakerColors: "off" }));
    assert.ok(lines.every((line) => !line.includes(SPEAKER_TAG)), lines.join("\n"));
    assert.ok(lines[1].includes("{\\i1}"));
  }
});

test("the setting is saved with the app settings", () => {
  assert.equal(sanitizeAppSettings({ subtitleStyle: { speakerColors: "off" } }).subtitleStyle.speakerColors, "off");
  assert.equal(sanitizeAppSettings({ subtitleStyle: { speakerColors: "translated" } }).subtitleStyle.speakerColors, "translated");
  assert.equal(sanitizeAppSettings({ subtitleStyle: {} }).subtitleStyle.speakerColors, "both");
});

test("settings page: the select is read, restored and saved on change", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  assert.match(html, /<select id="subtitleSpeakerColors">[\s\S]*?value="both" selected[\s\S]*?value="translated"[\s\S]*?value="off"/);
  assert.match(app, /speakerColors: normalizeSpeakerColors\(subtitleSpeakerColors\?\.value\)/);
  assert.match(app, /subtitleSpeakerColors\.value = normalizeSpeakerColors\(normalized\.speakerColors\)/);
  assert.match(app, /subtitleTranslatedColor,\n  subtitleSpeakerColors,\n  subtitleDisplayTiming/);
});
