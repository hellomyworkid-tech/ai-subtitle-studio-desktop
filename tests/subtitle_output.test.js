// Deliverable subtitle output (SRT/ASS/VTT) rendering rules.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-output-test-"));

const { toAss, normalizeSubtitleStyle } = require("../server.js");

const SEGMENTS = [{ start: "00:00:01,000", end: "00:00:02,500", sourceText: "テストです。", translatedText: "这是测试。" }];

// ---------------------------------------------------------------------------
// Subtitle style survives repeated normalization
// ---------------------------------------------------------------------------

test("normalizeSubtitleStyle is idempotent", () => {
  for (const raw of [
    {},
    { sourceColor: "#ff0000", translatedColor: "#00ff00", fontSize: 50, assStyleMode: "dual", videoSize: { width: 1280, height: 720 } },
    { fontName: "PingFang SC", marginV: 40, outline: 3 }
  ]) {
    const once = normalizeSubtitleStyle(raw);
    assert.deepEqual(normalizeSubtitleStyle(once), once);
  }
});

test("toAss keeps custom colors and resolution of an already-normalized style", () => {
  // The translate/save/save-as/refresh handlers pass the normalized style to
  // toAss, which normalizes again: colors used to reset to white/yellow and
  // PlayRes to 1920x1080 in every downloaded or saved ASS file.
  const style = normalizeSubtitleStyle({
    sourceColor: "#ff0000",
    translatedColor: "#00ff00",
    videoSize: { width: 1280, height: 720 }
  });
  const ass = toAss(SEGMENTS, "bilingual", style);
  assert.match(ass, /PlayResX: 1280/);
  assert.match(ass, /PlayResY: 720/);
  assert.ok(ass.includes("&H000000FF"), "source color (red) missing");
  assert.ok(ass.includes("&H0000FF00"), "translated color (green) missing");
  // An explicit videoSize still wins over the carried-over resolution.
  assert.match(toAss(SEGMENTS, "bilingual", { ...style, videoSize: { width: 3840, height: 2160 } }), /PlayResX: 3840/);
});

test("app.js: restoring a job's normalized style keeps the custom colors", () => {
  // Jobs store the server-normalized style (ASS colors); the frontend used to
  // read only #rrggbb fields and reset the pickers to white/yellow.
  const appSource = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const match = appSource.match(/function subtitleStyleColorToHex\([\s\S]*?\r?\n}\r?\n/);
  assert.ok(match, "subtitleStyleColorToHex not found in app.js");
  const subtitleStyleColorToHex = new Function(`${match[0]}; return subtitleStyleColorToHex;`)();
  const style = normalizeSubtitleStyle({ sourceColor: "#ff8800", translatedColor: "#00ccff" });
  assert.equal(subtitleStyleColorToHex(style.sourceColor, style.primaryColor, "#ffffff"), "#ff8800");
  assert.equal(subtitleStyleColorToHex(style.translatedColor, style.secondaryColor, "#ffff00"), "#00ccff");
  assert.equal(subtitleStyleColorToHex("#ABCDEF", "&H000000FF", "#ffffff"), "#abcdef", "client hex wins");
  assert.equal(subtitleStyleColorToHex("", "", "#ffff00"), "#ffff00");
  const apply = appSource.match(/function applySubtitleStyleSettings\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(apply, /subtitleStyleColorToHex\(normalized\.sourceColor, normalized\.primaryColor/);
  assert.match(apply, /subtitleStyleColorToHex\(normalized\.translatedColor, normalized\.secondaryColor/);
});

// ---------------------------------------------------------------------------
// P1-4: display timing of deliverable subtitles
// ---------------------------------------------------------------------------

const { tidySubtitleDisplayTiming, getDisplaySubtitleSegments, refreshDeliverableSubtitle, parseSrtTime } = require("../server.js");

const cueAt = (startMs, endMs, translatedText = "好的。", extra = {}) => ({
  start: new Date(startMs).toISOString().slice(11, 23).replace(".", ","),
  end: new Date(endMs).toISOString().slice(11, 23).replace(".", ","),
  sourceText: "はい。",
  translatedText,
  ...extra
});
const ends = (segments) => segments.map((segment) => parseSrtTime(segment.end));

test("display timing: short cues are extended into the following silence, never past the next cue", () => {
  const tidied = tidySubtitleDisplayTiming([
    cueAt(1000, 1120),           // 0.12s, 3s of silence follows -> 5/6s
    cueAt(4000, 4300),           // 0.3s, next cue 200ms later -> ends at the next start
    cueAt(4500, 6000),           // long enough, followed by a 40ms flicker gap -> closed
    cueAt(6040, 8000),           // 200ms gap after it is left alone
    cueAt(8200, 9500)
  ]);
  assert.deepEqual(ends(tidied), [1833, 4500, 6040, 8000, 9500]);
  // Starts and text never change.
  assert.deepEqual(tidied.map((segment) => segment.start), [cueAt(1000, 0).start, cueAt(4000, 0).start, cueAt(4500, 0).start, cueAt(6040, 0).start, cueAt(8200, 0).start]);
  assert.ok(tidied.every((segment) => segment.translatedText === "好的。" && segment.sourceText === "はい。"));
});

test("display timing: reading time for long lines, capped at +1s; overlaps and long cues untouched", () => {
  const english = "This is a fairly long English subtitle line that needs time to read.";
  const [readable] = tidySubtitleDisplayTiming([cueAt(0, 2000, english)]);
  assert.equal(parseSrtTime(readable.end), 3000, "reading time capped at +1s");
  const overlapping = [cueAt(0, 600), cueAt(500, 3000)];
  assert.deepEqual(ends(tidySubtitleDisplayTiming(overlapping)), [600, 3000], "an existing overlap is left alone");
  const normal = [cueAt(0, 1500, "好的"), cueAt(5000, 6500, "好的")];
  assert.strictEqual(tidySubtitleDisplayTiming(normal)[0], normal[0], "unchanged cues keep their object");
});

test("display timing: idempotent, time-ordered, numeric seconds preserved, switchable", () => {
  const segments = [cueAt(4000, 4100), cueAt(1000, 1100), cueAt(1500, 2500)];
  const once = tidySubtitleDisplayTiming(segments);
  assert.deepEqual(tidySubtitleDisplayTiming(once), once);
  assert.deepEqual(ends(once), [4833, 1500, 2500], "bounded by the next cue in time, not array order");
  const numeric = tidySubtitleDisplayTiming([{ start: 1, end: 1.1, translatedText: "好" }]);
  assert.equal(numeric[0].end, 1.833);
  assert.strictEqual(getDisplaySubtitleSegments(segments, { displayTiming: false }), segments);
  assert.deepEqual(getDisplaySubtitleSegments(segments, {}), once);
});

test("display timing on synthetic observatory cues: only ends move, nothing overlaps, short cues drop", () => {
  const fixture = require("./fixtures/observatory-expected.json")
    .map((segment) => ({ start: segment.start, end: segment.end, sourceText: segment.text }));
  const tidied = tidySubtitleDisplayTiming(fixture);
  const short = (list) => list.filter((segment) => parseSrtTime(segment.end) - parseSrtTime(segment.start) < 833).length;
  tidied.forEach((segment, index) => {
    assert.equal(segment.start, fixture[index].start);
    assert.equal(segment.sourceText, fixture[index].sourceText);
    assert.ok(parseSrtTime(segment.end) >= parseSrtTime(fixture[index].end), `cue ${index} shortened`);
    if (index + 1 < tidied.length && parseSrtTime(fixture[index].end) <= parseSrtTime(fixture[index + 1].start)) {
      assert.ok(parseSrtTime(segment.end) <= parseSrtTime(tidied[index + 1].start), `cue ${index} now overlaps the next`);
    }
  });
  assert.ok(short(tidied) < short(fixture) / 2, `short cues ${short(fixture)} -> ${short(tidied)}`);
});

test("refreshDeliverableSubtitle re-renders SRT/VTT/ASS from the JSON per the display-timing switch", () => {
  const dir = path.join(process.env.APP_DATA_DIR, "translations");
  fs.mkdirSync(dir, { recursive: true });
  const segments = [cueAt(1000, 1120, "好的。"), cueAt(5000, 6000, "走吧。")];
  fs.writeFileSync(path.join(dir, "ep.zh-CN.json"), JSON.stringify(segments));
  for (const name of ["ep.zh-CN.srt", "ep.zh-CN.bilingual.vtt", "ep.zh-CN.bilingual.ass"]) {
    const file = path.join(dir, name);
    fs.writeFileSync(file, "stale");
    refreshDeliverableSubtitle(file, { displayTiming: true });
    assert.match(fs.readFileSync(file, "utf8"), /0:00:01[.,]83/, `${name} not tidied`);
    refreshDeliverableSubtitle(file, { displayTiming: false });
    assert.match(fs.readFileSync(file, "utf8"), /0:00:01[.,]1[02]/, `${name} not raw when switched off`);
  }
  // A transcript has no sibling translation JSON and is left untouched.
  const transcript = path.join(dir, "ep.corrected.srt");
  fs.writeFileSync(transcript, "as recognized");
  refreshDeliverableSubtitle(transcript, { displayTiming: true });
  assert.equal(fs.readFileSync(transcript, "utf8"), "as recognized");
});

test("end-of-video cap applies to every deliverable including refresh, without modifying the editable cues", () => {
  const dir = path.join(process.env.APP_DATA_DIR, "translations");
  fs.mkdirSync(dir, {recursive:true});
  const job = { transcriptJsonPath:path.join(dir, "duration.segments.json") };
  fs.writeFileSync(job.transcriptJsonPath, JSON.stringify({duration:641.8}));
  const input = [cueAt(641440,641600)];
  const base = path.join(dir, "cap.zh-CN");
  fs.writeFileSync(base + ".json", JSON.stringify(input));
  for (const mode of ["",".bilingual"]) {
    for (const ext of [".srt",".ass",".vtt"]) {
      const file = base + mode + ext;
      refreshDeliverableSubtitle(file, {}, job);
      assert.match(fs.readFileSync(file,"utf8"), /0:10:41[.,]80/);
    }
  }
  assert.deepEqual(JSON.parse(fs.readFileSync(base+".json","utf8")),input);
  assert.deepEqual(ends(getDisplaySubtitleSegments(input, {}, 641800)), [641800]);
  assert.deepEqual(ends(input), [641600]);
  assert.deepEqual(ends(getDisplaySubtitleSegments([cueAt(1000,1900),cueAt(1300,1500)], {displayTiming:false},1300)), [1300]);
  assert.equal(getDisplaySubtitleSegments([{start:1,end:1.1}], {},1200)[0].end,1.2);
});

test("app.js: display-timing switch is sent with the style and deliverable downloads re-render", () => {
  const appSource = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const getStyle = appSource.match(/function getSubtitleStyleSettings\(\)[\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(getStyle, /displayTiming: subtitleDisplayTiming \? subtitleDisplayTiming\.checked : true/);
  assert.match(appSource, /subtitleDisplayTiming\.checked = normalized\.displayTiming !== false/);
  assert.match(appSource, /if \(meta\.kind === "source-srt"\) \{/);
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html, /<input id="subtitleDisplayTiming" type="checkbox" checked \/>/);
});
