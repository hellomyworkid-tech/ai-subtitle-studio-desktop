// Frontend smoke tests for the S4 subtitle-editor fixes in app.js.
// jsdom is not available in this repo, so these tests (a) extract the pure
// virtual-scroll helpers from app.js source and exercise them with stubs,
// and (b) statically assert the edited regions (multiline editing, deferred
// focusout, download-format resets, save-consistency check).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");

// Extract the self-contained helper block: constants, state, and the height
// estimation / visible-range functions (no DOM access inside).
function loadVirtualScrollHelpers() {
  const startMarker = "const SUBTITLE_VIRTUAL_THRESHOLD = 400;";
  const endMarker = "function initialSubtitleWindowSize() {";
  const start = APP_SOURCE.indexOf(startMarker);
  const end = APP_SOURCE.indexOf(endMarker);
  assert.ok(start > 0 && end > start, "virtual-scroll helper block not found in app.js");
  const block = APP_SOURCE.slice(start, end);
  const factory = new Function(
    "subtitleTableWrap",
    "currentSubtitleSegments",
    `${block}
    return {
      subtitleVirtual,
      resetSubtitleVirtualScroll,
      subtitleRowHeight,
      subtitleEstimatedCharsPerLine,
      estimateWrappedLineCount,
      estimateSubtitleRowHeight,
      subtitleSegmentHeight,
      subtitleHeightSum,
      subtitleVisibleRange,
      SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT,
      SUBTITLE_VIRTUAL_LINE_HEIGHT
    };`
  );
  const segments = [];
  const helpers = factory({ clientWidth: 1000 }, segments);
  return { ...helpers, segments };
}

test("estimateWrappedLineCount: empty, ascii weight, CJK wrap, explicit breaks", () => {
  const { estimateWrappedLineCount } = loadVirtualScrollHelpers();
  assert.equal(estimateWrappedLineCount("", 10), 1);
  assert.equal(estimateWrappedLineCount("hello", 10), 1); // 5 * 0.55 = 2.75 units
  assert.equal(estimateWrappedLineCount("a".repeat(19), 10), 2); // 19*0.55 = 10.45 -> 2 lines
  assert.equal(estimateWrappedLineCount("汉".repeat(20), 10), 2);
  assert.equal(estimateWrappedLineCount("汉".repeat(21), 10), 3);
  assert.equal(estimateWrappedLineCount("ab\ncd", 10), 2); // explicit newline
  assert.equal(estimateWrappedLineCount("\n", 10), 2); // trailing break still adds a line
});

test("estimateSubtitleRowHeight: one line = base height, extra lines add line height", () => {
  const h = loadVirtualScrollHelpers();
  h.subtitleVirtual.charsPerLine = 10;
  const base = h.SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT;
  assert.equal(h.estimateSubtitleRowHeight({ sourceText: "短", translatedText: "" }), base);
  const sixLines = h.estimateSubtitleRowHeight({ sourceText: "汉".repeat(60), translatedText: "" });
  assert.equal(sixLines, base + 5 * h.SUBTITLE_VIRTUAL_LINE_HEIGHT);
  // The taller of the two cells drives the row height.
  const translated = h.estimateSubtitleRowHeight({ sourceText: "短", translatedText: "汉".repeat(30) });
  assert.equal(translated, base + 2 * h.SUBTITLE_VIRTUAL_LINE_HEIGHT);
});

test("estimate cache is keyed by text and charsPerLine", () => {
  const h = loadVirtualScrollHelpers();
  h.subtitleVirtual.charsPerLine = 10;
  const segment = { sourceText: "汉".repeat(60), translatedText: "" };
  const first = h.estimateSubtitleRowHeight(segment);
  const second = h.estimateSubtitleRowHeight(segment);
  assert.equal(first, second);
  assert.equal(segment._est, first);
  segment.sourceText = "短";
  assert.equal(h.estimateSubtitleRowHeight(segment), h.SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT);
});

test("measured _h wins over the text estimate", () => {
  const h = loadVirtualScrollHelpers();
  h.subtitleVirtual.charsPerLine = 10;
  h.segments.push({ sourceText: "短", translatedText: "", _h: 100 });
  assert.equal(h.subtitleSegmentHeight(0), 100);
  h.segments.push({ sourceText: "汉".repeat(60), translatedText: "" });
  assert.equal(h.subtitleSegmentHeight(1), h.SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT + 5 * h.SUBTITLE_VIRTUAL_LINE_HEIGHT);
  assert.equal(h.subtitleSegmentHeight(99), h.SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT); // out of range -> base
});

test("subtitleVisibleRange maps offsets with mixed row heights", () => {
  const h = loadVirtualScrollHelpers();
  for (const height of [40, 80, 40, 40, 40]) {
    h.segments.push({ sourceText: "x", translatedText: "", _h: height });
  }
  assert.deepEqual(h.subtitleVisibleRange(0, 100), [0, 2]); // rows 0(40)+1(80) cover 0..100
  assert.deepEqual(h.subtitleVisibleRange(45, 100), [1, 3]); // scrolled into the tall row
  assert.deepEqual(h.subtitleVisibleRange(0, 40), [0, 1]); // exact fit still shows row 0
});

test("subtitleVisibleRange reaches the bottom for any scroll offset", () => {
  const h = loadVirtualScrollHelpers();
  for (let i = 0; i < 1000; i += 1) {
    h.segments.push({ sourceText: "x", translatedText: "", _h: 40 });
  }
  const totalHeight = h.subtitleHeightSum(0, 1000);
  assert.equal(totalHeight, 40000);
  assert.deepEqual(h.subtitleVisibleRange(totalHeight - 400, 400), [990, 1000]);
  // Overscroll (estimates shrank) still clamps to the last row, never beyond.
  assert.deepEqual(h.subtitleVisibleRange(totalHeight + 5000, 400), [999, 1000]);
  // First-visible index is monotonic in the scroll offset.
  let previous = -1;
  for (let offset = 0; offset <= totalHeight; offset += 137) {
    const [first] = h.subtitleVisibleRange(offset, 400);
    assert.ok(first >= previous, `first visible went backwards at offset ${offset}`);
    previous = first;
  }
});

test("spacer sums: measured rows exact, unmeasured long rows estimated taller", () => {
  const h = loadVirtualScrollHelpers();
  h.subtitleVirtual.charsPerLine = 10;
  const base = h.SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT;
  h.segments.push(
    { sourceText: "短", translatedText: "" },
    { sourceText: "汉".repeat(60), translatedText: "" },
    { sourceText: "短", translatedText: "" }
  );
  const sum = h.subtitleHeightSum(0, 3);
  assert.equal(sum, base + (base + 5 * h.SUBTITLE_VIRTUAL_LINE_HEIGHT) + base);
  assert.ok(sum > 3 * base, "long wrapped row must make the spacer taller than 3 single rows");
});

// ---------------------------------------------------------------------------
// Static assertions on the edited regions (no DOM available).
// ---------------------------------------------------------------------------

test("static: editable cells read innerText and paste plain text", () => {
  assert.match(APP_SOURCE, /onInput\(editor\.innerText\.trim\(\)\)/);
  assert.match(APP_SOURCE, /addEventListener\("paste", \(event\) => \{\s*event\.preventDefault\(\);/);
  assert.match(APP_SOURCE, /document\.execCommand\("insertText", false, text\)/);
});

test("static: focusout re-sync is deferred one frame and skips in-table focus", () => {
  const focusout = APP_SOURCE.indexOf('addEventListener("focusout"');
  assert.ok(focusout > 0);
  const block = APP_SOURCE.slice(focusout, focusout + 700);
  assert.match(block, /requestAnimationFrame/);
  assert.match(block, /isContentEditable && subtitleRows\.contains\(activeElement\)/);
});

test("static: download-format pick resets in showBatchItem and restoreJob too", () => {
  const resets = APP_SOURCE.split("\n").filter((line) => line.trim() === "subtitleDownloadUserPicked = false;").length;
  assert.equal(resets, 3, "loadSubtitles + showBatchItem + restoreJob should each reset the pick");
  assert.match(APP_SOURCE, /if \(batchSelectedIndex !== index\) \{\s*subtitleDownloadUserPicked = false;/);
  assert.match(APP_SOURCE, /currentJobId = job\.id;[\s\S]{0,260}subtitleDownloadUserPicked = false;/);
});

test("static: save consistency compares accepted count and reloads server version", () => {
  assert.match(APP_SOURCE, /Number\.isFinite\(result\.saved\) \? result\.saved : result\.count/);
  assert.match(APP_SOURCE, /acceptedCount < currentSubtitleSegments\.length/);
  assert.match(APP_SOURCE, /await reloadSavedSubtitleSegments\(result\);/);
  // The warning text is stored escaped (app.js convention): 条未被服务端接受
  assert.ok(
    APP_SOURCE.includes("\\u6761\\u672a\\u88ab\\u670d\\u52a1\\u7aef\\u63a5\\u53d7"),
    "escaped warning text missing"
  );
});

test("static: virtual scroll uses per-segment heights for spacers and caching", () => {
  assert.match(APP_SOURCE, /createSubtitleSpacer\(subtitleHeightSum\(0, start\)\)/);
  assert.match(APP_SOURCE, /createSubtitleSpacer\(subtitleHeightSum\(end, total\)\)/);
  assert.match(APP_SOURCE, /function measureSubtitleWindowRows\(start\)/);
  assert.match(APP_SOURCE, /function cacheSubtitleRowHeight\(index, row\)/);
  assert.match(APP_SOURCE, /segment\._h = height;/);
  assert.match(APP_SOURCE, /subtitleVirtual\.spacersStale = true;/);
});

test("filtered virtual heights use source indices and resetting restores the full list", () => {
  const h = loadVirtualScrollHelpers();
  for (const height of [20,60,20,100]) h.segments.push({_h:height});
  h.subtitleVirtual.indices = [1,3];
  assert.equal(h.subtitleHeightSum(0,2),160);
  assert.deepEqual(h.subtitleVisibleRange(60,80),[1,2]);
  h.resetSubtitleVirtualScroll();
  assert.equal(h.subtitleHeightSum(0,2),80);
});
