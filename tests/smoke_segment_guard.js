// Smoke test: segmentId guards on text-moving repair/merge functions.
// Moves within one ASR source segment stay allowed; moves across different
// segment ids are blocked only when BOTH sides carry segmentId data.
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");

function extractFunction(name) {
  const match = source.match(new RegExp(`^function ${name}\\([\\s\\S]*?^}`, "m"));
  if (!match) {
    throw new Error(`function ${name} not found`);
  }
  return match[0];
}

function extractConst(name) {
  const match = source.match(new RegExp(`^const ${name} = .*?;$`, "m"));
  if (!match) {
    throw new Error(`const ${name} not found`);
  }
  return match[0];
}

const code = [
  extractConst("WORD_SPLIT_REPAIR_MAX_GAP_MS"),
  extractConst("WORD_SPLIT_REPAIR_DRIFT_GAP_MS"),
  extractConst("CJK_COUNTER_AFTER_DIGITS_RE"),
  extractConst("KANA_SENTENCE_GLUE_RE"),
  extractFunction("trailingIdeographRun"),
  extractFunction("leadingIdeographRun"),
  extractFunction("hasCompactSubtitleScript"),
  extractFunction("hasKoreanSubtitleScript"),
  extractFunction("hasTerminalSubtitlePunctuation"),
  extractFunction("hasLikelyCompactSentenceEnding"),
  extractFunction("stripCompactTerminalPunctuation"),
  extractFunction("compactTextLength"),
  extractFunction("shouldJoinWithoutSpace"),
  extractFunction("shouldJoinKoreanTextWithoutSpace"),
  extractFunction("joinSubtitleText"),
  extractFunction("parseSrtTime"),
  extractFunction("formatSrtTime"),
  extractFunction("clampNumber"),
  extractFunction("getSubtitleBoundarySegmentId"),
  extractFunction("canCrossSubtitleSegmentBoundary"),
  extractFunction("getCrossSegmentWordSplitMove"),
  extractFunction("repairCrossSegmentWordSplits"),
  extractFunction("mergeTinyXxlFragments"),
  "module.exports = { canCrossSubtitleSegmentBoundary, repairCrossSegmentWordSplits, mergeTinyXxlFragments };"
].join("\n\n");

const wrapper = { exports: {} };
new Function("module", "require", code)(wrapper, require);
const api = wrapper.exports;

let failed = 0;
function check(ok, label, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}` + (ok ? "" : `  -> ${detail}`));
  if (!ok) failed += 1;
}

// --- canCrossSubtitleSegmentBoundary ---------------------------------------
check(api.canCrossSubtitleSegmentBoundary({}, {}) === true, "[guard] no data anywhere -> allowed");
check(
  api.canCrossSubtitleSegmentBoundary(
    { words: [{ text: "あ", segmentId: 18 }] },
    { words: [{ text: "い", segmentId: 18 }] }
  ) === true,
  "[guard] same segmentId -> allowed"
);
check(
  api.canCrossSubtitleSegmentBoundary(
    { words: [{ text: "あ", segmentId: 18 }] },
    { words: [{ text: "い", segmentId: 19 }] }
  ) === false,
  "[guard] different segmentId -> blocked"
);
check(
  api.canCrossSubtitleSegmentBoundary({ words: [{ text: "あ", segmentId: 18 }] }, { words: [{ text: "い" }] }) === true,
  "[guard] one side without data -> allowed"
);
check(api.canCrossSubtitleSegmentBoundary({ segmentId: 7 }, { segmentId: 8 }) === false, "[guard] cue-level segmentId respected");

// --- repairCrossSegmentWordSplits -------------------------------------------
// 未|決 split (2026-06-10 regression) with boundary words tagged.
const splitLeft = {
  start: "00:01:03,220", end: "00:01:08,980",
  sourceText: "本日、申立人を委員長に選出する未",
  words: [{ text: "選出する未", segmentId: 17 }]
};
const splitRight = {
  start: "00:01:08,980", end: "00:01:12,780",
  sourceText: "決交流期間のうち30日を合計に参入する",
  words: [{ text: "決交流", segmentId: 17 }]
};
{
  const result = api.repairCrossSegmentWordSplits([splitLeft, splitRight]);
  check(
    result[0].sourceText.endsWith("選出する") && result[1].sourceText.startsWith("未決"),
    "[guard] same segmentId: 未|決 repair still moves",
    JSON.stringify(result.map((s) => s.sourceText))
  );
}
{
  const cross = api.repairCrossSegmentWordSplits([
    splitLeft,
    { ...splitRight, words: [{ text: "決交流", segmentId: 18 }] }
  ]);
  check(
    cross[0].sourceText.endsWith("選出する未") && cross[1].sourceText.startsWith("決交流"),
    "[guard] different segmentId: 未|決 repair blocked",
    JSON.stringify(cross.map((s) => s.sourceText))
  );
}
{
  const noData = api.repairCrossSegmentWordSplits([
    { start: splitLeft.start, end: splitLeft.end, sourceText: splitLeft.sourceText },
    { start: splitRight.start, end: splitRight.end, sourceText: splitRight.sourceText }
  ]);
  check(
    noData[0].sourceText.endsWith("選出する") && noData[1].sourceText.startsWith("未決"),
    "[guard] no segmentId data: legacy behaviour unchanged",
    JSON.stringify(noData.map((s) => s.sourceText))
  );
}

// --- mergeTinyXxlFragments ---------------------------------------------------
const xxlLeft = { start: "00:00:54,910", end: "00:00:56,700", sourceText: "何時間でも何" };
const xxlRight = { start: "00:00:56,700", end: "00:01:01,820", sourceText: "日でも星を探し続けるよ！" };
{
  const merged = api.mergeTinyXxlFragments([
    { ...xxlLeft, words: [{ text: "何時間でも何", segmentId: 5 }] },
    { ...xxlRight, words: [{ text: "日でも星を探し続けるよ！", segmentId: 5 }] }
  ]);
  check(merged.length === 1 && merged[0].sourceText.startsWith("何時間でも何日でも"), "[guard] same segmentId: tiny shard still merges");
}
{
  const kept = api.mergeTinyXxlFragments([
    { ...xxlLeft, words: [{ text: "何時間でも何", segmentId: 5 }] },
    { ...xxlRight, words: [{ text: "日でも星を探し続けるよ！", segmentId: 6 }] }
  ]);
  check(kept.length === 2, "[guard] different segmentId: tiny shard merge blocked");
}
{
  const merged = api.mergeTinyXxlFragments([xxlLeft, xxlRight]);
  check(merged.length === 1, "[guard] no segmentId data: legacy merge unchanged");
}

process.exitCode = failed === 0 ? 0 : 1;
console.log(failed === 0 ? "\nALL PASS" : `\n${failed} FAILURES`);
