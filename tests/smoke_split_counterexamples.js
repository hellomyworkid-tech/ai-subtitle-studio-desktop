// Counterexample suite for the cross-segment word-split repair, extracted
// from server.js the same way as smoke_word_split_repair.js.
//
// The repair is a two-layer design:
//   1. getCrossSegmentWordSplitMove(left, right) — pure text heuristic that
//      proposes a move (candidate generator, no timing).
//   2. repairCrossSegmentWordSplits(segments) — timing gate: terminal
//      punctuation, gap > WORD_SPLIT_REPAIR_MAX_GAP_MS (600ms), gap >
//      WORD_SPLIT_REPAIR_DRIFT_GAP_MS (2600ms), or >80ms overlap all veto.
// This file attacks both layers: independent words with a clear pause must
// not be merged, particles must not hitch onto the next cue, completed
// sentences must not be split — plus positive controls proving the timing
// gate does not break the genuine repairs.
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
  "module.exports = { getCrossSegmentWordSplitMove, repairCrossSegmentWordSplits };"
].join("\n\n");

const wrapper = { exports: {} };
new Function("module", "require", code)(wrapper, require);
const { getCrossSegmentWordSplitMove, repairCrossSegmentWordSplits } = wrapper.exports;

let failed = 0;
function report(ok, label, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}` + (ok ? "" : `  -> ${detail}`));
  if (!ok) failed += 1;
}

// --- Layer 1: text heuristic must return null ------------------------------
// Independent words / particles / completed sentences with no split shape.
const textNegatives = [
  // [left, right, label]
  ["今日は", "学校に行った", "independent words 今日/学校 (kana tail, no split shape)"],
  ["今日は学校に行きました", "明日は休みです", "two complete utterances, no punctuation"],
  ["你是老师", "您是学生", "Chinese 您 independent pronoun (whole-line ideograph run > 2)"],
  ["他把座位让给了老人", "是出于礼貌", "Chinese 是 judgment verb, not a split head"],
  ["私は学生です", "が、先生ではありません", "particle が must not hitch onto the next cue"],
  ["彼は来る", "かどうか分からない", "question particle か must not hitch onto the next cue"],
  ["急いでいる", "ので間に合った", "conjunctive ので must not hitch onto the next cue"],
  ["それは間違いでは", "ありません", "R4 glue では must not be stolen from …ではありません"],
  ["これで終わりです。", "次に行きましょう", "completed sentence (terminal punct) must not split"],
  ["山田さんは", "山下さんと話した", "person name 山下 at cue start stays (R3 needs punct after lead)"],
  ["全部で100", "です", "trailing digits without a counter stay put"],
  ["明日は学校", "ですから休み", "kana-led right side is not an ideograph continuation"],
  ["もうダメな", "次に行こう", "sentence-final ダメな is a complete utterance, not an attributive fragment"],
  ["みんな", "行きましょう", "みんな is a pronoun (んな), not a na-adjective fragment"],
  ["あと少し", "もう一息だ", "少し before the adverb もう is a legal phrase end"]
];
for (const [left, right, label] of textNegatives) {
  const move = getCrossSegmentWordSplitMove(left, right);
  report(!move, `[text-negative] ${label}`, `got ${JSON.stringify(move)}`);
}

// --- Layer 2: the timing gate vetoes candidates -----------------------------
// Same text shapes that DO produce a candidate move, but with a real pause,
// a completed left sentence, or an overlap — the repair must leave both cues
// byte-identical.
function srt(ms) {
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor((ms % 3600000) / 60000);
  const seconds = Math.floor((ms % 60000) / 1000);
  const millis = ms % 1000;
  const pad = (value, length = 2) => String(value).padStart(length, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)},${pad(millis, 3)}`;
}

function repairPair(leftText, rightText, gapMs) {
  const left = { start: srt(60000), end: srt(64000), sourceText: leftText };
  const right = { start: srt(64000 + gapMs), end: srt(68000 + gapMs), sourceText: rightText };
  return repairCrossSegmentWordSplits([left, right]);
}

const timingNegatives = [
  // [left, right, gapMs, label]
  ["本日、申立人を委員長に選出する未", "決交流期間のうち30日を合計に参入する", 1000, "未|決 candidate blocked by a 1.0s pause (>600ms)"],
  ["かいい彼は見た目は60", "代だがデザインの教室に通った", 800, "60|代 digit+counter candidate blocked by 800ms pause"],
  ["心配はない。午後は広報企画担", "当、特に自然観察のスペシャリストになって", 800, "担|当 reverse candidate blocked by 800ms pause"],
  ["駅前の喫茶店", "本を読んだ", 900, "complete word 喫茶店 protected by pause (R2b 店|本 vetoed)"],
  ["引き緒せた腹肺筋、細い弓の弦の張", "り具合は、舞台の袖からでも十分確認できる。", 3000, "張|り stem candidate blocked beyond the 2.6s drift limit"],
  ["本日、申立人を委員長に選出する未", "決交流期間のうち30日を合計に参入する", -200, "cues overlapping by 200ms are not a split"],
  ["私は朝まで観測します。", "あなたも望遠鏡を忘れないでください", 100, "terminal punctuation on the left vetoes any move"]
];
for (const [left, right, gapMs, label] of timingNegatives) {
  const repaired = repairPair(left, right, gapMs);
  const unchanged =
    repaired.length === 2 &&
    repaired[0].sourceText === left &&
    repaired[1].sourceText === right;
  report(unchanged, `[timing-negative] ${label}`, JSON.stringify(repaired.map((segment) => segment.sourceText)));
}

// --- Positive controls: the gate must not break genuine repairs ------------
const timingPositives = [
  // [left, right, gapMs, expectedLeft, expectedRight, label]
  ["本日、申立人を委員長に選出する未", "決交流期間のうち30日を合計に参入する", 0,
    "本日、申立人を委員長に選出する", "未決交流期間のうち30日を合計に参入する", "未|決 still repaired at gap 0"],
  ["かいい彼は見た目は60", "代だがデザインの教室に通った", 150,
    "かいい彼は見た目は", "60代だがデザインの教室に通った", "60|代 still repaired at 150ms"],
  ["写真を撮って差し", "上げたらどうでしょうか?", 2200,
    "写真を撮って", "差し上げたらどうでしょうか?", "差し|上げ renyokei still bridged inside the 2.6s drift window"],
  ["彼女は綺麗", "な人だ", 100,
    "彼女は", "綺麗な人だ", "綺麗|な na-adjective split still repaired at 100ms"],
  ["彼は3", "年前に来た", 0,
    "彼は", "3年前に来た", "3|年 digit+counter still repaired at gap 0"],
  ["デザインの教室に通っており、しか", "もノートの力の入り具合から", 0,
    "デザインの教室に通っており、", "しかもノートの力の入り具合から", "しか|も conjunction fragment rejoined at gap 0"],
  ["細い弓の弦の張り具合は、舞台の袖からでも十分確認できる。貧弱な", "私よりもはるかに複雑な曲を弾きこなしている", 0,
    "細い弓の弦の張り具合は、舞台の袖からでも十分確認できる。", "貧弱な私よりもはるかに複雑な曲を弾きこなしている", "貧弱な|私 na-adjective rejoined at gap 0"],
  ["私よりもはるかに複雑な曲を弾きこなしているでもそんな", "ことは…", 0,
    "私よりもはるかに複雑な曲を弾きこなしている", "でもそんなことは…", "そんな|こと rentaishi rejoined, trailing でも follows at gap 0"],
  ["お茶でもその", "後で飲んだ", 0,
    "お茶でも", "その後で飲んだ", "incomplete clause head keeps でも, only the rentaishi moves"]
];
for (const [left, right, gapMs, expectedLeft, expectedRight, label] of timingPositives) {
  const repaired = repairPair(left, right, gapMs);
  const ok =
    repaired.length === 2 &&
    repaired[0].sourceText === expectedLeft &&
    repaired[1].sourceText === expectedRight;
  report(ok, `[timing-positive] ${label}`, JSON.stringify(repaired.map((segment) => segment.sourceText)));
}

process.exitCode = failed === 0 ? 0 : 1;
console.log(failed === 0 ? "\nALL PASS" : `\n${failed} FAILURES`);
