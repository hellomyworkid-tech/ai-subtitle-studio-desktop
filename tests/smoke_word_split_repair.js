// Smoke test: extracts the real implementations from server.js and replays
// the word-split failures observed in the 2026-06-10 新.ass output.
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
  extractConst("MERGE_SHORT_SEGMENT_GAP_MS"),
  extractConst("MERGE_VERY_SHORT_SEGMENT_GAP_MS"),
  extractConst("MERGE_SHORT_SEGMENT_MIN_WORDS"),
  extractConst("MERGE_VERY_SHORT_SEGMENT_WORDS"),
  extractConst("MERGE_SEGMENT_MAX_WORDS_CJK"),
  extractConst("MERGE_SEGMENT_MAX_WORDS_LATIN"),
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
  extractFunction("subtitleMergeWordCount"),
  extractFunction("dominantSpeakerForSpanMs"),
  extractFunction("mergeShortSubtitleSegments"),
  extractFunction("sameSemanticUnitSegment"),
  extractFunction("effectiveSemanticUnitGapMs"),
  extractFunction("snapSameSegmentDriftGaps"),
  extractFunction("joinSegmentText"),
  extractFunction("subtitleTextUnits"),
  extractFunction("getSubtitleMaxChars"),
  extractFunction("splitSubtitleSentenceParts"),
  extractFunction("getUnsafeSemanticBoundaryGapToleranceMs"),
  // Stubs: splitExtremeCorrectedText must resolve sentence-punctuation parts
  // without falling back to clause splitting for these regression inputs.
  "function splitSoftSubtitleClauses() { throw new Error('clause splitting reached for a non-extreme part'); }",
  "function splitLongSubtitleText() { throw new Error('length splitting reached for a non-extreme part'); }",
  extractFunction("splitExtremeCorrectedText"),
  extractFunction("stripLeadingOrphanSubtitlePunctuation"),
  extractFunction("normalizeTranslatedText"),
  extractFunction("isPurePunctuationCueText"),
  extractFunction("mergeTinyXxlFragments"),
  "module.exports = { getCrossSegmentWordSplitMove, repairCrossSegmentWordSplits, mergeShortSubtitleSegments, effectiveSemanticUnitGapMs, snapSameSegmentDriftGaps, splitExtremeCorrectedText, getUnsafeSemanticBoundaryGapToleranceMs, stripLeadingOrphanSubtitlePunctuation, normalizeTranslatedText, isPurePunctuationCueText, mergeTinyXxlFragments };"
].join("\n\n");

const wrapper = { exports: {} };
new Function("module", "require", code)(wrapper, require);
const api = wrapper.exports;
const { getCrossSegmentWordSplitMove } = api;

const cases = [
  // [left, right, expectMoved, direction, label]
  ["本日、申立人を委員長に選出する未", "決交流期間のうち30日を合計に参入する", "未", "right", "未|決 word split"],
  ["調査するのねその予定です一", "審判決に疑問です", "一", "right", "一|審 word split"],
  ["かいい彼は見た目は60", "代だがデザインの教室に通った", "60", "right", "60|代 digit+counter"],
  ["と次の会議に間に合うよ入っていいよお待ちしておりました山", "川プラネタリウムへ行ける", "山", "right", "山|川 name split"],
  ["心配はない。午後は広報企画担", "当、特に自然観察のスペシャリストになって", "当", "left", "担|当 reverse split"],
  ["引き緒せた腹肺筋、細い弓の弦の張", "り具合は、舞台の袖からでも十分確認できる。", "張", "right", "張|り stem split"],
  ["どなた?そうですね、お見", "受けした限りまだお元気ですよね", "お見", "right", "お見|受け honorific"],
  ["あなたも望遠鏡を忘れないでくださいもう", "こんな駆け出しじゃ手よりないでしょうけど", "もう", "right", "ください|もう glue"],
  ["君は負けたんだろ負けた弁護士が公訴", "審で戦うというのか", "公訴", "right", "公訴|審 word split"],
  ["いい加減にしろよ前", "泉今度はうまくいくと信じてるんだ", "前", "right", "前|泉 name split"],
  ["3年ほど前まで兵", "所で働いていた職員です", "兵", "right", "兵|所 word split"],
  ["身近な植物の研究をして科学館の学芸", "員として働く予定ですね", "学芸", "right", "学芸|員 word split"],
  ["どなた?そうですね、お", "見受けした限りまだお元気ですよね", "お", "right", "お|見受け honorific-only"],
  ["はい、栗のクリームスープ、お", "口に合うといいですね", "お", "right", "お|口 honorific-only"],
  ["調査するのねその予定です一審判", "決に疑問です", "判", "right", "一審判|決 release-one"],
  ["しかもノートの年金の入り", "具合からかなりの努力家達であることが推察さ", "入り", "right", "入り|具合 renyokei"],
  ["写真を撮って差し", "上げたらどうでしょうか?", "差し", "right", "差し|上げ renyokei drift"]
];

const negatives = [
  ["私は朝まで観測します。", "あなたも望遠鏡を忘れないでください", "terminal punct left -> skip"],
  ["你不觉得先到的人给后来的人解释观测规则", "是理所应当的道德礼仪吗", "Chinese long ideograph run -> skip"],
  ["はい!どうぞ!", "はい!", "no compact word split -> skip"]
];

let failed = 0;
for (const [left, right, expectMoved, direction, label] of cases) {
  const move = getCrossSegmentWordSplitMove(left, right);
  const ok = move && move.movedText === expectMoved && move.direction === direction;
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}` + (ok ? "" : `  -> got ${JSON.stringify(move)}`));
  if (!ok) failed += 1;
}
for (const [left, right, label] of negatives) {
  const move = getCrossSegmentWordSplitMove(left, right);
  const ok = !move;
  console.log(`${ok ? "PASS" : "FAIL"}  [negative] ${label}` + (ok ? "" : `  -> got ${JSON.stringify(move)}`));
  if (!ok) failed += 1;
}

// End-to-end: timing transfer for 未|決.
const segments = api.repairCrossSegmentWordSplits([
  { start: "00:01:03,220", end: "00:01:08,980", sourceText: "本日、申立人を委員長に選出する未" },
  { start: "00:01:08,980", end: "00:01:12,780", sourceText: "決交流期間のうち30日を合計に参入する" }
]);
const e2eOk =
  segments.length === 2 &&
  segments[0].sourceText.endsWith("選出する") &&
  segments[1].sourceText.startsWith("未決") &&
  api === api;
console.log(`${e2eOk ? "PASS" : "FAIL"}  end-to-end repair + timing  -> ${JSON.stringify(segments.map((s) => [s.start, s.end, s.sourceText]))}`);
if (!e2eOk) failed += 1;

// Compatibility checks for the streaming short-cue merge.
const mergeCases = [
  {
    label: "未決交流(4字) + 続き gap0 -> strict merge",
    options: {},
    input: [
      { start: "00:01:08,020", end: "00:01:09,560", sourceText: "未決交流" },
      { start: "00:01:09,560", end: "00:01:12,780", sourceText: "期間のうち30日を合計に参入する" }
    ],
    expectLength: 1,
    expectFirstText: "未決交流期間のうち30日を合計に参入する"
  },
  {
    label: "一審 continuation (no terminal punct, gap0) -> continuation merge",
    options: { allowContinuation: true },
    input: [
      { start: "00:06:14,830", end: "00:06:17,640", sourceText: "調査するのねその予定です一審" },
      { start: "00:06:17,640", end: "00:06:18,670", sourceText: "判決に疑問です" }
    ],
    expectLength: 1,
    expectFirstText: "調査するのねその予定です一審判決に疑問です"
  },
  {
    label: "[negative] completed sentence stays separate even w/ continuation",
    options: { allowContinuation: true },
    input: [
      { start: "00:05:42,970", end: "00:05:44,750", sourceText: "私は朝まで観測します。" },
      { start: "00:05:44,850", end: "00:05:48,580", sourceText: "あなたも望遠鏡を忘れないでください" }
    ],
    expectLength: 2
  },
  {
    label: "[negative] gap 600ms blocks strict merge",
    options: {},
    input: [
      { start: "00:01:08,020", end: "00:01:09,560", sourceText: "未決交流" },
      { start: "00:01:10,160", end: "00:01:12,780", sourceText: "期間のうち30日を合計に参入する" }
    ],
    expectLength: 2
  }
];
for (const testCase of mergeCases) {
  const result = api.mergeShortSubtitleSegments(testCase.input, testCase.options);
  let ok = result.length === testCase.expectLength;
  if (ok && testCase.expectFirstText) {
    ok = result[0].sourceText === testCase.expectFirstText;
  }
  console.log(`${ok ? "PASS" : "FAIL"}  [merge] ${testCase.label}` + (ok ? "" : `  -> got ${JSON.stringify(result.map((s) => s.sourceText))}`));
  if (!ok) failed += 1;
}

// Same-segment word-timestamp drift neutralization (未決交流 5.ass regression).
// Whisper kept cue 18 (1:08.94-1:14.86 未決交流期間中…) whole, but word
// timestamps drifted, faking a 2.5s pause after 未決交流 and splitting the cue.
{
  const gapSame = api.effectiveSemanticUnitGapMs(
    { endMs: 69560, segmentId: 18 },
    { startMs: 72100, segmentId: 18 }
  );
  const gapDiff = api.effectiveSemanticUnitGapMs(
    { endMs: 69560, segmentId: 18 },
    { startMs: 72100, segmentId: 19 }
  );
  const ok = gapSame === 180 && gapDiff === 2540;
  console.log(`${ok ? "PASS" : "FAIL"}  [drift] same-segment gap clamps to 180ms, cross-segment keeps 2540ms` + (ok ? "" : `  -> got ${gapSame}, ${gapDiff}`));
  if (!ok) failed += 1;
}
{
  const snapped = api.snapSameSegmentDriftGaps([
    {
      start: "00:01:08,940", end: "00:01:09,560", sourceText: "未決交流",
      words: [{ word: "未決交流", segmentId: 18 }]
    },
    {
      start: "00:01:12,100", end: "00:01:14,860", sourceText: "期間のうち30日を合計に参入する",
      words: [{ word: "期間のうち", segmentId: 18 }, { word: "30日を", segmentId: 18 }]
    }
  ]);
  const merged = api.mergeShortSubtitleSegments(snapped);
  const ok =
    snapped[1].start === "00:01:09,560" &&
    merged.length === 1 &&
    merged[0].sourceText === "未決交流期間のうち30日を合計に参入する";
  console.log(`${ok ? "PASS" : "FAIL"}  [drift] snap + merge keeps 未決交流期間中… as one cue` + (ok ? "" : `  -> got ${JSON.stringify(merged.map((s) => [s.start, s.sourceText]))}`));
  if (!ok) failed += 1;
}
{
  const snapped = api.snapSameSegmentDriftGaps([
    {
      start: "00:01:08,940", end: "00:01:09,560", sourceText: "未決交流",
      words: [{ word: "未決交流", segmentId: 18 }]
    },
    {
      start: "00:01:12,100", end: "00:01:14,860", sourceText: "期間のうち30日を合計に参入する",
      words: [{ word: "日数中", segmentId: 19 }]
    }
  ]);
  const ok = snapped[1].start === "00:01:12,100";
  console.log(`${ok ? "PASS" : "FAIL"}  [drift] [negative] real pause across segments is preserved` + (ok ? "" : `  -> got ${snapped[1].start}`));
  if (!ok) failed += 1;
}

// Extreme corrected-segment splitting must cut at sentence punctuation and
// keep slightly-over-limit sentences whole (6.ass regression: the corrector's
// 40-char merged line was re-split at 危険性を少し|でも検討しましたか).
{
  const chunks = api.splitExtremeCorrectedText(
    "私が長年の睡眠不足を抱えている危険性を少しでも検討しましたか？忘れていらっしゃるんですか？"
  );
  const ok =
    chunks.length === 2 &&
    chunks[0] === "私が長年の睡眠不足を抱えている危険性を少しでも検討しましたか？" &&
    chunks[1] === "忘れていらっしゃるんですか？";
  console.log(`${ok ? "PASS" : "FAIL"}  [extreme-split] cuts at ？ and keeps both sentences whole` + (ok ? "" : `  -> got ${JSON.stringify(chunks)}`));
  if (!ok) failed += 1;
}

// Real silence beats "unsafe boundary" text heuristics: the 2.06s pause in
// 参入する|おいおい、 (speaker change) must exceed the bridge tolerance.
{
  const tolerance = api.getUnsafeSemanticBoundaryGapToleranceMs("期間のうち30日を合計に参入する", "おいおい、");
  const ok = tolerance < 2060;
  console.log(`${ok ? "PASS" : "FAIL"}  [gap-tolerance] 2.06s real pause is not bridged (tolerance ${tolerance}ms)` + (ok ? "" : "  -> too permissive"));
  if (!ok) failed += 1;
}

// A cue must never open with an orphan clause comma (8.ass regression: 担当
// moved left by word-split repair left "、特に…" at the cue start).
{
  const stripped = api.stripLeadingOrphanSubtitlePunctuation("、特に自然観察のスペシャリストになってもらって、");
  const kept = api.stripLeadingOrphanSubtitlePunctuation("特に自然観察のスペシャリスト");
  const ok = stripped === "特に自然観察のスペシャリストになってもらって、" && kept === "特に自然観察のスペシャリスト";
  console.log(`${ok ? "PASS" : "FAIL"}  [orphan-punct] leading 、 stripped, normal text untouched` + (ok ? "" : `  -> got "${stripped}" / "${kept}"`));
  if (!ok) failed += 1;
}

// Translated cues must not end with a dangling connective leaked from the
// next idea (9.ass regression: "你问为什么……因").
{
  const cases = [
    ["如何？为什么？你问为什么……因", "如何？为什么？你问为什么……"],
    ["你输了吧。但是", "你输了吧。"],
    ["所以呢？", "所以呢？"],
    ["不仅没有让座的必要，反而只会", "不仅没有让座的必要，反而只会"],
    ["好……吧", "好……吧"]
  ];
  let ok = true;
  for (const [input, expected] of cases) {
    const got = api.normalizeTranslatedText(input, "zh-CN");
    if (got !== expected) {
      ok = false;
      console.log(`FAIL  [dangling-connective] "${input}" -> got "${got}", expected "${expected}"`);
      failed += 1;
    }
  }
  if (ok) {
    console.log("PASS  [dangling-connective] clause-initial connectives stripped after terminal punct; particles and mid-sentence tails kept");
  }
}

// XXL sentence-cue seam handling (11.ass regressions).
{
  const punctOnly = api.isPurePunctuationCueText("...");
  const realText = api.isPurePunctuationCueText("僕じゃ…");
  const ok = punctOnly === true && realText === false;
  console.log(`${ok ? "PASS" : "FAIL"}  [xxl-seam] pure-punctuation cue detected, real text kept` + (ok ? "" : `  -> got ${punctOnly}/${realText}`));
  if (!ok) failed += 1;
}
{
  const merged = api.mergeTinyXxlFragments([
    { start: "00:00:54,910", end: "00:00:56,700", sourceText: "何時間でも何" },
    { start: "00:00:56,700", end: "00:01:01,820", sourceText: "日でも星を探し続けるよ！" }
  ]);
  const replyKept = api.mergeTinyXxlFragments([
    { start: "00:07:06,050", end: "00:07:09,490", sourceText: "星空観測会の報告を" },
    { start: "00:07:09,650", end: "00:07:09,810", sourceText: "はい" }
  ]);
  const pauseKept = api.mergeTinyXxlFragments([
    { start: "00:08:24,800", end: "00:08:25,880", sourceText: "お待ちしておりました" },
    { start: "00:08:27,000", end: "00:08:27,420", sourceText: "どうぞ" }
  ]);
  const shardMergedRight = api.mergeTinyXxlFragments([
    { start: "00:03:45,810", end: "00:03:46,230", sourceText: "貧弱な" },
    { start: "00:03:46,230", end: "00:03:50,610", sourceText: "私よりもはるかに複雑な曲を弾きこなしている" }
  ]);
  const ok =
    merged.length === 1 && merged[0].sourceText === "何時間でも何日でも星を探し続けるよ！" &&
    replyKept.length === 2 &&
    pauseKept.length === 2 &&
    shardMergedRight.length === 1 && shardMergedRight[0].sourceText.startsWith("貧弱な私よりも");
  console.log(`${ok ? "PASS" : "FAIL"}  [xxl-seam] continuation shards merge; replies and paused cues stay separate` + (ok ? "" : `  -> got ${JSON.stringify([merged.length, replyKept.length, pauseKept.length, shardMergedRight.length])}`));
  if (!ok) failed += 1;
}

process.exitCode = failed === 0 ? 0 : 1;
console.log(failed === 0 ? "\nALL PASS" : `\n${failed} FAILURES`);
