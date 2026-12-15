// Unit tests for splitSegmentsForReadability: the deterministic, punctuation-
// and grammar-safe split of over-long sentence-mode cues (no LLM).
//
// The observatory scenario mixes short replies, long explanations,
// embedded Latin acronyms, protected phrases and punctuation. Only the
// eight reviewed long cues should change. Timestamps are synthetic.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-readability-split-test-"));

const { splitSegmentsForReadability, parseSrtTime } = require("../server.js");

const FIXTURE_DIR = path.join(__dirname, "fixtures");
const input = require(path.join(FIXTURE_DIR, "observatory-readability.json"));

const CJK_BOUNDARY_CHARS = new Set(["。", "、", "！", "？", "…"]);
// Mirrors of the server-side secondary CJK boundary classes, used to assert
// that every cut lands on a legal position (never inside a word).
const CJK_CONJUNCTIONS = [
  "なぜなら", "けれども", "しかし", "しかも", "そして", "だから", "ですが",
  "けれど", "それに", "そこで", "つまり", "けど", "のに", "ただ", "では", "でも", "じゃ"
];
const CJK_CUT_AFTER_FORMS = [
  "ませんでした", "でした", "ました", "ません", "だろう", "でしょう", "である", "です", "ます", "だ",
  "かな", "ね", "よ", "か", "わ", "ぞ", "な", "さ"
];

function isLegalCut(leftText, rightText) {
  if (CJK_BOUNDARY_CHARS.has(leftText.at(-1))) {
    return true;
  }
  if (CJK_CONJUNCTIONS.some((word) => rightText.startsWith(word))) {
    return true;
  }
  return CJK_CUT_AFTER_FORMS.some((word) => leftText.endsWith(word));
}

const output = splitSegmentsForReadability(input);

// Aligns output segments back to input cues: every cue maps to one or more
// consecutive output segments whose texts re-join to the cue text exactly.
function groupOutputByInput(inputSegments, outputSegments) {
  const groups = [];
  let cursor = 0;
  for (const cue of inputSegments) {
    const parts = [];
    let joined = "";
    while (cursor < outputSegments.length && joined.length < cue.text.length) {
      parts.push(outputSegments[cursor]);
      joined += outputSegments[cursor].text;
      cursor += 1;
    }
    groups.push({ cue, parts, joined });
  }
  return { groups, consumed: cursor };
}

const { groups, consumed } = groupOutputByInput(input, output);
const splitGroups = groups.filter((group) => group.parts.length > 1);

// Hand-verified split decisions for the 8 over-long cues (order preserved).
const EXPECTED_SPLITS = [
  [4, [17, 14], "夜の観測会を楽しみにしていました。"],
  [17, [14, 21], "駅から丘までの道は長いので、"],
  [34, [14, 30], "日が沈む前のわずかな時間に、"],
  [42, [26, 27, 15, 26, 17, 22], "まず屋上の手すりに沿って白いテープを貼ってください。"],
  [53, [20, 23, 22], "屋上の端から私たちの町と港を見下ろすと、"],
  [74, [20, 21], "観測に使える道具は双眼鏡とLEDライト、"],
  [88, [18, 19, 16], "星座の線を指でたどってみてください。"],
  [102, [16, 16], "雲が流れるまで少し待ちましょう。"]
];

test("golden: 130 synthetic cues become 144, splitting exactly 8 cues", () => {
  assert.equal(input.length, 130);
  assert.equal(output.length, 144);
  assert.equal(consumed, output.length);
  assert.equal(splitGroups.length, 8);
});

test("golden: full text is conserved cue by cue and globally", () => {
  for (const group of groups) {
    assert.equal(group.joined, group.cue.text);
    for (const part of group.parts) {
      assert.ok(part.text.length > 0, "no empty part");
    }
  }
  assert.equal(
    output.map((segment) => segment.text).join(""),
    input.map((segment) => segment.text).join("")
  );
});

test("golden: every cut lands on a legal boundary (punctuation or CJK grammar point)", () => {
  for (const group of splitGroups) {
    for (let index = 0; index < group.parts.length - 1; index += 1) {
      const left = group.parts[index].text;
      const right = group.parts[index + 1].text;
      assert.ok(isLegalCut(left, right), `cut must land on a legal boundary: ${left} ⟂ ${right}`);
    }
  }
});

test("golden: split decisions match the verified expectations", () => {
  assert.equal(splitGroups.length, EXPECTED_SPLITS.length);
  for (let index = 0; index < EXPECTED_SPLITS.length; index += 1) {
    const [cueIndex, lengths, first] = EXPECTED_SPLITS[index];
    const group = splitGroups[index];
    assert.strictEqual(group.cue, input[cueIndex]);
    assert.equal(group.parts.length, lengths.length);
    assert.deepEqual(group.parts.map((part) => part.text.length), lengths);
    assert.equal(group.parts[0].text, first);
  }
});

test("golden: times stay globally monotonic", () => {
  for (let index = 0; index < output.length; index += 1) {
    const startMs = parseSrtTime(output[index].start);
    const endMs = parseSrtTime(output[index].end);
    assert.ok(endMs > startMs, `positive duration: ${JSON.stringify(output[index])}`);
    if (index > 0) {
      assert.ok(startMs >= parseSrtTime(output[index - 1].start), "starts non-decreasing");
      assert.ok(endMs >= parseSrtTime(output[index - 1].end), "ends non-decreasing");
    }
  }
});

test("time interpolation: boundaries are continuous and strictly inside the cue span", () => {
  for (const group of splitGroups) {
    const cueStart = parseSrtTime(group.cue.start);
    const cueEnd = parseSrtTime(group.cue.end);
    assert.equal(parseSrtTime(group.parts[0].start), cueStart);
    assert.equal(parseSrtTime(group.parts.at(-1).end), cueEnd);
    for (let index = 1; index < group.parts.length; index += 1) {
      const boundary = parseSrtTime(group.parts[index].start);
      assert.equal(parseSrtTime(group.parts[index - 1].end), boundary, "continuous");
      assert.ok(boundary > cueStart && boundary < cueEnd, "strictly inside the cue span");
      assert.ok(boundary > parseSrtTime(group.parts[index - 1].start), "ascending");
    }
  }
});

test("idempotent: running the split on its own output changes nothing", () => {
  assert.deepEqual(splitSegmentsForReadability(output), output);
});

test("quote-aware: commas inside 「…」 are never cut", () => {
  const quoted = "「まさか、そんなことがあるわけがないだろう」と彼は静かに笑いながら言った。";
  assert.equal(quoted.length > 30, true);
  const unsplittable = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:06,000", text: quoted }]);
  assert.equal(unsplittable.length, 1);
  assert.equal(unsplittable[0].text, quoted);

  const withSafeTail = "「まさか、そんなことがあるわけがないだろう」と彼は言った、そして黙って立ち去った。";
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:06,000", text: withSafeTail }]);
  assert.equal(result.length, 2);
  assert.equal(result[0].text, "「まさか、そんなことがあるわけがないだろう」と彼は言った、");
  assert.equal(result[1].text, "そして黙って立ち去った。");
});

test("quote-aware: commas inside “…” are never cut (latin text)", () => {
  const quoted = "The committee announced “well, we cannot accept this offer” during the long press conference.";
  assert.equal(quoted.length > 60, true);
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:08,000", text: quoted }]);
  assert.equal(result.length, 1);
  assert.equal(result[0].text, quoted);
});

test("min-part guard: a cut stranding a tail shorter than 8 chars is rejected", () => {
  const text = "彼は長い沈黙の後でゆっくりと顔を上げて皆を見回してから言った、そうか。";
  assert.equal(text.length > 30, true);
  assert.ok(text.length - 31 < 8, "the only boundary would strand a 4-char tail");
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:06,000", text }]);
  assert.equal(result.length, 1);
  assert.equal(result[0].text, text);
});

test("latin text over 60 chars splits after a comma", () => {
  const text = "This is a fairly long subtitle line, which keeps going well beyond the usual width limit.";
  assert.equal(text.length > 60, true);
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:08,000", text }]);
  assert.equal(result.length, 2);
  assert.ok(result[0].text.endsWith(","), "cut lands right after the comma");
  assert.equal(result[0].text + result[1].text, text);
  assert.equal(result[0].start, "00:00:01,000");
  assert.equal(result[1].end, "00:00:08,000");
  assert.equal(result[0].end, result[1].start);
  assert.ok(parseSrtTime(result[0].end) > 1000 && parseSrtTime(result[0].end) < 8000);
});

test("numeric second-based times keep their numeric format", () => {
  const text = "This is a fairly long subtitle line, which keeps going well beyond the usual width limit.";
  const result = splitSegmentsForReadability([{ start: 10, end: 20, text }]);
  assert.equal(result.length, 2);
  for (const part of result) {
    assert.equal(typeof part.start, "number");
    assert.equal(typeof part.end, "number");
  }
  assert.equal(result[0].start, 10);
  assert.equal(result[1].end, 20);
  assert.equal(result[0].end, result[1].start);
  assert.ok(result[0].end > 10 && result[0].end < 20);
});

test("aux text fields follow the part text so translation never sees the whole cue", () => {
  const text = "夜の観測会を楽しみにしていました。今夜は晴れてよかったですね！";
  const segments = [{
    id: 7,
    start: "00:00:01,000",
    end: "00:00:06,400",
    sourceText: text,
    rawSourceText: text.replace("晴れ", "腫れ"),
    correctionText: "",
    translationSourceText: text,
    correctionTrusted: true
  }];
  const result = splitSegmentsForReadability(segments);
  assert.equal(result.length, 2);
  assert.equal(result[0].sourceText, "夜の観測会を楽しみにしていました。");
  assert.equal(result[1].sourceText, "今夜は晴れてよかったですね！");
  // Trusted correction equal to the cue text maps onto each part.
  assert.equal(result[0].translationSourceText, result[0].sourceText);
  assert.equal(result[1].translationSourceText, result[1].sourceText);
  // A pre-correction original cannot be mapped onto parts; it is dropped.
  assert.equal(result[0].rawSourceText, "");
  assert.equal(result[1].rawSourceText, "");
  // Numeric ids are renumbered so translation id-merge never sees duplicates.
  assert.deepEqual(result.map((segment) => segment.id), [1, 2]);
});

test("non-array and empty inputs pass through unchanged", () => {
  assert.equal(splitSegmentsForReadability(null), null);
  assert.deepEqual(splitSegmentsForReadability([]), []);
});

// ---------------------------------------------------------------------------
// Secondary CJK grammar boundaries (no usable punctuation)
// ---------------------------------------------------------------------------

test("cjk secondary: a 68-char cue without usable punctuation splits at grammar boundaries", () => {
  // Model a boundary repair that merged the input into one 68-char cue
  // whose only 、 sits at the very end, so punctuation alone could not cut it.
  const text = "私の父は今も現役だが毎週末にデザイン教室に通っておりしかも最近の作品の仕上がり具合からかなりの熟練者であることが分かる丁寧な筆の運びだ、";
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:11,400", text }]);
  assert.ok(result.length >= 2, "the cue must be split");
  assert.equal(result.map((part) => part.text).join(""), text);
  // Pinned split: before しかも, then after である — the から/かなり substrings
  // are words (から / かなり) and must NOT serve as cut points.
  assert.deepEqual(result.map((part) => part.text.length), [26, 27, 15]);
  assert.equal(result[0].text, "私の父は今も現役だが毎週末にデザイン教室に通っており");
  assert.equal(result[1].text, "しかも最近の作品の仕上がり具合からかなりの熟練者である");
  for (let index = 0; index < result.length - 1; index += 1) {
    assert.ok(isLegalCut(result[index].text, result[index + 1].text), `legal cut: ${result[index].text}`);
  }
});

test("cjk secondary: matches inside longer words are never cut (から/かなり/よく/だけ traps)", () => {
  // 43 chars, over the 30-char limit, but every grammar-form substring is part
  // of a longer word (よく, かなり, から, だった) — no legal boundary exists,
  // so the cue must stay whole rather than cut a word in the middle.
  const text = "よく見るとかなりの努力家達ぶりは尋常なものでなかったからかなりの腕前だった";
  assert.ok(text.length > 30);
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:06,000", text }]);
  assert.equal(result.length, 1);
  assert.equal(result[0].text, text);
});

test("cjk secondary: a short clause-opening conjunction after hiragana is inside a word (いただく, それでは)", () => {
  // Real case (the sample, windowed MLX decoding): boundary repair merged two cues
  // into 33 chars; ただ inside いただいて was taken for the conjunction and the
  // cue was cut させてい|ただいております.
  const keigo = "星見野先生のお手伝いをさせていただいております観測員の若葉と申します";
  const keigoParts = splitSegmentsForReadability([{ start: "00:09:24,500", end: "00:09:30,060", text: keigo }]);
  assert.deepEqual(keigoParts.map((part) => part.text), ["星見野先生のお手伝いをさせていただいております", "観測員の若葉と申します"]);
  // では inside それでは was the only candidate (ます before hiragana is not
  // offered): the cue stays whole rather than read それ|では.
  const text = "私の話はここまでにしますそれではこれから皆さんの意見を伺いたいと思います";
  const parts = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:07,000", text }]);
  assert.deepEqual(parts.map((part) => part.text), [text]);
});

test("cjk secondary: a cut never leaves punctuation at the start of the next part", () => {
  // Real case (offline A/B): the sentence-ending cut after ます sat closer to the
  // midpoint than the cut after the 、 that follows it, so the second part
  // started with 、. Punctuation stays with the part it ends.
  const text = "星見野先生のお手伝いをさせていただいております、観測員の若葉と申します";
  const parts = splitSegmentsForReadability([{ start: "00:09:24,500", end: "00:09:30,060", text }]);
  assert.deepEqual(parts.map((part) => part.text), ["星見野先生のお手伝いをさせていただいております、", "観測員の若葉と申します"]);
});

test("quote-aware: secondary cjk boundaries inside 「…」 are never cut", () => {
  // しかも sits inside the quoted span; nothing outside the quotes is a legal
  // boundary, so the cue stays whole.
  const quoted = "「彼は見た目は若いが実はかなりの努力家達でしかも毎日鍛えている」と彼女は言った";
  assert.ok(quoted.length > 30);
  const result = splitSegmentsForReadability([{ start: "00:00:01,000", end: "00:00:06,000", text: quoted }]);
  assert.equal(result.length, 1);
  assert.equal(result[0].text, quoted);
});
