// A trusted correction writes the same text into sourceText and
// translationSourceText; a translation-only hint is tied to the cue text it
// was made for (rawSourceText). Post-correction repairs (word moves across a
// seam, short-cue merges) edit sourceText only, so those fields go stale:
// real runs translated "見受けした限り、まだお" for the cue
// "お見受けした限り、まだお元気ですよねこちらの方は" (the merged half was
// never translated) and "…ロート製薬" for "…ロート" (製薬 twice). The cue
// text is what gets translated once its correction fields no longer describe it.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-correction-staleness-test-"));

const { getSegmentPrimaryTranslationText, getSegmentCorrectionHint, buildTranslationContext } = require("../server.js");

const merged = {
  id: 7,
  start: "00:01:00,000",
  end: "00:01:04,000",
  rawSourceText: "見受けした限りまだお",
  sourceText: "お見受けした限り、まだお元気ですよねこちらの方は",
  translationSourceText: "見受けした限り、まだお",
  correctionTrusted: true
};

const moved = {
  id: 8,
  start: "00:04:34,000",
  end: "00:04:36,000",
  rawSourceText: "今回の協力は星空研究所P&Gロート製薬",
  sourceText: "今回の協力は星空研究所、P&G、ロート",
  translationSourceText: "今回の協力は星空研究所、P&G、ロート製薬",
  correctionTrusted: true
};

test("a trusted correction no longer matching the cue: the cue text is translated, no stale hint", () => {
  assert.equal(getSegmentPrimaryTranslationText(merged), merged.sourceText);
  assert.equal(getSegmentCorrectionHint(merged), "");
  assert.equal(getSegmentPrimaryTranslationText(moved), moved.sourceText);
  assert.equal(getSegmentCorrectionHint(moved), "");
  // The pre-correction text describes another cue now: not sent as originalText.
  const context = buildTranslationContext([moved], [merged, moved]);
  assert.deepEqual(context.before, [{ id: 7, text: merged.sourceText }]);
});

test("a hint made for different cue text is dropped; current fields keep working as before", () => {
  const staleHint = {
    id: 9,
    start: "00:02:00,000",
    end: "00:02:02,000",
    rawSourceText: "星見の先生をお待ちです",
    sourceText: "星見の先生をお待ちです。どうぞ",
    correctionText: "星見野先生をお待ちです",
    correctionTrusted: false
  };
  assert.equal(getSegmentPrimaryTranslationText(staleHint), staleHint.sourceText);
  assert.equal(getSegmentCorrectionHint(staleHint), "");

  // Unchanged cues: the trusted correction and the hint still apply.
  const trusted = { ...moved, sourceText: moved.translationSourceText };
  assert.equal(getSegmentPrimaryTranslationText(trusted), trusted.translationSourceText);
  const hint = { ...staleHint, sourceText: staleHint.rawSourceText };
  assert.equal(getSegmentPrimaryTranslationText(hint), "星見野先生をお待ちです");
  assert.equal(getSegmentCorrectionHint(hint), "星見野先生をお待ちです");
  // Punctuation-only drift (a stripped leading 、) is not a different cue.
  const trimmed = { ...trusted, sourceText: trusted.translationSourceText.replace(/、/g, "") };
  assert.equal(getSegmentPrimaryTranslationText(trimmed), trusted.translationSourceText);
});
