#!/usr/bin/env node
/**
 * A/B mechanical comparison: split-then-correct (production two-channel
 * pipeline) vs split-and-correct (merged channel, llmConfig.semanticMode).
 *
 * Runs the SAME word-level sidecar fixtures through both pipelines with
 * deterministic mocked LLM answers and prints a verdict table of mechanical
 * metrics (text conservation, timeline integrity, boundary hit rate,
 * connective absorption, fallback triggers, aligner stress).
 *
 * Run:  node tests/ab_split_correct.js        (exit code 0 = all green)
 *
 * ---------------------------------------------------------------------------
 * Re-running against a REAL model
 * ---------------------------------------------------------------------------
 * Both pipelines accept an injected chat function via options.requestChat:
 *
 *   async function requestChat(messages, config, sourceText, taskId) -> string
 *
 *   messages:  [{ role: "system"|"user"|"assistant", content }] — the full
 *             prompt the pipeline would send (feedback rounds append turns).
 *   config:    the normalized llmConfig (provider/baseUrl/model/apiKey...).
 *   sourceText: the joined chunk text being segmented/corrected.
 *   Returns the raw model response body (text). Two-channel expects the
 *   <br>-separated protocol (or JSON sentence array); the merged channel
 *   expects a strict JSON string array of corrected sentences.
 *
 * To replay with a real provider, replace makeMockChat below with a call to
 * the real chat layer, e.g.:
 *
 *   const { splitAndCorrectSemanticUnits } = require("../server.js");
 *   const result = await splitAndCorrectSemanticUnits(units, llmConfig, taskId, {
 *     requestChat: (messages, config, sourceText, taskId) =>
 *       myRealOpenAiCall(messages, config)   // return content string
 *   });
 *
 * or simply omit options.requestChat entirely — the production default is
 * requestSemanticSplitChat, which calls the configured provider for both
 * channels (two-channel via prepareWordTimedSegmentsForCorrection's
 * options.requestChat passthrough, merged channel natively).
 */

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = require("node:fs").mkdtempSync(
  require("node:path").join(require("node:os").tmpdir(), "ab-split-correct-")
);

const {
  prepareWordTimedSegmentsForCorrection,
  collectSemanticTimedUnits,
  splitAndCorrectSemanticUnits,
  alignCorrectedSentencesToUnits,
  diffCharOpcodes,
  lightNormalizeWordTimedCorrectedSegments,
  joinSemanticUnitTexts,
  normalizeSemanticComparableText,
  parseSrtTime,
  formatSrtTime
} = require("../server.js");

const LLM_CONFIG = {
  provider: "openai",
  baseUrl: "http://127.0.0.1:1/v1",
  apiKey: "ab-fixture-key",
  model: "ab-fixture-model",
  targetLanguage: "zh-CN"
};

// ---------------------------------------------------------------------------
// Fixtures: realistic Japanese word-level transcripts (whisper-style cues)
// ---------------------------------------------------------------------------
// Corrections use raw-text [from, to] pairs; they are the ONLY text changes
// the harness tolerates (text-conservation metric).

const FIXTURE_A = {
  id: "A",
  label: "courtroom: homophone errors + だから continuation + long/short mix",
  cues: [
    {
      words: ["本日、", "申立人を", "委員長に", "選出する。", "未決交流", "期間のうち", "30日を", "合計に", "参入する。"],
      gapAfterMs: { 3: 400 }
    },
    {
      words: ["調査する", "のねそ", "の予定です。", "一審判決は", "資料を", "引用している。"],
      gapAfterMs: { 2: 400 }
    },
    {
      words: ["だから、", "控訴審こそ", "私たちの", "戦いの", "場です。", "彼は", "10度の", "貧血で", "休んでいる。"],
      gapAfterMs: { 1: 800, 4: 400 }
    }
  ],
  corrections: [
    ["未決交流", "未決勾留"],
    ["参入する", "算入する"],
    ["10度の", "重度の"]
  ],
  // Two-channel mock: boundary choices only (errors still present in text).
  semanticTargets: [
    "本日、申立人を委員長に選出する。",
    "未決交流期間のうち30日を合計に参入する。",
    "調査するのねその予定です。",
    "一審判決は資料を引用している。",
    "だから、控訴審こそ",
    "私たちの戦いの場です。",
    "彼は10度の貧血で休んでいる。"
  ],
  // Merged-channel mock: corrected sentences; the dangling だから、控訴審こそ
  // is joined with its completion (the better boundary).
  mergedSentences: [
    "本日、申立人を委員長に選出する。",
    "未決勾留期間のうち30日を合計に算入する。",
    "調査するのねその予定です。",
    "一審判決は資料を引用している。",
    "だから、控訴審こそ私たちの戦いの場です。",
    "彼は重度の貧血で休んでいる。"
  ],
  // Ideal boundaries identified by the FIRST word of each new sentence.
  idealBoundaryWords: ["本日、", "未決交流", "調査する", "一審判決は", "だから、", "彼は"],
  connectives: ["だから"]
};

const FIXTURE_B = {
  id: "B",
  label: "interview: short replies + ambiguous でも boundary",
  cues: [
    {
      words: ["お疲れ様です。", "今日の", "発表、", "どうでしたか。"],
      gapAfterMs: { 0: 500 }
    },
    {
      words: ["正直、", "不安でした。", "でも、", "やり切りました。"],
      gapAfterMs: { 1: 450 }
    },
    {
      words: ["結果は", "分かりません。", "期待して", "います。"],
      gapAfterMs: { 1: 400 }
    }
  ],
  corrections: [],
  // Two-channel mock leaves a trailing でも (documented real-model weakness);
  // the word-split repair pass is what saves it downstream.
  semanticTargets: [
    "お疲れ様です。",
    "今日の発表、どうでしたか。",
    "正直、不安でした。でも、",
    "やり切りました。",
    "結果は分かりません。",
    "期待しています。"
  ],
  mergedSentences: [
    "お疲れ様です。",
    "今日の発表、どうでしたか。",
    "正直、不安でした。",
    "でも、やり切りました。",
    "結果は分かりません。",
    "期待しています。"
  ],
  idealBoundaryWords: ["お疲れ様です。", "今日の", "正直、", "でも、", "結果は", "期待して"],
  connectives: ["でも"]
};

const FIXTURE_C = {
  id: "C",
  label: "speech: merged channel goes aggressive (few long sentences)",
  cues: [
    {
      words: ["本日は", "お集まり", "いただき", "ありがとう", "ございます。", "早速", "本題に", "入ります。"],
      gapAfterMs: { 4: 500 }
    },
    {
      words: ["今年度の", "売上は", "前年比", "百二十", "パーセント", "となりました。"],
      gapAfterMs: { 5: 500 }
    },
    {
      words: ["これは", "皆様の", "ご支援の", "賜物です。", "心より", "感謝", "申し上げます。"],
      gapAfterMs: { 3: 500 }
    }
  ],
  corrections: [],
  semanticTargets: [
    "本日はお集まりいただきありがとうございます。",
    "早速本題に入ります。",
    "今年度の売上は前年比百二十パーセントとなりました。",
    "これは皆様のご支援の賜物です。",
    "心より感謝申し上げます。"
  ],
  // Aggressive: everything merged into two long sentences.
  mergedSentences: [
    "本日はお集まりいただきありがとうございます。早速本題に入ります。",
    "今年度の売上は前年比百二十パーセントとなりました。これは皆様のご支援の賜物です。心より感謝申し上げます。"
  ],
  idealBoundaryWords: ["本日は", "早速", "今年度の", "これは", "心より"],
  connectives: [],
  // The merged mock is intentionally aggressive (2 long sentences): missing
  // ideal boundaries are the mock's design, not an aligner defect — the
  // verdict row reports it as a tradeoff instead of a failure.
  aggressiveMerged: true
};

const FIXTURES = [FIXTURE_A, FIXTURE_B, FIXTURE_C];

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

function buildSidecar(cues) {
  const WORD_MS = 350;
  const GAP_MS = 80;
  const CUE_GAP_MS = 1200;
  const words = [];
  let cursor = 0;
  cues.forEach((cue, cueIndex) => {
    cue.words.forEach((text, index) => {
      const start = cursor;
      const end = start + WORD_MS;
      words.push({ start: start / 1000, end: end / 1000, text, segmentId: cueIndex });
      cursor = end + (cue.gapAfterMs[index] ?? GAP_MS);
    });
    cursor = words.at(-1).end * 1000 + CUE_GAP_MS;
  });
  return { schema: "ai-subtitle-studio.transcript.v1", engine: "faster-whisper", language: "ja", config: {}, words };
}

function stripWs(text) {
  return String(text || "").replace(/\s+/g, "");
}

// Deterministic mock chat: same signature as requestSemanticSplitChat /
// options.requestChat — (messages, config, sourceText, taskId) -> string.
// Answers by chunk content so feedback rounds get the identical reply.
function makeMockChat(fixture) {
  const calls = { semantic: 0, merged: 0 };
  const expectedKey = normalizeSemanticComparableText(
    fixture.semanticTargets.join("")
  );
  const chat = async (messages) => {
    const system = messages.find((message) => message.role === "system");
    const systemText = String(system?.content || "");
    const userText = messages
      .filter((message) => message.role === "user")
      .map((message) => String(message.content || ""))
      .join("\n");
    if (systemText.includes("字幕分句专家") || userText.includes("<br> tags to separate")) {
      calls.semantic += 1;
      const sourceLine = userText.split("separate the following sentence:").pop().trim();
      if (normalizeSemanticComparableText(sourceLine) !== expectedKey) {
        throw new Error(`mock: unexpected two-channel chunk ${sourceLine.slice(0, 40)}`);
      }
      return fixture.semanticTargets.join("<br>");
    }
    if (systemText.includes("字幕整理专家")) {
      calls.merged += 1;
      return JSON.stringify(fixture.mergedSentences);
    }
    throw new Error(`mock: unrecognized request shape (system: ${systemText.slice(0, 40)})`);
  };
  chat.calls = calls;
  return chat;
}

// The two-channel correction step, modelled deterministically: apply the
// fixture's declared corrections exactly like a fully-trusted correction.
function applyFixtureCorrections(segments, corrections) {
  return segments.map((segment) => {
    let sourceText = segment.sourceText;
    for (const [from, to] of corrections) {
      sourceText = sourceText.replace(from, to);
    }
    return sourceText === segment.sourceText
      ? { ...segment }
      : { ...segment, rawSourceText: segment.sourceText, sourceText, correctionTrusted: true };
  });
}

async function runTwoChannel(fixture, sidecar) {
  const mock = makeMockChat(fixture);
  const sentenceSegments = await prepareWordTimedSegmentsForCorrection([], sidecar, LLM_CONFIG, "", {
    requestChat: mock
  });
  const corrected = applyFixtureCorrections(sentenceSegments, fixture.corrections);
  const segments = lightNormalizeWordTimedCorrectedSegments(corrected, {});
  return { segments, mock };
}

async function runMergedChannel(fixture, units, mergedSentences = fixture.mergedSentences) {
  const mock = makeMockChat({ ...fixture, mergedSentences });
  const merged = await splitAndCorrectSemanticUnits(units, LLM_CONFIG, "", { requestChat: mock });
  if (!merged) {
    return { segments: null, mock };
  }
  return { segments: lightNormalizeWordTimedCorrectedSegments(merged, {}), mock };
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

function expectedCorrectedComparable(units, corrections) {
  let text = units.map((unit) => unit.text).join("");
  for (const [from, to] of corrections) {
    text = text.replace(from, to);
  }
  return normalizeSemanticComparableText(text);
}

// Character edits between the expected corrected text and what the pipeline
// actually emitted. 0 = the pipeline changed nothing beyond the declared
// corrections (aligner swallowed/invented nothing).
function unexpectedEditCount(segments, units, corrections) {
  const expected = [...expectedCorrectedComparable(units, corrections)];
  const actual = [...normalizeSemanticComparableText(segments.map((segment) => segment.sourceText).join(""))];
  const opcodes = diffCharOpcodes(expected, actual);
  if (!opcodes) {
    return Number.POSITIVE_INFINITY;
  }
  return opcodes
    .filter((opcode) => opcode.tag !== "equal")
    .reduce((sum, opcode) => sum + (opcode.aEnd - opcode.aStart) + (opcode.bEnd - opcode.bStart), 0);
}

function segTimes(segment) {
  return [parseSrtTime(segment.start), parseSrtTime(segment.end)];
}

function timelineReport(segments, units) {
  let nonMonotonic = 0;
  let overlaps = 0;
  let badDuration = 0;
  let previousStart = -Infinity;
  let previousEnd = -Infinity;
  for (const segment of segments) {
    const [start, end] = segTimes(segment);
    if (!(end > start)) {
      badDuration += 1;
    }
    if (start < previousStart) {
      nonMonotonic += 1;
    }
    if (start < previousEnd) {
      overlaps += 1;
    }
    previousStart = start;
    previousEnd = end;
  }
  let uncovered = 0;
  for (const unit of units) {
    const covered = segments.some((segment) => {
      const [start, end] = segTimes(segment);
      return unit.startMs < end && start < unit.endMs;
    });
    if (!covered) {
      uncovered += 1;
    }
  }
  return { nonMonotonic, overlaps, badDuration, uncovered };
}

// Boundary quality: fixture declares the first word of every ideal sentence.
// A boundary is hit when some output segment's FIRST WORD starts at that
// word's time (drift-snapping may pull segment starts earlier, so the word
// array — not the cue start — is the reliable anchor). Also counts
// hallucinated boundaries: segment starts that match NO ideal boundary.
function boundaryHits(segments, sidecarWords, idealBoundaryWords) {
  const boundaryTimes = idealBoundaryWords.map((word) => {
    const hit = sidecarWords.find((sidecarWord) => sidecarWord.text === word);
    return hit ? Math.round(hit.start * 1000) : null;
  });
  const startTimes = segments.map((segment) =>
    Number.isFinite(segment.words?.[0]?.startMs) ? segment.words[0].startMs : segTimes(segment)[0]
  );
  const matchesBoundary = (start) => boundaryTimes.some((time) => time != null && Math.abs(time - start) <= 250);
  let hits = 0;
  const missed = [];
  boundaryTimes.forEach((time, index) => {
    if (index === 0) {
      return; // transcript start is a boundary by definition
    }
    if (time == null) {
      missed.push(`${idealBoundaryWords[index]}(fixture error)`);
      return;
    }
    if (startTimes.some((start) => Math.abs(start - time) <= 250)) {
      hits += 1;
    } else {
      missed.push(idealBoundaryWords[index]);
    }
  });
  // Segment starts beyond the first that match no ideal boundary.
  const extras = startTimes.slice(1).filter((start) => !matchesBoundary(start)).length;
  return { hits, total: idealBoundaryWords.length - 1, missed, extras };
}

function connectiveAbsorption(segments, connectives) {
  const report = [];
  for (const connective of connectives) {
    const holder = segments.find((segment) => segment.sourceText.includes(connective));
    if (!holder) {
      report.push({ connective, absorbed: false, where: "missing" });
      continue;
    }
    const index = holder.sourceText.indexOf(connective);
    report.push({ connective, absorbed: index <= 1, where: index <= 1 ? "segment start" : `mid-segment (+${index})` });
  }
  return report;
}

// ---------------------------------------------------------------------------
// Verdict table
// ---------------------------------------------------------------------------

let failures = 0;
const rows = [];
function row(fixtureId, metric, twoChannel, merged, verdict, note = "") {
  rows.push({ fixtureId, metric, twoChannel, merged, verdict, note });
  if (verdict === "FAIL") {
    failures += 1;
  }
}
function passFail(condition) {
  return condition ? "PASS" : "FAIL";
}

async function runFixtureComparison(fixture) {
  const sidecar = buildSidecar(fixture.cues);
  const units = collectSemanticTimedUnits(sidecar, []);
  const two = await runTwoChannel(fixture, sidecar);
  const merged = await runMergedChannel(fixture, units);

  if (!merged.segments) {
    row(fixture.id, "merged channel produced output", "n/a", "null (fallback)", "FAIL", "unexpected fallback on a valid mock");
    return { two, merged, units, sidecar };
  }

  // 1. Text conservation (hard gate, both channels).
  const twoEdits = unexpectedEditCount(two.segments, units, fixture.corrections);
  const mergedEdits = unexpectedEditCount(merged.segments, units, fixture.corrections);
  row(
    fixture.id,
    "text conservation: unexpected char edits",
    twoEdits,
    mergedEdits,
    passFail(mergedEdits === 0 && twoEdits === 0)
  );

  // 2. Timeline integrity (coverage is a hard gate; overlaps reported and
  // compared — the shared repair passes may overlap on both channels).
  const twoTimeline = timelineReport(two.segments, units);
  const mergedTimeline = timelineReport(merged.segments, units);
  row(
    fixture.id,
    "timeline: uncovered words",
    twoTimeline.uncovered,
    mergedTimeline.uncovered,
    passFail(mergedTimeline.uncovered === 0 && twoTimeline.uncovered === 0)
  );
  row(
    fixture.id,
    "timeline: overlaps / non-monotonic / bad durations",
    `${twoTimeline.overlaps}/${twoTimeline.nonMonotonic}/${twoTimeline.badDuration}`,
    `${mergedTimeline.overlaps}/${mergedTimeline.nonMonotonic}/${mergedTimeline.badDuration}`,
    passFail(
      mergedTimeline.badDuration === 0 &&
      mergedTimeline.overlaps <= twoTimeline.overlaps &&
      mergedTimeline.nonMonotonic <= twoTimeline.nonMonotonic
    )
  );

  // 3. Boundary quality vs fixture-ideal sentences. For the aggressive-merged
  // fixture a lower hit rate is the mock's intended tradeoff (fewer, longer
  // cues) and is reported, not failed; hallucinated (non-ideal) boundaries
  // must never exceed the two-channel count on any fixture.
  const twoBoundaries = boundaryHits(two.segments, sidecar.words, fixture.idealBoundaryWords);
  const mergedBoundaries = boundaryHits(merged.segments, sidecar.words, fixture.idealBoundaryWords);
  row(
    fixture.id,
    "boundary hits vs ideal",
    `${twoBoundaries.hits}/${twoBoundaries.total}${twoBoundaries.missed.length ? ` (missed: ${twoBoundaries.missed.join(",")})` : ""}`,
    `${mergedBoundaries.hits}/${mergedBoundaries.total}${mergedBoundaries.missed.length ? ` (missed: ${mergedBoundaries.missed.join(",")})` : ""}`,
    fixture.aggressiveMerged
      ? "INFO"
      : passFail(mergedBoundaries.hits >= twoBoundaries.hits),
    fixture.aggressiveMerged
      ? "aggressive mock tradeoff: fewer/longer cues skip ideal boundaries by design"
      : ""
  );
  row(
    fixture.id,
    "hallucinated (non-ideal) boundaries",
    twoBoundaries.extras,
    mergedBoundaries.extras,
    passFail(mergedBoundaries.extras <= twoBoundaries.extras)
  );

  // 4. Connective absorption (sentence-initial connectives must not dangle).
  for (const connective of fixture.connectives) {
    const twoAbs = connectiveAbsorption(two.segments, [connective])[0];
    const mergedAbs = connectiveAbsorption(merged.segments, [connective])[0];
    row(
      fixture.id,
      `connective ${connective} absorbed at segment start`,
      twoAbs.where,
      mergedAbs.where,
      mergedAbs.absorbed || !twoAbs.absorbed ? "PASS" : "FAIL",
      mergedAbs.absorbed && !twoAbs.absorbed ? "merged wins this boundary" : ""
    );
  }

  // 5. Segment count (informational; fewer segments can be a design choice).
  row(
    fixture.id,
    "segment count (info)",
    two.segments.length,
    merged.segments.length,
    "INFO",
    merged.segments.length < two.segments.length ? "merged produces fewer, longer cues" : ""
  );
  return { two, merged, units, sidecar };
}

async function runFallbackMatrix(baseUnits) {
  console.log("\n--- fallback trigger matrix (alignCorrectedSentencesToUnits / splitAndCorrectSemanticUnits) ---");
  const good = [
    "本日、申立人を委員長に選出する。",
    "未決勾留期間のうち30日を合計に算入する。",
    "調査するのねその予定です。",
    "一審判決は資料を引用している。",
    "だから、控訴審こそ私たちの戦いの場です。",
    "彼は重度の貧血で休んでいる。"
  ];
  const sourceComparable = normalizeSemanticComparableText(baseUnits.map((unit) => unit.text).join(""));
  const cases = [
    {
      label: "heavy rewrite -> confidence / edit-ratio guard",
      sentences: ["彼は医者です。", "明日会社に行きます。"],
      expectNull: true
    },
    {
      label: "verbose expansion > 1.5x -> length-ratio guard",
      sentences: [`${"あ".repeat(Math.ceil(sourceComparable.length * 2))}`],
      expectNull: true
    },
    {
      label: "swapped sentence order -> rejected (inversion/unmapped guard)",
      sentences: [good[1], good[0], good[2], good[3], good[4], good[5]],
      expectNull: true
    },
    {
      label: "duplicated short sentence -> rejected (unmapped/inversion guard)",
      sentences: ["場です。", "場です。", ...good],
      expectNull: true
    },
    {
      label: "valid corrected sentences -> no fallback",
      sentences: good,
      expectNull: false
    }
  ];
  for (const testCase of cases) {
    const result = alignCorrectedSentencesToUnits(baseUnits, testCase.sentences);
    const isNull = !result.aligned;
    const ok = isNull === testCase.expectNull;
    rows.push({
      fixtureId: "FB",
      metric: testCase.label,
      twoChannel: "-",
      merged: isNull ? `fallback (${result.reason || "guarded"})` : `aligned, confidence ${result.confidence.toFixed(2)}`,
      verdict: ok ? "PASS" : "FAIL",
      note: ""
    });
    if (!ok) failures += 1;
  }

  // End-to-end: a bad merged mock must make splitAndCorrectSemanticUnits
  // return null so ensureSemanticTranscriptForTranslation falls back.
  const badMerged = await runMergedChannel(FIXTURE_A, baseUnits, ["completely unrelated output", "more garbage"]);
  rows.push({
    fixtureId: "FB",
    metric: "splitAndCorrectSemanticUnits end-to-end bad mock -> null",
    twoChannel: "-",
    merged: badMerged.segments === null ? "null (fell back)" : "produced segments",
    verdict: badMerged.segments === null ? "PASS" : "FAIL",
    note: ""
  });
  if (badMerged.segments !== null) failures += 1;
}

async function runAlignerStress(units) {
  console.log("\n--- aligner stress: shuffled word times ---");
  // Text order preserved, timestamps scrambled. The aligner maps by text, so
  // alignment itself still succeeds; timestamps then mirror the scrambled
  // input. splitAndCorrectSemanticUnits defensively sorts by time first.
  const shuffled = units.map((unit) => ({ ...unit }));
  const times = shuffled.map((unit) => [unit.startMs, unit.endMs]);
  for (let index = times.length - 1; index > 0; index -= 1) {
    const swap = Math.floor((index * 2654435761 % 1000) / 1000 * (index + 1));
    [times[index], times[swap]] = [times[swap], times[index]];
  }
  shuffled.forEach((unit, index) => {
    unit.startMs = times[index][0];
    unit.endMs = Math.max(times[index][1], times[index][0] + 1);
  });

  const aligned = alignCorrectedSentencesToUnits(shuffled, FIXTURE_A.mergedSentences);
  rows.push({
    fixtureId: "STRESS",
    metric: "aligner on shuffled times still aligns text",
    twoChannel: "-",
    merged: aligned.aligned ? `aligned, confidence ${aligned.confidence.toFixed(2)}` : `fallback (${aligned.reason})`,
    verdict: aligned.aligned ? "PASS" : "FAIL",
    note: "aligner is text-driven; time order is an input contract"
  });
  if (!aligned.aligned) failures += 1;

  const rescued = await splitAndCorrectSemanticUnits(shuffled, LLM_CONFIG, "", {
    requestChat: async () => JSON.stringify(FIXTURE_A.mergedSentences)
  });
  // Scrambled timestamps violate the aligner's input contract (time-sorted
  // units). The defensive sort in splitAndCorrectSemanticUnits detects the
  // inconsistency through the alignment guards and falls back — the safe
  // outcome, far better than emitting scrambled timestamps.
  rows.push({
    fixtureId: "STRESS",
    metric: "splitAndCorrectSemanticUnits on scrambled times -> safe fallback",
    twoChannel: "-",
    merged: rescued === null ? "null (safe fallback)" : "produced segments",
    verdict: rescued === null ? "PASS" : "FAIL",
    note: "production input is pre-sorted by collectSemanticTimedUnits"
  });
  if (rescued !== null) failures += 1;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

(async () => {
  console.log("=== A/B mechanical comparison: split-then-correct vs split-and-correct ===");
  const runs = {};
  for (const fixture of FIXTURES) {
    runs[fixture.id] = await runFixtureComparison(fixture);
  }

  const baseUnits = runs.A.units;
  await runFallbackMatrix(baseUnits);
  await runAlignerStress(baseUnits);

  console.log("\n=== verdict table ===");
  for (const entry of rows) {
    console.log(
      `${entry.verdict.padEnd(4)}  [${entry.fixtureId}] ${entry.metric}\n      two-channel: ${entry.twoChannel}\n      merged:      ${entry.merged}` +
        (entry.note ? `\n      note: ${entry.note}` : "")
    );
  }

  console.log("\n--- segment dumps (per fixture) ---");
  for (const fixture of FIXTURES) {
    const run = runs[fixture.id];
    console.log(`\n[${fixture.id}] ${fixture.label}`);
    console.log("  two-channel:");
    for (const segment of run.two.segments) {
      console.log(`    ${segment.start} -> ${segment.end}  ${segment.sourceText}`);
    }
    console.log("  merged:");
    for (const segment of run.merged.segments || []) {
      console.log(`    ${segment.start} -> ${segment.end}  ${segment.sourceText}`);
    }
  }

  console.log("\n--- how to rerun against a real model ---");
  console.log("Both pipelines accept options.requestChat = async (messages, config, sourceText, taskId) => string.");
  console.log("Two-channel: prepareWordTimedSegmentsForCorrection(segments, sidecar, llmConfig, taskId, { requestChat }).");
  console.log("Merged:      splitAndCorrectSemanticUnits(units, llmConfig, taskId, { requestChat }).");
  console.log("Omit requestChat to use the configured real provider (requestSemanticSplitChat).");

  console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILURES`);
  process.exitCode = failures === 0 ? 0 : 1;
})().catch((error) => {
  console.error("harness error:", error);
  process.exitCode = 1;
});
