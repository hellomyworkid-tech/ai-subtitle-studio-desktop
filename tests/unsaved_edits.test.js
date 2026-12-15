// Unsaved subtitle-table edits (P1-5). jsdom is not available, so the real
// functions are extracted from app.js and run against stubs, and the entry
// points are checked statically for the save/confirm guards.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");

function extractFunction(name) {
  const match = APP_SOURCE.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  assert.ok(match, `${name} not found in app.js`);
  return match[0];
}

function functionBody(name) {
  return extractFunction(name);
}

// Builds the dirty-state helpers + saveSubtitleEdits over a stub environment.
function loadEditingHelpers(env) {
  const names = [
    "setSubtitleEditsDirty",
    "ensureSubtitleEditsSaved",
    "confirmDiscardSubtitleEdits",
    "saveTranscriptEdits",
    "persistSubtitleEdits",
    "saveSubtitleEdits"
  ];
  const source = names.map(extractFunction).join("\n");
  const factory = new Function(
    "env",
    `let subtitleEditsDirty = false, subtitleEditRevision = 0, subtitleSaveInFlight = null;
    let editedCorrectedTranscriptFile = null;
    let currentTranscriptFile = env.currentTranscriptFile || null;
    let { saveSubtitlesButton, taskDetail, taskStatus, nextButton, targetLanguage, currentSubtitleSegments,
      batchItems, showAppConfirm, fetch, getSubtitleStyleSettings, getSelectedSubtitleFile, renderResultFiles,
      appendTaskLogLine, setWorkflowView, formatFetchError, reloadSavedSubtitleSegments } = env;
    let batchMode = env.batchMode, batchSelectedIndex = env.batchSelectedIndex, batchActive = Boolean(env.batchActive);
    let currentExportFile = null, currentJobId = "job-1", currentTranslatedFile = null, currentBilingualFile = null,
      currentTranslatedAssFile = null, currentBilingualAssFile = null, currentTranslatedVttFile = null,
      currentBilingualVttFile = null, currentStyledSubtitleFile = null, currentStage = env.currentStage || "translated";
    ${source}
    return {
      setSubtitleEditsDirty, ensureSubtitleEditsSaved, confirmDiscardSubtitleEdits, saveSubtitleEdits,
      isDirty: () => subtitleEditsDirty, stage: () => currentStage
    };`
  );
  return factory(env);
}

function stubEnv(overrides = {}) {
  const calls = { fetch: [], view: [], log: [], confirm: [] };
  const button = { disabled: false, textContent: "", title: "", classList: { toggled: {}, toggle(name, on) { this.toggled[name] = on; } } };
  const env = {
    calls,
    saveSubtitlesButton: button,
    taskDetail: { textContent: "" },
    taskStatus: { textContent: "" },
    nextButton: { textContent: "", disabled: true },
    targetLanguage: { value: "zh-CN" },
    currentSubtitleSegments: [{ id: 1, start: "00:00:01,000", end: "00:00:02,000", sourceText: "はい", translatedText: "好的" }],
    batchMode: false,
    batchSelectedIndex: -1,
    batchItems: [],
    showAppConfirm: async (options) => { calls.confirm.push(options); return false; },
    fetch: async (url, options) => {
      calls.fetch.push({ url, body: JSON.parse(options.body) });
      return { ok: true, json: async () => ({ saved: 1, translatedFile: "t.srt", bilingualFile: "b.srt" }) };
    },
    getSubtitleStyleSettings: () => ({}),
    getSelectedSubtitleFile: () => "b.ass",
    renderResultFiles: () => {},
    appendTaskLogLine: (line) => calls.log.push(line),
    setWorkflowView: (step) => calls.view.push(step),
    formatFetchError: (error) => String(error.message),
    reloadSavedSubtitleSegments: async () => {},
    ...overrides
  };
  return env;
}

test("ensureSubtitleEditsSaved: clean table does nothing, dirty table auto-saves without navigating", async () => {
  const env = stubEnv();
  const helpers = loadEditingHelpers(env);
  assert.equal(await helpers.ensureSubtitleEditsSaved(), true);
  assert.equal(env.calls.fetch.length, 0, "clean table must not save");

  helpers.setSubtitleEditsDirty(true);
  assert.equal(env.saveSubtitlesButton.classList.toggled["is-dirty"], true);
  assert.equal(await helpers.ensureSubtitleEditsSaved(), true);
  assert.equal(env.calls.fetch.length, 1);
  assert.equal(env.calls.fetch[0].url, "/api/save-subtitles");
  assert.equal(helpers.isDirty(), false);
  assert.equal(env.saveSubtitlesButton.classList.toggled["is-dirty"], false);
  assert.deepEqual(env.calls.view, [], "auto-save must not switch the workflow view");
  assert.equal(env.calls.log.length, 1, "auto-save is logged");
});

test("saveSubtitleEdits during a running batch keeps the batch's step and button", async () => {
  // Batch recognition shows the first finished item; saving its edits used
  // to jump the view to the translate step and enable the step button while
  // the other files were still being recognized.
  const env = stubEnv({ batchMode: true, batchActive: true, batchSelectedIndex: 0, batchItems: [{}] });
  const helpers = loadEditingHelpers(env);
  helpers.setSubtitleEditsDirty(true);
  assert.equal(await helpers.saveSubtitleEdits(), true);
  assert.deepEqual(env.calls.view, []);
  assert.equal(env.nextButton.disabled, true);
  assert.equal(helpers.isDirty(), false);
});

test("ensureSubtitleEditsSaved: a failed save blocks the action and keeps the edits dirty", async () => {
  const env = stubEnv({
    fetch: async () => ({ ok: false, json: async () => ({ error: "disk full" }) })
  });
  const helpers = loadEditingHelpers(env);
  helpers.setSubtitleEditsDirty(true);
  assert.equal(await helpers.ensureSubtitleEditsSaved(), false);
  assert.equal(helpers.isDirty(), true);
  assert.match(env.taskDetail.textContent, /自动保存/);
});

test("saveSubtitleEdits: manual save still navigates; source-only batch save does not mark the item translated", async () => {
  const manual = stubEnv();
  const helpers = loadEditingHelpers(manual);
  assert.equal(await helpers.saveSubtitleEdits(), true);
  assert.deepEqual(manual.calls.view, ["translate"]);

  const item = { translatedFile: "", bilingualFile: "" };
  const batch = stubEnv({
    batchMode: true,
    batchSelectedIndex: 0,
    batchItems: [item],
    currentStage: "transcribed",
    currentTranscriptFile: "data/transcripts/ep.srt",
    currentSubtitleSegments: [{ id: 1, start: "00:00:01,000", end: "00:00:02,000", sourceText: "はい", translatedText: "" }]
  });
  const batchHelpers = loadEditingHelpers(batch);
  assert.equal(await batchHelpers.saveSubtitleEdits({ auto: true }), true);
  assert.deepEqual(
    batch.calls.fetch.map((call) => call.url),
    ["/api/save-transcript"],
    "an untranslated table never writes translation deliverables"
  );
  assert.equal(batch.calls.fetch[0].body.file, "data/transcripts/ep.srt");
  assert.equal(item.translatedFile, "", "untranslated item must stay untranslated");
  assert.equal(item.bilingualFile, "");
});

test("confirmDiscardSubtitleEdits: only asks when there are unsaved edits", async () => {
  const env = stubEnv();
  const helpers = loadEditingHelpers(env);
  assert.equal(await helpers.confirmDiscardSubtitleEdits("重新翻译"), true);
  assert.equal(env.calls.confirm.length, 0);
  helpers.setSubtitleEditsDirty(true);
  assert.equal(await helpers.confirmDiscardSubtitleEdits("重新翻译"), false);
  assert.match(env.calls.confirm[0].message, /^重新翻译/);
});

test("entry points save or confirm before replacing the table", () => {
  const guardedBySave = ["exportVideo", "showBatchItem", "handleBatchPrimaryAction", "startBatchFromButton", "restoreJob", "loadVideo"];
  for (const name of guardedBySave) {
    const body = functionBody(name);
    const guard = body.indexOf("ensureSubtitleEditsSaved()");
    assert.ok(guard > 0, `${name} does not auto-save unsaved edits`);
  }
  // showBatchItem saves BEFORE it repoints current* at the new item.
  const showBatchItem = functionBody("showBatchItem");
  assert.ok(showBatchItem.indexOf("ensureSubtitleEditsSaved()") < showBatchItem.indexOf("batchSelectedIndex = index"));
  assert.match(functionBody("transcribeAudio"), /options\.force && !\(await confirmDiscardSubtitleEdits\(/);
  assert.match(functionBody("translateSubtitles"), /currentStage !== "transcribed" && !\(await confirmDiscardSubtitleEdits\(/);
  // Typing marks the table dirty; new content resets it.
  assert.match(functionBody("createEditableCell"), /setSubtitleEditsDirty\(true\)/);
  assert.match(functionBody("renderSubtitles"), /setSubtitleEditsDirty\(false\)/);
});
