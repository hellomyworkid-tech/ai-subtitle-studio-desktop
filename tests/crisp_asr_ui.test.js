// Frontend UI contract for Cohere Transcribe 2.0 (CrispASR GGUF) in the ASR
// settings panel: mirrors local_llm_settings_ui.test.js so Cohere offers its
// own engine option, model picker, download/delete buttons, status text, and
// 409 crisp-asr-missing download guidance across single-file and batch flows.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

test("the ASR settings offer Cohere Transcribe 2.0 with a model list and download/delete buttons", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html, /<option value="cohere">/);
  for (const id of ["cohereAsrModel", "downloadCohereAsrButton", "deleteCohereAsrButton", "cohereAsrStatus"]) {
    assert.match(html, new RegExp(`id="${id}"`), `missing #${id} in index.html`);
  }
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  assert.match(app, /fetch\("\/api\/crisp-asr\/status"/);
  assert.match(app, /url: "\/api\/crisp-asr\/download", payload: \{ modelId: model\.id \}/);
  assert.match(html, /class="primary-button"[^>]+id="downloadCohereAsrButton"/);
  assert.match(html, /class="secondary-button danger-soft hidden"[^>]+id="cohereStopButton"/);
  assert.match(app, /fetch\("\/api\/crisp-asr\/delete"/);
  assert.match(app, /result\.errorKind === "crisp-asr-missing"/);
  assert.match(app, /cohereModel:\s*getSelectedCohereAsrModelId\(\)/);
});

test("cohereAsrDownloadState distinguishes model download, resume, and runtime-only install", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const source = /function cohereAsrDownloadState\([\s\S]*?\r?\n}\r?\n/.exec(app);
  assert.ok(source, "cohereAsrDownloadState is defined at top level");
  const state = vm.runInNewContext(`(${source[0]})`);
  const model = { downloaded: true, partialBytes: 0 };
  assert.deepEqual({ ...state(model, false) }, { needed: true, label: "安装引擎" });
  assert.deepEqual({ ...state(model, true) }, { needed: false, label: "下载模型" });
  assert.deepEqual({ ...state({ downloaded: false, partialBytes: 0 }, true) }, { needed: true, label: "下载模型" });
  assert.deepEqual({ ...state({ downloaded: false, partialBytes: 4e8 }, false) }, { needed: true, label: "继续下载" });
});

test("single-file and batch recognition skip Whisper/CUDA/XXL gates when Cohere handles the language", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const single = app.match(/async function transcribeAudio\([\s\S]*?\r?\n}\r?\n/)[0];
  const batch = app.match(/async function runBatchRecognize\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(single, /isCohereAsrSelectedAndSupported\(/);
  assert.match(single, /!usingFunAsr && !usingCohere/);
  assert.match(batch, /isCohereAsrSelectedAndSupported\(/);
  assert.match(batch, /!usingFunAsr && !usingCohere/);
  assert.match(batch, /ensureCohereAsrForTranscribe\(/);
});

test("unsupported Cohere ASR platforms are gated on runtime.supported in the settings UI", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const renderFn = app.match(/function renderCohereAsrStatus\(\) \{[\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(renderFn, /runtime\?\.supported === false/);
});
