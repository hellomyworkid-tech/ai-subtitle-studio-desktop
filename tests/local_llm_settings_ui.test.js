// The LLM settings offer the local provider (first in the list): a model
// list with download / delete instead of the API key, base URL and model
// name fields, which mean nothing for a model running in the app itself.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

test("the settings page offers the local provider with a model list and download buttons", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html, /<option value="local">/);
  for (const id of ["localLlmModel", "downloadLocalLlmButton", "deleteLocalLlmButton", "localLlmStatus"]) {
    assert.match(html, new RegExp(`id="${id}"`));
  }
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  assert.match(app, /url: "\/api\/local-llm\/download", payload: \{ modelId: model\.id \}/);
  assert.match(html, /class="primary-button"[^>]+id="downloadLocalLlmButton"/);
  assert.match(html, /class="secondary-button danger-soft hidden"[^>]+id="localLlmStopButton"/);
  assert.match(app, /model: isLocalModelProvider\(provider\) \? getSelectedLocalLlmModelId\(\)/);
  assert.doesNotMatch(app, /11434/, "no leftover Ollama default");
});

// A model can be on disk without the engine (copied in by hand, or the
// engine folder removed): the button must then install the engine instead
// of sitting disabled because the model counts as downloaded.
test("the download button installs the engine when only the engine is missing", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const source = /function localLlmDownloadState\([\s\S]*?\n}\n/.exec(app);
  assert.ok(source, "localLlmDownloadState is defined at top level");
  const state = vm.runInNewContext(`(${source[0]})`);
  const model = { downloaded: true, partialBytes: 0 };
  assert.deepEqual({ ...state(model, false) }, { needed: true, label: "安装引擎" });
  assert.deepEqual({ ...state(model, true) }, { needed: false, label: "下载模型" });
  assert.deepEqual({ ...state({ downloaded: false, partialBytes: 0 }, true) }, { needed: true, label: "下载模型" });
  assert.deepEqual({ ...state({ downloaded: false, partialBytes: 5e8 }, false) }, { needed: true, label: "继续下载" });
});

// .settings-grid gives its labels and button rows a display of their own,
// which outranked the plain .hidden: with the local provider the API key,
// base URL and model fields (still holding the old Ollama values) stayed on
// screen, and with a cloud provider the local model list did. Measured in the
// page: those elements computed to grid/flex while marked hidden.
test("hidden settings rows stay hidden whatever display the grid gives them", () => {
  const css = fs.readFileSync(path.join(__dirname, "..", "styles.css"), "utf8");
  assert.match(css, /\.settings-grid \.hidden \{\s*display: none !important;\s*\}/);
});

test("unsupported local-LLM platforms are gated on runtime.supported in the settings UI", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  const renderFn = app.match(/function renderLocalLlmStatus\(\) \{[\s\S]*?\r?\n}\r?\n/)[0];
  const problemFn = app.match(/function getLocalLlmConfigProblem\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(renderFn, /runtime\?\.supported === false/);
  assert.match(problemFn, /runtime\?\.supported === false/);
});
