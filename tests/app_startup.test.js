// app.js applies the saved settings at the top level, before the lines that
// bind the buttons, so an exception there leaves the whole page dead. With the
// local provider saved, applyModelSettings touched state declared further down
// the file (not initialized yet): "选择本地视频" had no click listener at all and
// the provider could not even be changed back. Only the launch after choosing
// the provider showed it: choosing it in a running page worked.
//
// These tests run the real script in a stub page for every kind of saved
// settings, so anything that throws during startup fails here.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const APP_SOURCE = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");

// An element that accepts anything: unknown properties are further stubs and
// calling one returns a stub. Listeners and assigned values are remembered.
function makeStub(page, name) {
  const state = { value: "", textContent: "", innerHTML: "", checked: false, disabled: false, hidden: false, dataset: {}, listeners: {}, classes: new Set() };
  const classList = {
    add: (...names) => names.forEach((item) => state.classes.add(item)),
    remove: (...names) => names.forEach((item) => state.classes.delete(item)),
    toggle: (item, force) => {
      const on = force === undefined ? !state.classes.has(item) : Boolean(force);
      if (on) {
        state.classes.add(item);
      } else {
        state.classes.delete(item);
      }
      return on;
    },
    contains: (item) => state.classes.has(item)
  };
  const known = {
    classList,
    addEventListener: (type, listener) => {
      (state.listeners[type] ||= []).push(listener);
    },
    removeEventListener: () => {},
    querySelector: (selector) => page.element(`${name} ${selector}`),
    querySelectorAll: () => [],
    closest: (selector) => page.element(`${name} < ${selector}`),
    options: [],
    children: [],
    childNodes: [],
    files: []
  };
  const stub = new Proxy(function stubTarget() {}, {
    get(_target, prop) {
      if (prop === Symbol.toPrimitive) {
        return () => "";
      }
      if (prop === Symbol.iterator) {
        return function* empty() {};
      }
      if (prop === "then") {
        return undefined;
      }
      if (prop in known) {
        return known[prop];
      }
      if (prop in state) {
        return state[prop];
      }
      if (typeof prop === "symbol") {
        return undefined;
      }
      const child = makeStub(page, `${name}.${prop}`);
      known[prop] = child;
      return child;
    },
    set(_target, prop, value) {
      state[prop] = value;
      return true;
    },
    has() {
      return true;
    },
    apply() {
      return makeStub(page, `${name}()`);
    },
    construct() {
      return makeStub(page, `new ${name}`);
    }
  });
  page.states.set(stub, state);
  return stub;
}

function startPage({ savedSettings = null, savedAsrSettings = null, bridge = undefined, responses = {} } = {}) {
  const page = {
    windowEvents: {},
    elements: new Map(),
    states: new WeakMap(),
    element(selector) {
      if (!page.elements.has(selector)) {
        page.elements.set(selector, makeStub(page, selector));
      }
      return page.elements.get(selector);
    },
    listeners(selector) {
      return page.states.get(page.element(selector)).listeners;
    }
  };
  const storage = new Map();
  if (savedSettings) {
    storage.set("aiSubtitleModelSettings", JSON.stringify(savedSettings));
  }
  if (savedAsrSettings) {
    storage.set("aiSubtitleAsrSettings", JSON.stringify(savedAsrSettings));
  }
  const noop = () => 0;
  const quietConsole = { log: noop, info: noop, warn: noop, error: noop, debug: noop };
  class Observer {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  const sandbox = {
    console: quietConsole,
    document: {
      querySelector: (selector) => page.element(selector),
      querySelectorAll: () => [],
      getElementById: (id) => page.element(`#${id}`),
      createElement: (tag) => makeStub(page, `<${tag}>`),
      addEventListener: noop,
      removeEventListener: noop,
      body: makeStub(page, "body"),
      documentElement: makeStub(page, "html"),
      activeElement: null
    },
    localStorage: {
      getItem: (key) => (storage.has(key) ? storage.get(key) : null),
      setItem: (key, value) => storage.set(key, String(value)),
      removeItem: (key) => storage.delete(key)
    },
    // Requests without a canned response never answer.
    fetch: (url) => {
      const route = String(url).split("?")[0];
      return route in responses
        ? Promise.resolve({ ok: true, status: 200, json: async () => responses[route] })
        : new Promise(() => {});
    },
    setTimeout: noop,
    clearTimeout: noop,
    setInterval: noop,
    clearInterval: noop,
    requestAnimationFrame: noop,
    cancelAnimationFrame: noop,
    addEventListener: (name,fn) => (page.windowEvents[name] ||= []).push(fn),
    removeEventListener: noop,
    matchMedia: () => ({ matches: false, addEventListener: noop, removeEventListener: noop }),
    getComputedStyle: () => makeStub(page, "computedStyle"),
    navigator: { platform: "MacIntel", userAgent: "node-test", language: "zh-CN" },
    location: { search: "?token=test", href: "http://127.0.0.1:5177/?token=test", origin: "http://127.0.0.1:5177", pathname: "/", hash: "" },
    history: { replaceState: noop, pushState: noop },
    performance: { now: () => 0 },
    ResizeObserver: Observer,
    IntersectionObserver: Observer,
    MutationObserver: Observer,
    URL,
    URLSearchParams,
    Headers,
    AbortController,
    AbortSignal,
    TextDecoder,
    TextEncoder,
    btoa,
    atob,
    Intl,
    subtitleBridge: bridge
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(APP_SOURCE, sandbox, { filename: "app.js" });
  return { page, sandbox };
}

const OLD_OLLAMA_LOCAL = {
  provider: "local",
  apiKey: "",
  noApiKey: true,
  baseUrl: "http://127.0.0.1:11434/v1",
  model: "qwen2.5:7b",
  targetLanguage: "zh-CN",
  batchSize: 10,
  correctionMode: "standard",
  glossary: "",
  skipMusicTranslation: false
};

const SAVED_SETTINGS = {
  "no saved settings": null,
  "the old Ollama-style local settings": OLD_OLLAMA_LOCAL,
  "a catalog local model": { ...OLD_OLLAMA_LOCAL, baseUrl: "", model: "hy-mt2-7b" },
  "a cloud provider": { provider: "gemini", apiKey: "k", baseUrl: "https://generativelanguage.googleapis.com/v1beta", model: "gemini-3-flash-preview", targetLanguage: "zh-CN", batchSize: 10 },
  "an endpoint without a key": { provider: "openai-compatible", noApiKey: true, baseUrl: "http://127.0.0.1:8000/v1", model: "m" }
};

for (const [label, savedSettings] of Object.entries(SAVED_SETTINGS)) {
  test(`the page starts and its buttons are bound with ${label}`, () => {
    const { page } = startPage({ savedSettings });
    for (const button of ["#chooseButton", "#llmProvider"]) {
      assert.ok(page.listeners(button).click?.length || page.listeners(button).change?.length, `${button} has no listener`);
    }
    assert.equal(page.listeners("#chooseButton").click.length, 1);
  });
}

test("with the local provider saved, 选择本地视频 opens the desktop picker", async () => {
  let picks = 0;
  const bridge = new Proxy({}, {
    get(_target, prop) {
      if (prop === "chooseVideo") {
        return async () => {
          picks += 1;
          return null;
        };
      }
      // Other bridge calls are not part of this check.
      return undefined;
    }
  });
  const { page } = startPage({ savedSettings: OLD_OLLAMA_LOCAL, bridge });
  await page.listeners("#chooseButton").click[0]();
  assert.equal(picks, 1);
});

test("the local provider's fields show after a launch with it saved", () => {
  const { page } = startPage({ savedSettings: OLD_OLLAMA_LOCAL });
  assert.equal(page.element("#llmProvider").value, "local");
});

function localStatus({ downloaded = true, runtimeInstalled = true } = {}) {
  return {
    ok: true,
    runtime: { supported: true, installed: runtimeInstalled, build: "b12020", downloadBytes: 16509249 },
    models: [
      { id: "hy-mt2-7b", label: "Hy-MT2 7B（标准）", description: "d", memoryHint: "m", bytes: 4624648896, memoryGb: 8, protocol: "hy-mt", recommended: false, downloaded, partialBytes: 0 },
      { id: "hy-mt2-30b-a3b", label: "Hy-MT2 30B-A3B（高质量）", description: "d", memoryHint: "m", bytes: 18236702880, memoryGb: 24, protocol: "hy-mt", recommended: true, downloaded, partialBytes: 0 }
    ],
    server: { running: false, modelId: "" },
    totalMemoryGb: 36
  };
}

async function settle() {
  for (let round = 0; round < 5; round += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

test("after a launch the model list fills in and an old local model moves to the suggested one", async () => {
  const { page, sandbox } = startPage({
    savedSettings: OLD_OLLAMA_LOCAL,
    responses: { "/api/local-llm/status": localStatus(), "/api/model-settings": { ok: true, settings: OLD_OLLAMA_LOCAL } }
  });
  await settle();
  assert.match(page.element("#localLlmModel").innerHTML, /Hy-MT2 30B-A3B（高质量）.*已下载/);
  const settings = vm.runInContext("getModelSettings()", sandbox);
  assert.equal(settings.provider, "local");
  assert.equal(settings.model, "hy-mt2-30b-a3b");
  assert.equal(settings.baseUrl, "", "the old Ollama address is gone");
  assert.equal(vm.runInContext("getModelConfigProblem()", sandbox), "");
});

test("a saved catalog model stays selected after a launch", async () => {
  const saved = { ...OLD_OLLAMA_LOCAL, baseUrl: "", model: "hy-mt2-7b" };
  const { sandbox } = startPage({
    savedSettings: saved,
    responses: { "/api/local-llm/status": localStatus(), "/api/model-settings": { ok: true, settings: saved } }
  });
  await settle();
  assert.equal(vm.runInContext("getModelSettings().model", sandbox), "hy-mt2-7b");
});

test("a launch with the local provider and no model on disk asks for the download", async () => {
  const { page, sandbox } = startPage({
    savedSettings: OLD_OLLAMA_LOCAL,
    responses: { "/api/local-llm/status": localStatus({ downloaded: false, runtimeInstalled: false }) }
  });
  await settle();
  assert.match(vm.runInContext("getModelConfigProblem()", sandbox), /还没有下载，请点下方的「下载模型」/);
  assert.equal(page.element("#downloadLocalLlmButton").disabled, false);
  assert.equal(page.element("#downloadLocalLlmButton").textContent, "下载模型");
});

test("a separate correction profile is opt-in and never leaks into translation", async()=>{
  const {page,sandbox}=startPage();
  const run=s=>vm.runInContext(s,sandbox);
  run('applyModelSettings({provider:"local", model:"hy-mt2-7b", correctionMode:"standard",providerProfiles:{gemini:{provider:"gemini",model:"demo",baseUrl:"https://example.invalid",apiKey:"only-correction"}}})');
  assert.equal(run("correctionSettings(getModelSettings()).provider"),"local");
  run('correctionProvider.value="gemini"; updateCorrectionFields()');
  assert.equal(page.element("#asrCorrectionMode").disabled,false);
  assert.equal(run("modelSettingsSnapshot().correctionProvider"),"gemini");
  assert.equal(run("correctionSettings(getModelSettings()).apiKey"),"only-correction");
  assert.ok(!run('JSON.stringify(getModelSettings()).includes("only-correction")'));
  run('asrCorrectionMode.value="off"');
  assert.equal(run("correctionSettings(getModelSettings()).provider"),"local");
});

test("the correction setting is greyed out with the local provider, usable otherwise", () => {
  const local = startPage({ savedSettings: OLD_OLLAMA_LOCAL });
  assert.equal(local.page.element("#asrCorrectionMode").disabled, true);
  const cloud = startPage({ savedSettings: SAVED_SETTINGS["a cloud provider"] });
  assert.equal(cloud.page.element("#asrCorrectionMode").disabled, false);
});

function cohereStatus({ downloaded = true, runtimeInstalled = true } = {}) {
  return {
    ok: true,
    runtime: {
      supported: true,
      installed: runtimeInstalled,
      allVariantsInstalled: runtimeInstalled,
      version: "v0.8.57",
      preferredBackend: "metal",
      downloadBytes: 19327460,
      missingDownloadBytes: runtimeInstalled ? 0 : 19327460
    },
    models: [
      { id: "cohere-2-q5_k", label: "Cohere Transcribe 2.0 Q5_K（推荐，高准）", description: "d", memoryHint: "m", bytes: 1517371360, memoryGb: 4, recommended: true, downloaded, partialBytes: 0 },
      { id: "cohere-2-q4_k", label: "Cohere Transcribe 2.0 Q4_K（均衡 / 核显）", description: "d", memoryHint: "m", bytes: 1251917792, memoryGb: 3, recommended: false, downloaded, partialBytes: 0 }
    ],
    supportedLanguages: ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"],
    defaultModelId: "cohere-2-q5_k"
  };
}

test("the page starts cleanly with Cohere ASR saved, binds buttons, and keeps the saved Cohere model", async () => {
  const savedAsr = { chineseEngine: "cohere", cohereModel: "cohere-2-q4_k", language: "auto" };
  const { page, sandbox } = startPage({
    savedSettings: OLD_OLLAMA_LOCAL,
    savedAsrSettings: savedAsr,
    responses: {
      "/api/crisp-asr/status": cohereStatus(),
      "/api/local-llm/status": localStatus(),
      "/api/app-settings": { ok: true, settings: { asr: savedAsr } }
    }
  });
  for (const button of ["#chooseButton", "#asrChineseEngine", "#cohereAsrModel", "#downloadCohereAsrButton"]) {
    assert.ok(page.listeners(button).click?.length || page.listeners(button).change?.length, `${button} has no listener`);
  }
  await settle();
  assert.equal(page.element("#asrChineseEngine").value, "cohere");
  assert.match(page.element("#cohereAsrModel").innerHTML, /Q5_K · 1\.5 GB · 推荐 · 已下载/);
  assert.doesNotMatch(page.element("#cohereAsrModel").innerHTML, /推荐.*推荐/);
  assert.equal(vm.runInContext("getAsrSettings().cohereModel", sandbox), "cohere-2-q4_k");
  assert.equal(page.element("#downloadCohereAsrButton").disabled, true);
});

function assertEngineLabels(page, expected) {
  const top = page.element("#topbarEngineLabel").textContent;
  assert.match(top, expected);
  assert.equal(page.element("#footerEngineSummary").textContent, top);
}

test("engine labels track a late Cohere check, the selected model and recovery after a failed refresh", async () => {
  const asr = { chineseEngine: "cohere", cohereModel: "cohere-2-q5_k", language: "auto" };
  const { page, sandbox } = startPage({ savedAsrSettings: asr, responses: {
    "/api/app-settings": { ok: true, settings: { asr } }
  } });
  await settle();
  assertEngineLabels(page, /Cohere 检测中/);
  const status = cohereStatus();
  status.models[1].downloaded = false;
  sandbox.fetch = async () => ({ ok: true, json: async () => status });
  await sandbox.refreshCohereAsrStatus();
  assertEngineLabels(page, /Q5_K 已下载/);
  assert.match(page.element("#cohereAsrStatus").textContent, /模型与引擎已就绪/);
  page.element("#cohereAsrModel").value = status.models[1].id;
  page.listeners("#cohereAsrModel").change[0]();
  assertEngineLabels(page, /Q4_K 未下载/);
  status.models[1].partialBytes = 1024;
  await sandbox.refreshCohereAsrStatus();
  assertEngineLabels(page, /Q4_K 部分下载/);
  status.models[1].downloaded = true;
  status.runtime.installed = false;
  await sandbox.refreshCohereAsrStatus();
  assertEngineLabels(page, /Q4_K 待装引擎/);
  sandbox.fetch = async () => ({ ok: false, json: async () => ({ error: "检测异常" }) });
  await sandbox.refreshCohereAsrStatus();
  assertEngineLabels(page, /Cohere 检测失败/);
  assert.equal(page.element("#cohereAsrModel").innerHTML, "");
  let stale;
  sandbox.fetch = () => new Promise(resolve => { stale = resolve; });
  const first = sandbox.refreshCohereAsrStatus();
  sandbox.fetch = async () => ({ ok: true, json: async () => cohereStatus() });
  await sandbox.refreshCohereAsrStatus();
  stale({ ok: true, json: async () => cohereStatus({ downloaded: false }) });
  await first;
  assertEngineLabels(page, /Q4_K 已下载/);
});

test("Paraformer shows its installed version, upgrade action and repair state", async () => {
  const asr = { chineseEngine: "funasr", language: "zh" };
  const status = { ok: true, ready: false, version: "1.4.30", target: "1.5.0" };
  const { page, sandbox } = startPage({ savedAsrSettings: asr, responses: {
    "/api/app-settings": { ok: true, settings: { asr } }, "/api/funasr/status": status
  } });
  await settle();
  const button = page.element("#installFunRuntime");
  assertEngineLabels(page, /Paraformer-zh · 环境待更新/);
  assert.match(page.element("#funRuntimeState").textContent, /1\.4\.30.*待更新/);
  assert.equal(button.textContent, "更新至 1.5.0");
  assert.equal(button.disabled, false);
  status.version = status.target;
  await sandbox.refreshFunRuntime();
  assert.equal(button.textContent, "修复环境");
  assertEngineLabels(page, /Paraformer-zh · 环境待修复/);
  status.ready = true;
  await sandbox.refreshFunRuntime();
  assert.equal(button.disabled, true);
  assert.match(page.element("#funRuntimeState").textContent, /1\.5\.0.*已就绪/);
  assertEngineLabels(page, /Paraformer-zh · 环境已就绪/);
});

test("Cohere displays the preferred local GPU, keeps its own choice and handles device changes", async () => {
  const status = cohereStatus();
  status.runtime.preferredBackend = "vulkan:1";
  status.runtime.devices = [
    { backend: "vulkan", index: 0, name: "Intel(R) Arc(TM) Graphics (Intel Corporation)", uma: true },
    { backend: "vulkan", index: 1, name: "NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA)", uma: false }
  ];
  const { page, sandbox } = startPage({
    savedAsrSettings: { chineseEngine: "cohere", cohereDevice: "gpu", device: "cuda" },
    responses: { "/api/crisp-asr/status": status }
  });
  await settle();
  const device = page.element("#cohereDevice");
  const option = device.querySelector('option[value="gpu"]');
  const note = page.element("#cohereDeviceStatus");
  const settings = () => vm.runInContext("recognitionSettings()", sandbox);
  assert.equal(option.textContent, "GPU（Vulkan · RTX 4060）");
  assert.equal(option.disabled, false);
  assert.equal(note.classList.contains("ok"), true);
  assert.equal(settings().device, "gpu");
  assert.equal(page.element("#asrDeviceField").classList.contains("hidden"), true);
  page.element("#asrChineseEngine").value = "whisper";
  await page.listeners("#asrChineseEngine").change[0]();
  assert.equal(settings().device, "cuda");
  page.element("#asrChineseEngine").value = "cohere";
  await page.listeners("#asrChineseEngine").change[0]();
  assert.equal(settings().device, "gpu");
  status.runtime.devices = [];
  status.runtime.preferredBackend = "cpu";
  await sandbox.refreshCohereAsrStatus();
  assert.equal(option.disabled, true);
  assert.equal(note.classList.contains("error"), true);
  assert.equal(sandbox.recognitionRequirement().target, device);
  device.value = "auto";
  page.listeners("#cohereDevice").change[0]();
  assert.match(note.textContent, /将使用 CPU/);
  assert.equal(sandbox.recognitionRequirement(), null);
  status.runtime.devices = [{ backend: "vulkan", index: 0, name: "AMD Radeon RX 7800 XT" }];
  status.runtime.preferredBackend = "vulkan:0";
  await sandbox.refreshCohereAsrStatus();
  assert.match(note.textContent, /GPU 加速已就绪.*Radeon RX 7800 XT/);
  assert.equal(option.disabled, false);
  status.runtime.devices = [{ backend: "metal", index: 0, name: "Apple Silicon Metal GPU" }];
  status.runtime.preferredBackend = "metal";
  await sandbox.refreshCohereAsrStatus();
  assert.match(note.textContent, /优先尝试 Metal/);
  assert.doesNotMatch(note.textContent, /已就绪/);
  device.value = "gpu";
  page.listeners("#cohereDevice").change[0]();
  assert.match(note.textContent, /检查 Metal.*无法加速时停止/);
  device.value = "cpu";
  page.listeners("#cohereDevice").change[0]();
  assert.equal(settings().device, "cpu");
  assert.equal(note.classList.contains("ok"), false);
  assert.match(note.textContent, /已选择 CPU/);
});

test("a launch with Cohere ASR and no downloaded model enables download and does not nag for Whisper", async () => {
  const savedAsr = { chineseEngine: "cohere", cohereModel: "cohere-2-q5_k", language: "ja" };
  const { page } = startPage({
    savedAsrSettings: savedAsr,
    responses: {
      "/api/crisp-asr/status": cohereStatus({ downloaded: false, runtimeInstalled: false })
    }
  });
  await settle();
  assert.equal(page.element("#downloadCohereAsrButton").disabled, false);
  assert.equal(page.element("#downloadCohereAsrButton").textContent, "下载模型");
  assert.match(page.element("#cohereAsrModel").innerHTML, /Q5_K · 1\.5 GB · 推荐 · 未下载/);
  assert.match(page.element("#cohereAsrStatus").textContent, /一并安装 CrispASR/);
  assert.match(page.element("#cohereDeviceStatus").textContent, /安装 CrispASR/);
});

test("the environment shortcut follows Settings, opens the runtime panel and refreshes both probes", async () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html.slice(0, html.indexOf("</header>")), /id="modelSettingsButton"[\s\S]+id="envHealthButton"/);
  assert.equal(html.match(/id="envHealthButton"/g).length, 1);
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/cuda-status": { hasNvidiaGpu: true, cudaInstalled: false }
  } });
  const button = page.element("#envHealthButton");
  assert.equal(button.dataset.tone, "checking");
  await settle();
  const responses = {
    "/api/ffmpeg-status": { installed: true },
    "/api/cuda-status": { supported: true, hasNvidiaGpu: false }
  };
  sandbox.fetch = async url => ({ ok: true, json: async () => responses[url] });
  page.listeners("#envHealthButton").click[0]();
  await settle();
  assert.equal(vm.runInContext("settingsDrawerOpen", sandbox), true);
  assert.equal(button.dataset.tone, "ready");
  assert.match(button.title, /已就绪/);
  assert.equal(page.element("#installFfmpegButton").disabled, true);
  responses["/api/cuda-status"] = { hasNvidiaGpu: true, cudaInstalled: false };
  await sandbox.refreshCudaStatus();
  assert.equal(button.dataset.tone, "warning");
  assert.match(button.title, /CPU/);
  page.element("#asrDevice").value = "cuda";
  sandbox.renderEnvironment();
  assert.equal(button.dataset.tone, "error");
  page.element("#asrDevice").value = "cpu";
  sandbox.renderEnvironment();
  assert.equal(button.dataset.tone, "ready");
});

test("missing FFmpeg is actionable before extraction and export, without blocking cached audio or subtitle editing", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/health": { ffmpeg: false }, "/api/ffmpeg-status": { installed: false }
  } });
  const run = expression => vm.runInContext(expression, sandbox);
  const hint = page.element("#stepEnvironment");
  await settle();
  assert.equal(page.element("#envHealthButton").dataset.tone, "error");
  assert.equal(hint.classList.contains("hidden"), true);
  run('selectedFile = { name: "clip.mp4" }; setWorkflowView("extract")');
  assert.equal(hint.classList.contains("hidden"), false);
  assert.match(page.element("#stepEnvironmentMessage").textContent, /提取.*FFmpeg/);
  assert.equal(page.element("#audioStageState").textContent, "待安装");
  assert.match(page.element("#audioStageStatus").textContent, /未检测到 FFmpeg/);
  sandbox.setFfmpegUi("ready");
  assert.equal(page.element("#audioStageState").textContent, "已就绪");
  assert.equal(hint.classList.contains("hidden"), true);
  sandbox.setFfmpegUi("missing");
  await sandbox.handlePrimaryAction();
  await settle();
  assert.equal(run("settingsDrawerOpen && !activeTaskController"), true);
  assert.equal(page.element("#installFfmpegButton").disabled, false);
  run('closeModelSettings(); currentJobId = "audio"; setWorkflowView("transcribe")');
  assert.equal(hint.classList.contains("hidden"), true);
  run('currentStage = "translated"; setWorkflowView("translate")');
  assert.equal(hint.classList.contains("hidden"), true);
  run('setWorkflowView("export")');
  assert.match(page.element("#stepEnvironmentMessage").textContent, /压制.*FFmpeg/);
  page.listeners("#stepEnvironmentAction").click[0]();
  await settle();
  assert.equal(run("settingsDrawerOpen"), true);
  sandbox.setFfmpegUi("ready");
  assert.equal(hint.classList.contains("hidden"), true);
});

test("the recognition hint follows the selected engine, language and dependencies", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/health": { ffmpeg: true },
    "/api/asr-models": { models: [] },
    "/api/xxl-engine/status": { installed: false, supported: true },
    "/api/denoise-status": { installed: false },
    "/api/cuda-status": { hasNvidiaGpu: false },
    "/api/crisp-asr/status": cohereStatus()
  } });
  const run = expression => vm.runInContext(expression, sandbox);
  await settle();
  run('selectedFile = { name: "clip.mp4" }; setWorkflowView("extract")');
  assert.match(page.element("#topbarEngineLabel").textContent, /Whisper 未下载/);
  assert.equal(run("stepRequirement().target === asrModel"), true);
  let focused = false;
  page.element("#asrModel").focus = () => { focused = true; };
  page.listeners("#stepEnvironmentAction").click[0]();
  assert.equal(focused, true);
  run('asrChineseEngine.value = "cohere"; asrLanguage.value = "ja"');
  assert.equal(run("stepRequirement()"), null);
  run('asrChineseEngine.value = "funasr"; asrLanguage.value = "zh"');
  assert.equal(run("stepRequirement()"), null);
  run('asrLanguage.value = "en"');
  assert.equal(run("stepRequirement().target === asrModel"), true);
  await sandbox.refreshAsrModels([{ id: "base", label: "base", downloaded: true }]);
  assert.equal(run("stepRequirement().target === downloadXxlEngineButton"), true);
  run('latestXxlEngineStatus = { supported: false }; asrDevice.value = "cuda"');
  assert.equal(run("stepRequirement().target === asrDevice"), true);
  run('asrDevice.value = "auto"; asrDenoiseMode.value = "mdx-net"');
  assert.equal(run("stepRequirement().target === asrDenoiseMode"), true);
  run('denoiseInstalled = true; renderEnvironment()');
  assert.equal(page.element("#stepEnvironment").classList.contains("hidden"), true);
});

test("batch jobs check FFmpeg only for files that need extraction and for video export", async () => {
  const { sandbox } = startPage({ responses: { "/api/ffmpeg-status": { installed: false } } });
  const run = expression => vm.runInContext(expression, sandbox);
  run('batchMode = true; batchItems = [{ jobId: "1", transcriptFile: "1.srt", translatedFile: "t.srt" }, {}]; setFfmpegUi("missing")');
  await sandbox.runBatchRecognize();
  await settle();
  assert.equal(run("settingsDrawerOpen && !batchActive"), true);
  run('closeModelSettings(); batchItems[1].jobId = "2"');
  assert.equal(sandbox.batchNeedsExtraction(), false);
  assert.equal((await sandbox.runExportPreflight()).ok, false);
  await sandbox.runBatchExport();
  await settle();
  assert.equal(run("settingsDrawerOpen && !batchActive"), true);
  sandbox.setFfmpegUi("ready");
  assert.equal((await sandbox.runExportPreflight()).ok, true);
});

test("a late or failed environment check never replaces a newer result or claims a missing installation", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null }, "/api/cuda-status": { hasNvidiaGpu: false }
  } });
  await settle();
  let finish;
  sandbox.fetch = () => new Promise(resolve => { finish = resolve; });
  const late = sandbox.checkServer();
  sandbox.fetch = async () => ({ ok: true, json: async () => ({ installed: true }) });
  await sandbox.refreshFfmpegStatus();
  finish({ ok: true, json: async () => ({ ffmpeg: false }) });
  await late;
  assert.equal(page.element("#envHealthButton").dataset.tone, "ready");
  sandbox.fetch = async () => { throw new Error("offline"); };
  await sandbox.refreshFfmpegStatus();
  assert.equal(page.element("#envHealthButton").dataset.tone, "error");
  assert.match(page.element("#runtimeSummary").textContent, /无法检测/);
  assert.equal(page.element("#installFfmpegButton").disabled, true);
});

test("the engine is selected first and only the effective engine's model is offered", async () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const picker = html.match(/<select[^>]*id="asrChineseEngine"[^>]*>([\s\S]*?)<\/select>/)[1];
  assert.deepEqual([...picker.matchAll(/<option value="([^"]+)"/g)].map(match => match[1]).sort(),
    ["cohere", "funasr", "whisper"]);
  for (const model of ['id="asrModel"', 'id="cohereAsrModel"', 'class="asr-fixed-model"']) {
    assert.ok(html.indexOf('id="asrChineseEngine"') < html.indexOf(model));
  }
  assert.doesNotMatch(html, /id="downloadAsrModel"|Whisper Model/);
  for (const id of ["downloadAsrButton", "downloadXxlEngineButton"]) {
    const button = html.match(new RegExp(`<button[^>]*id="${id}"[^>]*>`))[0];
    assert.match(button, /class="primary-button"/);
  }
  const { page, sandbox } = startPage({ responses: { "/api/crisp-asr/status": cohereStatus() } });
  await settle();
  const run = expression => vm.runInContext(expression, sandbox);
  const fields = ["whisper", "cohere", "funasr"].map(key => "." + key + "-asr-field");
  sandbox.document.querySelectorAll = name => fields.includes(name) ? [page.element(name)] : [];
  sandbox.showAppConfirm = async () => true;
  const choose = async engine => {
    page.element("#asrChineseEngine").value = engine;
    await page.listeners("#asrChineseEngine").change[0]();
  };
  const visible = () => fields.filter(name => !page.element(name).classList.contains("hidden"));
  page.element("#asrDenoiseMode").value = "mdx-net";
  await choose("funasr");
  assert.deepEqual(visible(), [".funasr-asr-field"]);
  assert.equal(run("recognitionSettings().denoiseMode"), "off");
  assert.equal(page.element("#asrDeviceField").classList.contains("hidden"), true);
  assert.equal(page.element("#funAsrAutoHint").hidden, false);
  page.element("#asrLanguage").value = "en";
  page.listeners("#asrLanguage").change[0]();
  assert.deepEqual(visible(), [".whisper-asr-field"]);
  assert.match(page.element("#asrChineseEngineHint").textContent, /本次将使用 Whisper/);
  assert.equal(run("recognitionSettings().denoiseMode"), "mdx-net");
  await choose("cohere");
  assert.deepEqual(visible(), [".cohere-asr-field"]);
  assert.equal(page.element("#asrChineseEngineHint").hidden, true);
  sandbox.showAppConfirm = async () => false;
  await choose("funasr");
  assert.equal(page.element("#asrChineseEngine").value, "cohere");
  assert.deepEqual(visible(), [".cohere-asr-field"]);
  await choose("whisper");
  assert.deepEqual(visible(), [".whisper-asr-field"]);
});

test("the unified Whisper picker prefers a local model, then a recommendation, and gates the selected model only", async () => {
  const { page, sandbox } = startPage();
  const models = [
    { id: "base", label: "base", downloaded: false },
    { id: "large-v3", label: "large-v3", recommended: true, downloaded: false }
  ];
  const picker = page.element("#asrModel");
  await sandbox.refreshAsrModels(models);
  assert.equal(picker.value, "large-v3");
  assert.equal(page.element("#deleteAsrModelButton").hidden, true);
  const local = startPage();
  await local.sandbox.refreshAsrModels([{ ...models[0], downloaded: true }, models[1]]);
  const localPicker = local.page.element("#asrModel");
  assert.equal(localPicker.value, "base");
  assert.equal(local.page.element("#downloadAsrButton").hidden, true);
  localPicker.value = "large-v3";
  local.page.listeners("#asrModel").change[0]();
  assert.equal(local.page.element("#downloadAsrButton").hidden, false);
  assert.equal(local.page.element("#deleteAsrModelButton").hidden, true);
  assert.equal(local.sandbox.whisperModelReady(), false);
  assert.match(local.sandbox.recognitionRequirement().message, /large-v3/);
  assertEngineLabels(local.page, /large-v3 未下载/);
  vm.runInContext('currentJobId = "audio"; currentStage = "audio-extracted"', local.sandbox);
  await local.sandbox.transcribeAudio();
  assert.match(local.page.element("#taskDetail").textContent, /large-v3/);
  await local.sandbox.refreshAsrModels([{ ...models[0], downloaded: true }, models[1]]);
  assert.equal(localPicker.value, "large-v3");
  localPicker.value = "base";
  local.page.listeners("#asrModel").change[0]();
  assert.equal(local.sandbox.whisperModelReady(), true);
  assert.equal(local.page.element("#deleteAsrModelButton").hidden, false);
  assertEngineLabels(local.page, /base 已下载/);
  local.sandbox.fetch = async () => ({ ok: false, json: async () => ({ error: "检测异常" }) });
  await local.sandbox.refreshAsrModels();
  assertEngineLabels(local.page, /Whisper 检测失败/);
  assert.equal(local.page.element("#downloadAsrButton").disabled, true);
  await local.sandbox.refreshAsrModels([{ ...models[0], downloaded: true }]);
  assertEngineLabels(local.page, /base 已下载/);
});

test("previous defaults do not displace installed models on launch or after settings arrive", async () => {
  const savedAsrSettings = { model: "tiny", cohereModel: "cohere-2-q5_k", chineseEngine: "cohere" };
  const status = cohereStatus();
  status.models[0].downloaded = false;
  const { page, sandbox } = startPage({
    savedAsrSettings,
    responses: {
      "/api/asr-models": { models: [
        { id: "tiny", label: "tiny", downloaded: false },
        { id: "base", label: "base", downloaded: true }
      ] },
      "/api/crisp-asr/status": status
    }
  });
  await settle();
  const checkLocal = () => {
    assert.equal(page.element("#asrModel").value, "base");
    assert.equal(page.element("#cohereAsrModel").value, "cohere-2-q4_k");
  };
  checkLocal();
  sandbox.applyAsrSettings(savedAsrSettings);
  checkLocal();
  page.element("#cohereAsrModel").value = "cohere-2-q5_k";
  page.listeners("#cohereAsrModel").change[0]();
  await sandbox.refreshCohereAsrStatus();
  assert.equal(page.element("#cohereAsrModel").value, "cohere-2-q5_k");
  assert.equal(page.element("#downloadCohereAsrButton").hidden, false);
});

test("a Cohere button click downloads the selected non-default variant, even after switching engines", async () => {
  const status = cohereStatus({ downloaded: false, runtimeInstalled: false });
  const { page, sandbox } = startPage({ savedAsrSettings: { chineseEngine: "cohere" },
    responses: { "/api/crisp-asr/status": status } });
  await settle();
  page.element("#cohereAsrModel").value = "cohere-2-q4_k";
  page.listeners("#cohereAsrModel").change[0]();
  for (const engine of ["whisper", "cohere"]) {
    page.element("#asrChineseEngine").value = engine;
    await page.listeners("#asrChineseEngine").change[0]();
  }
  let prompt, requested;
  sandbox.showAppConfirm = async opts => { prompt = opts.message; return true; };
  sandbox.fetch = async (url, init) => {
    if (url === "/api/crisp-asr/download") {
      requested = JSON.parse(init.body).modelId;
      return { ok: true, json: async () => ({ ok: true }) };
    }
    return { ok: true, json: async () => cohereStatus() };
  };
  await page.listeners("#downloadCohereAsrButton").click[0]({ type: "click" });
  assert.equal(requested, "cohere-2-q4_k");
  assert.match(prompt, /Q4_K/);
  assert.equal(page.element("#cohereAsrModel").value, requested);
  assert.equal(page.element("#downloadCohereAsrButton").hidden, true);
  assert.equal(page.element("#deleteCohereAsrButton").hidden, false);
  assert.match(page.element("#cohereAsrStatus").textContent, /已就绪/);
});

for (const [name, button, stop, status, endpoint, picker] of [
  ["CAM++", "downloadSpeakerModelButton", "speakerModelStopButton", "speakerModelStatus", "/api/speaker-models/download", "asrDiarizationEngine"],
  ["speaker runtime", "installSpeakerRuntimeButton", "speakerRuntimeStopButton", "speakerRuntimeStatus", "/api/speaker-runtime/install", "asrDiarizationEngine"],
  ["Cohere", "downloadCohereAsrButton", "cohereStopButton", "cohereAsrStatus", "/api/crisp-asr/download", "cohereAsrModel"],
  ["Whisper", "downloadAsrButton", "whisperStopButton", "whisperDownloadStatus", "/api/asr-models/download", "asrModel"],
  ["XXL", "downloadXxlEngineButton", "xxlStopButton", "xxlEngineStatus", "/api/xxl-engine/download"],
  ["FFmpeg", "settingsInstallFfmpegButton", "ffmpegStopButton", "settingsFfmpegStatus", "/api/ffmpeg-install"],
  ["translation", "downloadLocalLlmButton", "localLlmStopButton", "localLlmStatus", "/api/local-llm/download", "localLlmModel"]
]) {
  test(name + " settings and log dock share one transfer, stop and resume the same payload", async () => {
    const responses = {
      "/api/app-settings": { ok: true, settings: null },
      "/api/speaker-models": { models: { funasr: { ready: false, totalBytes: 67791553, missing: ["声纹提取"],
        runtimes: { auto: { ready: false, device: "cpu", totalBytes: 621848264 } } } } },
      "/api/local-llm/status": localStatus({ downloaded: false }),
      "/api/crisp-asr/status": cohereStatus({ downloaded: false }),
      "/api/asr-models": { models: [{ id: "base", label: "base", downloaded: false }] },
      "/api/xxl-engine/status": { installed: false, supported: true },
      "/api/ffmpeg-status": { installed: false }
    };
    const { page, sandbox } = startPage({ responses });
    await settle();
    const el = id => page.element("#" + id);
    const click = id => page.listeners("#" + id).click[0]();
    vm.runInContext('currentJobId = "video-must-be-untouched"', sandbox);
    let tick, finish, taskId, prompts = 0;
    const starts = [], controls = [];
    const progress = { phase: "download", bytes: 1024, totalBytes: 4096, percent: 25, speed: 128, retries: 2 };
    sandbox.showAppConfirm = async () => { prompts++; return true; };
    sandbox.setInterval = fn => { tick = fn; return 1; };
    const reply = (data, ok = true) => ({ ok, json: async () => data });
    sandbox.fetch = (url, init) => {
      if (url === endpoint) {
        starts.push(init.body);
        taskId = init.headers["X-Task-Id"];
        if (name === "FFmpeg") assert.equal(init.headers["X-Download-Mode"], "portable");
        return new Promise(resolve => { finish = resolve; });
      }
      if (url.startsWith("/api/tasks/status")) return Promise.resolve(reply({ progress }));
      if (url === "/api/tasks/cancel") {
        const payload = JSON.parse(init.body);
        controls.push(payload);
        finish(reply({ ok: false, phase: payload.downloadAction === "pause" ? "paused" : "stopped", progress }));
        return Promise.resolve(reply({ ok: true }));
      }
      return Promise.resolve(reply(responses[url] || {}));
    };
    const first = click(button);
    await settle();
    assert.equal(el(button).textContent, "暂停");
    assert.equal(el(stop).classList.contains("hidden"), false);
    if (picker) assert.equal(el(picker).disabled, true);
    await tick();
    assert.match(el(status).textContent, /25%.*1\.0 KB.*4\.0 KB.*128 B\/s/);
    assert.equal(el("taskDownloadButton").textContent, "暂停");
    await click("taskDownloadButton");
    await first;
    assert.deepEqual(controls[0], { taskId, downloadAction: "pause" });
    assert.match(el(status).textContent, /已暂停/);
    assert.equal(el(button).textContent, "继续");
    assert.equal(el("taskDownloadButton").textContent, "继续");
    assert.equal(el("progressBar").style.width, "25%");
    const second = click(button);
    await click("taskStopButton");
    await second;
    assert.deepEqual(controls[1], { taskId, downloadAction: "stop" });
    assert.match(el(status).textContent, /已停止/);
    const third = click("taskDownloadButton");
    await click(button);
    await third;
    assert.deepEqual(controls[2], { taskId, downloadAction: "pause" });
    const fourth = click("taskDownloadButton");
    await click(stop);
    await fourth;
    assert.deepEqual(controls[3], { taskId, downloadAction: "stop" });
    const retry = click(button);
    finish(reply({ error: "连接超时" }, false));
    await retry;
    assert.equal(el(button).textContent, "重试");
    assert.equal(el("taskDownloadButton").textContent, "重试");
    assert.equal(prompts, ["Whisper", "CAM++", "speaker runtime"].includes(name) ? 0 : 1);
    assert.equal(starts.length, 5);
    assert.equal(new Set(starts).size, 1);
    if (picker) {
      el(picker).value = "another-model";
      page.listeners("#" + picker).change[0]();
      assert.equal(el("taskDownloadButton").classList.contains("hidden"), true);
    } else {
      const last = click(button);
      progress.phase = "check";
      progress.detail = "正在校验";
      await tick();
      assert.equal(el("taskStopButton").classList.contains("hidden"), true);
      assert.equal(el(stop).classList.contains("hidden"), true);
      assert.equal(el(button).disabled, true);
      finish(reply({ ok: true, status: { installed: true } }));
      await last;
      assert.equal(el("progressBar").style.width, "100%");
    }
  });
}

test("CUDA reports real bytes, pauses and stops independently of the open video, then retries from the dock", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/cuda-status": { hasNvidiaGpu: true, cudaInstalled: false, download: { bytes: 0, totalBytes: 4096 } }
  } });
  await settle();
  vm.runInContext('currentJobId = "do-not-cancel-video"', sandbox);
  const el = id => page.element("#" + id);
  const click = id => page.listeners("#" + id).click[0]();
  let tick, finish, taskId, progress, starts = 0, prompts = 0;
  sandbox.showAppConfirm = async () => { prompts++; return true; };
  sandbox.setInterval = fn => { tick = fn; return 1; };
  const reply = (body, ok = true) => ({ ok, json: async () => body });
  sandbox.fetch = (url, init) => {
    if (url === "/api/cuda-install") {
      taskId = init.headers["X-Task-Id"];
      starts++;
      return new Promise(resolve => { finish = resolve; });
    }
    if (url.startsWith("/api/tasks/status")) return Promise.resolve(reply({ progress }));
    if (url === "/api/tasks/cancel") {
      const request = JSON.parse(init.body);
      assert.equal(request.taskId, taskId);
      assert.equal(request.jobId, undefined);
      finish(reply({ ok: false, phase: request.cudaAction === "pause" ? "paused" : "stopped", progress }));
      return Promise.resolve(reply({ ok: true }));
    }
    throw new Error(url);
  };
  const first = click("installCudaButton");
  await settle();
  assert.equal(el("progressBar").style.width, "0%");
  progress = { source: "cuda", label: "2/3 cuBLAS", phase: "download", bytes: 1024,
    totalBytes: 4096, speed: 128, fileBytes: 500, fileTotalBytes: 1800 };
  await tick();
  assert.equal(el("progressBar").style.width, "25%");
  assert.match(el("cudaTransferInfo").textContent, /1\.0 KB.*4\.0 KB.*128 B\/s/);
  assert.match(el("cudaTransferTitle").textContent, /cuBLAS/);
  assert.equal(el("taskDownloadButton").textContent, "暂停");
  await click("taskDownloadButton");
  await first;
  assert.equal(el("taskDownloadButton").textContent, "继续");
  assert.match(el("taskStatus").textContent, /已暂停 25%/);
  const second = click("taskDownloadButton");
  await click("cudaStopButton");
  await second;
  assert.match(el("taskStatus").textContent, /已停止 25%/);
  const third = click("installCudaButton");
  finish(reply({ error: "连接超时", progress }, false));
  await third;
  assert.equal(el("taskDownloadButton").textContent, "重试");
  assert.equal(el("progressBar").style.width, "25%");
  assert.equal(el("cudaTransferNote").textContent, "连接超时");
  const fourth = click("taskDownloadButton");
  progress = { ...progress, bytes: 4096, phase: "install", detail: "正在安装" };
  await tick();
  assert.equal(el("taskStopButton").classList.contains("hidden"), true);
  assert.equal(el("installCudaButton").disabled, true);
  finish(reply({ ok: true, status: { hasNvidiaGpu: true, cudaInstalled: true, cudaRuntimeReady: true } }));
  await fourth;
  assert.equal(el("taskStatus").textContent, "已就绪");
  assert.equal(el("installCudaButton").textContent, "已安装");
  assert.equal(el("progressBar").style.width, "100%");
  assert.equal(starts, 4);
  assert.equal(prompts, 1);
});

test("CUDA recognizes a saved download after reopening and confirms before installing cached files", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/cuda-status": { hasNvidiaGpu: true, cudaInstalled: false, download: { bytes: 4096, totalBytes: 4096 } }
  } });
  await settle();
  assert.equal(page.element("#installCudaButton").textContent, "校验并安装");
  let prompt;
  sandbox.showAppConfirm = async opts => { prompt = opts; return false; };
  await page.listeners("#headerInstallCudaButton").click[0]();
  assert.match(prompt.message, /校验缓存/);
  assert.equal(vm.runInContext("installingCuda", sandbox), false);
});

test("Whisper download starts without CUDA, shows inline progress, and ignores late polls", async () => {
  const { page, sandbox } = startPage();
  const button = page.element("#downloadAsrButton");
  await sandbox.refreshAsrModels([{ id: "base", label: "base", downloaded: false }]);
  const picker = page.element("#asrModel");
  const status = page.element("#whisperDownloadStatus");
  const click = page.listeners("#downloadAsrButton").click[0];
  picker.value = "base";
  page.element("#asrDevice").value = "cuda";
  let tick, finish, delayedPoll;
  sandbox.setInterval = fn => { tick = fn; return 1; };
  let requests = 0;
  sandbox.fetch = (url, init) => {
    if (url === "/api/asr-models/download") {
      requests++;
      assert.equal(JSON.parse(init.body).model, "base");
      return new Promise(resolve => { finish = resolve; });
    }
    if (url.startsWith("/api/tasks/status")) {
      return new Promise(resolve => { delayedPoll = resolve; });
    }
    return new Promise(() => {});
  };
  const download = click();
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "暂停");
  assert.equal(picker.disabled, true);
  assert.match(status.textContent, /base.*准备/);
  assert.equal(requests, 1);
  const poll = tick();
  const response = { ok: true, json: async () => ({ progress: { bytes: 1024, totalBytes: 4096, percent: 25 } }) };
  delayedPoll(response);
  await poll;
  assert.match(status.textContent, /25%/);
  assert.match(status.textContent, /1\.0 KB.*4\.0 KB/);
  const late = tick();
  const reply = delayedPoll;
  finish({ ok: true, json: async () => ({ ok: true, model: "base", retryCount: 3, models: [
    { id: "base", label: "base", downloaded: true }, { id: "tiny", label: "tiny", downloaded: false }
  ] }) });
  await download;
  reply(response);
  await late;
  assert.match(status.textContent, /base.*已下载/);
  assert.match(status.textContent, /自动重试 3 次后校验通过/);
  assert.equal(page.element("#asrModel").value, "base");
  assert.equal(button.hidden, true);
  assert.equal(page.element("#deleteAsrModelButton").hidden, false);
  assert.equal(page.element("#deleteAsrModelButton").disabled, false);
  assert.equal(button.textContent, "下载");
  assert.equal(picker.disabled, false);
});

test("Whisper download failures and cancellations both re-enable retry next to the picker", async () => {
  const { page, sandbox } = startPage();
  await sandbox.refreshAsrModels([{ id: "base", label: "base", downloaded: false }]);
  const picker = page.element("#asrModel");
  const button = page.element("#downloadAsrButton");
  const status = page.element("#whisperDownloadStatus");
  const click = page.listeners("#downloadAsrButton").click[0];
  picker.value = "base";
  sandbox.fetch = async () => ({ ok: false, json: async () => ({ error: "SSLError" }) });
  await click();
  assert.match(status.textContent, /下载失败.*base.*SSLError/);
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "重试");
  sandbox.fetch = async () => { throw Object.assign(new Error("cancel"), { name: "AbortError" }); };
  await click();
  assert.match(status.textContent, /已停止/);
  assert.equal(button.disabled, false);
  assert.equal(picker.disabled, false);
  page.listeners("#asrModel").change[0]();
  assert.equal(status.textContent, "");
  assert.equal(button.textContent, "下载");
});

// Run the editor against the real application state. Delay individual replies
// explicitly so races are reproducible without a wall clock or a live service.
function editorPage() {
  const { sandbox } = startPage();
  sandbox.document.createDocumentFragment = () => sandbox.document.createElement("fragment");
  sandbox.document.createTextNode = text => text;
  const run = expression => vm.runInContext(expression, sandbox);
  const pending = [];
  sandbox.fetch = (url, init) => new Promise(resolve => {
    pending.push({ url, body: init?.body && JSON.parse(init.body), reply(data, ok = true) {
      resolve({ ok, json: async () => data });
    } });
  });
  run(`batchMode = true; activeWorkflowStep = "transcribe";
    batchItems = ["A","B"].map(jobId => ({jobId,name:jobId,transcriptFile:jobId+".srt"}));`);
  return { run, pending };
}

function transcript(text) {
  return { segments: [{id:1, start:"00:00:01,000", end:"00:00:02,000", sourceText:text}], count:1 };
}

test("batch selection ignores stale replies even when revisiting the same file", async () => {
  const { run, pending } = editorPage();
  const first = run("showBatchItem(0)");
  await settle();
  const second = run("showBatchItem(1)");
  await settle();
  const third = run("showBatchItem(0)");
  await settle();
  pending[2].reply(transcript("new A"));
  await third;
  run("setSubtitleEditsDirty(true)");
  pending[0].reply(transcript("old A"));
  pending[1].reply(transcript("B"));
  await Promise.all([first, second]);
  assert.equal(run("currentJobId"), "A");
  assert.equal(run("currentSubtitleSegments[0].sourceText"), "new A");
  assert.equal(run("subtitleEditsDirty"), true);
});

test("a failed batch load cannot bind the previous rows to the new job", async () => {
  const { run, pending } = editorPage();
  const first = run("showBatchItem(0)");
  await settle();
  pending[0].reply(transcript("A"));
  await first;
  const second = run("showBatchItem(1)");
  await settle();
  const consistent = () => run('currentJobId !== "B" || currentSubtitleSegments.length === 0');
  assert.ok(consistent());
  pending[1].reply({error:"not ready"}, false);
  await second;
  assert.ok(consistent());
  assert.match(run("taskDetail.textContent"), /not ready/);
});

test("leaving batch mode discards any pending preview", async () => {
  const { run, pending } = editorPage();
  const load = run("showBatchItem(0)");
  await settle();
  run('exitBatchMode(); currentJobId="other"; currentTranscriptFile="other.srt"; renderSubtitles([{sourceText:"new job"}], 1)');
  pending[0].reply(transcript("old batch"));
  await load;
  assert.equal(run("currentSubtitleSegments[0].sourceText"), "new job");
});

test("source-only save detaches stale batch outputs without posting an empty translation", async () => {
  const {run,pending} = editorPage();
  run('Object.assign(batchItems[0], {translatedFile:"old.srt", bilingualFile:"old.bi.srt", exportFile:"old.mp4", segments:[{sourceText:"old",translatedText:"旧"}]})');
  const load = run("showBatchItem(0)");
  await settle();
  pending[0].reply(transcript("old"));
  await load;
  run('currentSubtitleSegments[0].sourceText="new"; setSubtitleEditsDirty(true)');
  const saving = run("ensureSubtitleEditsSaved()");
  await settle();
  assert.equal(pending[1].url,"/api/save-transcript");
  pending[1].reply({changed:1,pendingTranslationRows:[1]});
  await settle();
  assert.ok(!pending.some(r=>r.url==="/api/save-subtitles"));
  assert.equal(await saving, true);
  assert.equal(run("itemTranslated(batchItems[0])"),false);
  assert.equal(run("itemExported(batchItems[0])"),false);
  assert.equal(run("batchItems[0].segments.length"),0);
  assert.equal(run("currentSubtitleSegments[0].sourceText"),"new");
});

test("a late save must not mark text typed during the request as saved", async () => {
  const {run,pending} = editorPage();
  run(`batchMode=false; currentJobId="a"; currentTranscriptFile="a.srt";
    renderSubtitles([{sourceText:"原",translatedText:"第一版"}],1);
    setSubtitleEditsDirty(true)`);
  const saving = run("saveSubtitleEdits()");
  run('currentSubtitleSegments[0].translatedText="第二版"; setSubtitleEditsDirty(true)');
  pending[0].reply({ saved:1, translatedFile:"a.translated.srt" });
  await saving;
  assert.equal(pending[0].body.segments[0].translatedText, "第一版");
  assert.equal(run("subtitleEditsDirty"), true);
  assert.equal(run("currentSubtitleSegments[0].translatedText"), "第二版");
});

test("concurrent file switches share one save and wait for the latest edit", async () => {
  const {run,pending} = editorPage();
  const first = run("showBatchItem(0)");
  await settle();
  pending[0].reply(transcript("A"));
  await first;
  run('currentSubtitleSegments[0].sourceText="A1"; setSubtitleEditsDirty(true)');
  const manual = run("saveSubtitleEdits()");
  const selectA = run("showBatchItem(0)");
  const selectB = run("showBatchItem(1)");
  run('currentSubtitleSegments[0].sourceText="A2"; setSubtitleEditsDirty(true)');
  await settle();
  assert.equal(pending.length,2);
  assert.equal(pending[1].body.segments[0].sourceText,"A1");
  pending[1].reply({changed:1});
  await settle();
  assert.equal(pending.length,3);
  assert.equal(pending[2].body.segments[0].sourceText,"A2");
  assert.equal(pending[2].body.jobId,"A");
  assert.equal(run("currentJobId"),"A");
  pending[2].reply({changed:1});
  await settle();
  assert.equal(pending.length,4);
  assert.match(pending[3].url,/B.srt/);
  pending[3].reply(transcript("B"));
  await Promise.all([manual,selectA,selectB]);
  assert.equal(run("currentJobId"),"B");
  assert.equal(run("subtitleEditsDirty"),false);
});

test("a failed follow-up save cancels navigation without losing newer input", async () => {
  const {run,pending} = editorPage();
  run('batchSelectedIndex=0; currentJobId="A"; currentTranscriptFile="A.srt"; renderSubtitles([{sourceText:"A1"}],1); setSubtitleEditsDirty(true)');
  const select = run("showBatchItem(1)");
  run('currentSubtitleSegments[0].sourceText="A2"; setSubtitleEditsDirty(true)');
  pending[0].reply({changed:1});
  await settle();
  assert.equal(pending[1].url, "/api/save-transcript");
  pending[1].reply({error:"disk full"},false);
  await select;
  assert.equal(run("currentJobId"),"A");
  assert.equal(run("subtitleEditsDirty"), true);
  assert.equal(run("currentSubtitleSegments[0].sourceText"), "A2");
});

test("retranslate bypasses stored translations without repeating source correction, normal resume retains progress", async () => {
  const { sandbox, page } = startPage();
  const run = expression => vm.runInContext(expression, sandbox);
  sandbox.document.createDocumentFragment = () => sandbox.document.createElement("fragment");
  sandbox.document.createTextNode = text => text;
  const sent = [];
  sandbox.fetch = async (url, init) => {
    if (url === "/api/translate") sent.push(JSON.parse(init.body));
    return { ok: true, json: async () => ({ segments:[], count:0 }) };
  };
  run(`currentTranscriptFile="data/transcripts/sample.srt"; currentJobId="sample";
    currentStage="translated"; currentSubtitleSegments=[{sourceText:"原文",translatedText:"旧"}];
    getModelSettings=()=>({provider:"openai-compatible",noApiKey:true,autoGlossary:false,model:"new",correctionMode:"on",batchSize:10});
    getModelConfigProblem=()=>""; showAppConfirm=async()=>true;
    var corrections=0; correctTranscriptIfEnabled=async()=>{corrections++}`);
  await page.listeners("#retranslateButton").click[0]();
  assert.equal(sent[0]?.restart, true);
  assert.equal(sent[0].file, "data/transcripts/sample.srt");
  assert.equal(sent[0].llmConfig.model, "new");
  assert.equal(run("corrections"), 0);
  await run("translateSubtitles({skipCorrection:true})");
  assert.equal(sent[1]?.restart, false);
});

test("Cohere window retry is opt-in and round-trips through recognition settings", () => {
  for (const value of [undefined, "true", true]) {
    const { sandbox, page } = startPage({savedAsrSettings:{chineseEngine:"cohere",cohereRetryWindows:value}});
    const run = expression => vm.runInContext(expression, sandbox);
    assert.equal(run("getAsrSettings().cohereRetryWindows"), value === true);
    page.element("#cohereRetryWindows").checked = true;
    page.listeners("#cohereRetryWindows").change[0]();
    assert.equal(run('JSON.parse(localStorage.getItem("aiSubtitleAsrSettings")).cohereRetryWindows'), true);
  }
});

function previewPage() {
  const { sandbox, page } = startPage();
  sandbox.document.createDocumentFragment = () => sandbox.document.createElement("fragment");
  sandbox.document.createTextNode = text => text;
  const run = expression => vm.runInContext(expression, sandbox);
  const audio = page.element("#studioPreviewAudio");
  const plays = [];
  audio.paused = true;
  audio.readyState = 1;
  audio.play = () => { audio.paused=false; plays.push(audio.currentTime); return Promise.resolve(); };
  audio.pause = () => { audio.paused=true; };
  const search = value => {
    page.element("#subtitleSearchInput").value = value;
    page.listeners("#subtitleSearchInput").input[0]();
  };
  run(`currentAudioFile="data/audio/a.wav";
    studioPreviewAudio.dataset.loadedSrc=withServerToken("/data/audio/a.wav");
    renderSubtitles([
      {id:1,start:"00:00:01,000",end:"00:00:02,000",speaker:0,sourceText:"one",translatedText:"甲"},
      {id:2,start:"00:00:05,200",end:"00:00:06,400",speaker:1,sourceText:"two",translatedText:"乙"}
    ],2)`);
  return {run, page, audio, plays, search, play:page.listeners("#studioPreviewPlayBtn").click[0]};
}

test("filtering aligns both previews and the audio with a visible cue, including zero matches and clear", () => {
  const {run,page,search,play,plays,audio} = previewPage();
  play();
  search("TWO");
  assert.equal(run("selectedSubtitleIndex"),1);
  assert.equal(audio.paused,true);
  for (const prefix of ["#studioPreview","#exportPreview"]) {
    assert.equal(page.element(prefix+"Translated").textContent,"乙");
    assert.equal(page.element(prefix+"Source").textContent,"two");
  }
  play();
  assert.deepEqual(plays,[1,5.2]);
  assert.equal(run("studioPreviewStopSec"),6.4);
  search("没有此句");
  assert.equal(run("selectedSubtitleIndex"),-1);
  assert.equal(page.element("#studioPreviewPlayBtn").disabled,true);
  assert.equal(page.element("#studioPreviewSource").textContent,"");
  assert.equal(page.element("#exportPreviewSource").textContent,"");
  assert.equal(audio.paused,true);
  play();
  assert.deepEqual(plays,[1,5.2]);
  page.listeners("#subtitleSearchClear").click[0]();
  assert.equal(run("selectedSubtitleIndex"),0);
  run('subtitleSpeakerFilter="1"; renderSubtitleTableFromCurrentSegments()');
  assert.equal(run("selectedSubtitleIndex"),1);
  assert.equal(page.element("#studioPreviewPlayBtn").disabled,false);
  assert.equal(page.element("#studioPreviewTranslated").textContent,"乙");
  search("甲");
  assert.equal(run("selectedSubtitleIndex"),-1);
});

test("review filter works without speaker labels and clears the warning on the edited translation", () => {
  const {run,page} = previewPage();
  run('var edits=[], realCell=createEditableCell; createEditableCell=(v,p,edit)=>{edits.push(edit);return realCell(v,p,edit)}');
  run('renderSubtitles([{id:1,sourceText:"one",translatedText:"甲"},{id:2,sourceText:"two",translatedText:"乙",translationReview:"疑似漏译"}],2)');
  run('subtitleSpeakerFilter="review"; renderSubtitleTableFromCurrentSegments()');
  assert.equal(run("selectedSubtitleIndex"),1);
  assert.equal(page.element("#subtitleFilterMeta").textContent,"匹配 1 / 2 条");
  run('edits.at(-1)("已校对")');
  assert.equal(run("currentSubtitleSegments[1].translationReview"),"");
  assert.equal(run("currentSubtitleSegments[0].translatedText"),"甲");
  run("renderSubtitleTableFromCurrentSegments()");
  assert.equal(run("selectedSubtitleIndex"),-1);
});

test("late audio metadata cannot start an obsolete cue after filtering or a file switch", () => {
  const {run,page,search,play,plays,audio} = previewPage();
  audio.readyState = 0;
  play();
  const first = page.listeners("#studioPreviewAudio").loadedmetadata.at(-1);
  search("乙");
  first();
  assert.deepEqual(plays,[]);
  play();
  const second = page.listeners("#studioPreviewAudio").loadedmetadata.at(-1);
  run('clearSubtitleTable(); currentAudioFile="b.wav"');
  second();
  assert.deepEqual(plays,[]);
  assert.equal(page.element("#subtitleFilterMeta").textContent,"");
  assert.equal(page.element("#subtitleSearchInput").value,"");
});

test("invalid cue bounds cannot start playback of the rest of a video", () => {
  const {run,page,play,plays} = previewPage();
  run('currentSubtitleSegments[0].end="00:00:00,200"; updateLiveSubtitlePreviews()');
  assert.equal(page.element("#studioPreviewPlayBtn").disabled,true);
  play();
  assert.deepEqual(plays,[]);
});

test("virtualized search and speaker results reach the final match and edit only its original row", () => {
  const {run,page,search} = previewPage();
  run(`var shown=[], edits=[], realBuild=buildSubtitleRow, realCell=createEditableCell;
    buildSubtitleRow=(segment,index)=>{shown.push(index); return realBuild(segment,index)};
    createEditableCell=(value,placeholder,edit)=>{edits.push(edit); return realCell(value,placeholder,edit)};
    renderSubtitles(Array.from({length:1404},(_,i)=>({id:i+1,sourceText:"line "+i,
      speaker:i%2,translatedText:"文字"+i})),1404);
    shown=[]; edits=[]; subtitleSpeakerFilter="1"`);
  search("line");
  assert.equal(run("subtitleVirtual.active"),true);
  assert.equal(run("selectedSubtitleIndex"),1);
  assert.equal(page.element("#subtitleFilterMeta").textContent,"匹配 702 / 1404 条");
  assert.ok(run("shown.length > 0 && shown.length < 150 && shown.every(i => i%2 === 1)"));
  run(`shown=[]; edits=[];
    subtitleTableWrap.scrollTop=1e6; subtitleTableWrap.clientHeight=320;
    subtitleRows.getBoundingClientRect=()=>({top:-subtitleTableWrap.scrollTop});
    subtitleTableWrap.getBoundingClientRect=()=>({top:0});
    syncSubtitleWindow()`);
  assert.equal(run("shown.at(-1)"),1403);
  run('edits.at(-2)("已修改")');
  assert.equal(run("currentSubtitleSegments[1403].sourceText"),"已修改");
  assert.equal(run("currentSubtitleSegments[701].sourceText"),"line 701");
  run('selectSubtitleCue(1403); subtitleSpeakerFilter="all"');
  page.listeners("#subtitleSearchClear").click[0]();
  assert.equal(run("selectedSubtitleIndex"),1403);
  assert.equal(run("subtitleVirtual.end"),1404);
  assert.equal(page.element("#subtitleFilterMeta").textContent,"");
});

test("dragging the log panel stops on loss of focus and its keyboard size survives collapse", () => {
  const { page,sandbox } = startPage();
  const run = expression => vm.runInContext(expression,sandbox);
  const fire = (type,event={}) => (page.windowEvents[type] || []).forEach(fn => fn(event));
  const handle = page.listeners("#logResizeHandle");
  const dock = page.element("#bottomLogDock");
  dock.getBoundingClientRect = () => ({height:200});
  handle.mousedown[0]({button:0,clientY:450,preventDefault(){}});
  fire("mousemove",{clientY:330,buttons:1});
  assert.equal(run("studioDockLastOpenHeight"),320);
  fire("blur");
  fire("mousemove",{clientY:690,buttons:0});
  assert.equal(run("studioDockLastOpenHeight"),320);
  assert.equal(page.element("#logResizeHandle").classList.contains("dragging"),false);
  handle.keydown[0]({key:"ArrowUp",preventDefault(){}});
  assert.equal(run("studioDockLastOpenHeight"),340);
  page.listeners("#railLogToggle").click[0]();
  assert.equal(dock.classList.contains("is-collapsed"),true);
  page.listeners("#railLogToggle").click[0]();
  assert.equal(dock.classList.contains("is-collapsed"),false);
  assert.equal(run("Number(localStorage.getItem(STUDIO_DOCK_HEIGHT_KEY))"),340);
});

test("settings drawer opens and reopens at cold startup, unhiding the selected block", () => {
  const {sandbox} = startPage();
  const run = expression => vm.runInContext(expression,sandbox);
  for (const section of ["asr","llm","style","llm"]) {
    run(section+'SettingsBlock.classList.add("hidden")');
    run('openModelSettings("'+section+'")');
    assert.equal(run("settingsDrawerOpen && !settingsPanel.classList.contains('hidden')"),true);
    assert.equal(run(section+'SettingsBlock.classList.contains("hidden")'),false);
    run("closeModelSettings()");
    assert.equal(run("settingsDrawerOpen"),false);
  }
});

test("switching WAV files waits for new metadata even when readyState still belongs to the old WAV", () => {
  const {run,page,audio,play,plays} = previewPage();
  audio.readyState = 4;
  run('studioPreviewAudio.dataset.loadedSrc=withServerToken("/data/audio/a.wav")');
  play();
  assert.deepEqual(plays,[1]);
  run('stopStudioPreviewAudio(); currentAudioFile="data/audio/b.wav"; selectSubtitleCue(1)');
  play();
  assert.deepEqual(plays,[1]);
  const ready = page.listeners("#studioPreviewAudio").loadedmetadata.at(-1);
  audio.currentTime = 0;
  ready();
  assert.deepEqual(plays,[1,5.2]);
  assert.equal(run("studioPreviewStopSec"),6.4);
});

test("recognition replaces the previous outputs and correction marker only after success", async () => {
  const {run,pending}=editorPage();
  run(`batchMode=false; currentJobId="a"; currentTranscriptFile="a.corrected.srt";
    currentTranslatedFile="old.srt"; currentExportFile="old.mp4"; currentStage="exported";
    editedCorrectedTranscriptFile=currentTranscriptFile; isCohereAsrSelectedAndSupported=()=>true;
    loadRecentJobs=()=>{}; loadSubtitles=async()=>true;`);
  const attempt=run("transcribeAudio({force:true})");
  await settle();
  pending.find(r=>r.url==="/api/transcribe").reply({error:"failed"},false);
  await attempt;
  assert.equal(run("currentExportFile"),"old.mp4");
  const retry=run("transcribeAudio()");
  await settle();
  pending.filter(r=>r.url==="/api/transcribe").at(-1).reply({transcriptFile:"a.srt"});
  await retry;
  assert.equal(run("currentTranscriptFile"),"a.srt");
  assert.equal(run("currentExportFile"),null);
  assert.equal(run("currentTranslatedFile"),null);
  assert.equal(run("editedCorrectedTranscriptFile"),null);
});

test("a saved proofreading change retires the displayed and batch MP4, even during a newer edit",async()=>{
  for(const newer of [false,true]){
    const {run,pending}=editorPage();
    run(`batchSelectedIndex=0; currentJobId="A"; currentTranscriptFile="A.srt";
      currentStage="exported"; currentTranslatedFile="old.srt"; currentExportFile="old.mp4";
      Object.assign(batchItems[0], {exported:true,exportFile:"old.mp4"});
      loadRecentJobs=()=>{}; renderSubtitles([{sourceText:"原",translatedText:"新"}],1); setSubtitleEditsDirty(true)`);
    const save=run("saveSubtitleEdits({auto:true})");
    if(newer)run('currentSubtitleSegments[0].translatedText="更新"; setSubtitleEditsDirty(true)');
    pending[0].reply({saved:1,translatedFile:"new.srt"});
    await save;
    assert.equal(run("currentExportFile"),null);
    assert.equal(run("currentStage"),"translated");
    assert.equal(run("batchItems[0].exportFile"),"");
    assert.equal(run("batchItems[0].exported"),false);
    assert.equal(run("subtitleEditsDirty"),newer);
  }
});

test("the translation confirmation explains where local and cloud providers process subtitles", async () => {
  for (const provider of ["local", "openai-compatible"]) {
    for (const force of [false, true]) {
      const { sandbox, page } = startPage();
      sandbox.settings = { provider, correctionMode: "standard", model: provider === "local" ? "hy-mt2-7b" : "model" };
      const pending = vm.runInContext(`
        currentTranscriptFile = "sample.srt";
        currentStage = "${force ? "translated" : "transcribed"}";
        getModelSettings = () => settings;
        getModelConfigProblem = () => "";
        translateSubtitles({ force: ${force} });
      `, sandbox);
      await settle();
      const message = page.element("#appConfirmMessage").textContent;
      if (provider === "local") {
        assert.match(message, /不会上传/);
        assert.doesNotMatch(message, /发送给/);
      } else {
        assert.match(message, /发送给/);
        assert.doesNotMatch(message, /不会上传/);
      }
      page.listeners("#appConfirmSecondary").click.at(-1)();
      await pending;
    }
  }
});

test("retranslation offers explicit correction only when available and preserves the safe default",async()=>{
  for(const [provider,mode,action] of [
    ["openai-compatible","standard","recorrect"],["openai-compatible","standard","translate"],
    ["openai-compatible","standard","cancel"],["openai-compatible","off","translate"],["local","standard","translate"]
  ]) {
    const {sandbox,page}=startPage();
    const run=x=>vm.runInContext(x,sandbox);
    sandbox.settings={provider,correctionMode:mode,noApiKey:true,model:provider==="local"?"hy-mt2-7b":"model"};
    run(`currentTranscriptFile="manual.corrected.srt"; currentJobId="sample"; currentStage="translated";
      editedCorrectedTranscriptFile=currentTranscriptFile; getModelSettings=()=>settings; getModelConfigProblem=()=>"";
      loadSubtitles=async()=>true; renderSubtitles=()=>{}; loadRecentJobs=()=>{}`);
    const calls=[];
    sandbox.fetch=async(url,init)=>{
      if (url==="/api/translate" || url==="/api/correct-transcript") calls.push([url,JSON.parse(init.body)]);
      return {ok:true,json:async()=>({correctedTranscriptFile:"new.corrected.srt",segments:[],count:0})};
    };
    const pending=page.listeners("#retranslateButton").click[0]();
    await settle();
    const available=provider!=="local" && mode!=="off";
    assert.equal(page.element("#confirmFreshRow").classList.contains("hidden"), false);
    assert.equal(page.element("#confirmFreshTranslation").checked, true);
    assert.equal(page.element("#appConfirmAlternate").classList.contains("hidden"),!available);
    assert.match(page.element("#appConfirmPrimary").textContent,/仅重译/);
    if(available)assert.match(page.element("#appConfirmDetail").textContent,/手动/);
    const id={recorrect:"Alternate",translate:"Primary",cancel:"Secondary"}[action];
    page.listeners("#appConfirm"+id).click.at(-1)();
    await pending;
    if(action==="cancel"){assert.deepEqual(calls,[]);continue;}
    const recorrect=action==="recorrect";
    assert.deepEqual(calls.map(c=>c[0]),recorrect?["/api/correct-transcript","/api/translate"]:["/api/translate"]);
    assert.ok(calls.every(c=>c[1].restart===true));
    assert.equal(calls.at(-1)[1].ignoreTranslationMemory, true);
    assert.equal(calls.at(-1)[1].file,recorrect?"new.corrected.srt":"manual.corrected.srt");
  }
});

test("only the explicitly selected correction request receives its cloud profile",async()=>{
  const {sandbox,page}=startPage();
  const run=x=>vm.runInContext(x,sandbox);
  run('currentStage="transcribed";currentTranscriptFile="orig.srt";currentJobId="job";' +
    'getModelSettings=()=>({provider:"local",model:"hy-mt2-7b",correctionMode:"standard"});' +
    'correctionProvider.value="gemini";inactiveModelProfiles.set("gemini",{model:"demo",baseUrl:"https://example.invalid",apiKey:"correction-only"});' +
    'getModelConfigProblem=()=>"";loadSubtitles=async()=>true;renderSubtitles=()=>{};loadRecentJobs=()=>{}');
  const calls=[];
  sandbox.fetch=async(url,init)=>{
    if(url==="/api/correct-transcript"||url==="/api/translate")calls.push([url,JSON.parse(init.body)]);
    return {ok:true,json:async()=>({correctedTranscriptFile:"new.corrected.srt",segments:[],count:0})};
  };
  const pending=run("translateSubtitles()");
  await settle();
  assert.match(page.element("#appConfirmMessage").textContent,/gemini.*demo/);
  assert.equal(calls.length,0);
  page.listeners("#appConfirmPrimary").click.at(-1)();
  await pending;
  assert.deepEqual(calls.map(c=>c[1].llmConfig.provider),["gemini","local"]);
  assert.equal(calls[0][1].llmConfig.apiKey,"correction-only");
  assert.equal(calls[1][1].file,"new.corrected.srt");
  assert.ok(!JSON.stringify(calls[1]).includes("correction-only"));
});

test("fresh translation is opt-in for a new transcript and scoped to the next confirmed task", async () => {
  const { page, sandbox } = startPage();
  const run = code => vm.runInContext(code, sandbox);
  run(`currentTranscriptFile="sample.srt"; currentJobId="sample"; currentStage="transcribed";
    getModelSettings=()=>({provider:"local",model:"hy-mt2-7b",correctionMode:"off"});
    getModelConfigProblem=()=>"";
    loadSubtitles=async()=>true; renderSubtitles=()=>{}; loadRecentJobs=()=>{}`);
  const requests = [];
  sandbox.fetch=async(url,init)=>{
    if(url==="/api/translate") requests.push(JSON.parse(init.body));
    return {ok:true,json:async()=>({segments:[],count:0})};
  };
  page.element("#ignoreTranslationMemory").checked = true;
  const pending = run("translateSubtitles({skipCorrection:true})");
  await settle();
  assert.equal(page.element("#confirmFreshTranslation").checked, true);
  page.listeners("#appConfirmPrimary").click.at(-1)();
  await pending;
  assert.equal(requests[0].ignoreTranslationMemory, true);
  assert.equal(requests[0].resumeFresh, false);
  assert.equal(page.element("#ignoreTranslationMemory").checked, false);
});

test("WMV files with empty or generic MIME types can be selected or dropped", () => {
  const { sandbox } = startPage();
  for (const name of ["测试.WMV", "test.wmv"]) {
    sandbox.name = name;
    assert.equal(vm.runInContext('isSupportedVideoFile({name, type: ""})', sandbox), true);
    assert.equal(vm.runInContext('isSupportedVideoFile({name, type: "application/octet-stream"})', sandbox), true);
    assert.equal(vm.runInContext("inferVideoMime(name)", sandbox), "video/x-ms-wmv");
  }
  assert.equal(vm.runInContext('isSupportedVideoFile({name:"test.wmv.txt"})', sandbox), false);
});

function switchProvider(page, provider) {
  page.element("#llmProvider").value = provider;
  page.listeners("#llmProvider").change[0]();
}

test("provider switching remembers pending cloud edits, the local selection and shared translation options after reload", async () => {
  const cloud = { provider: "openai-compatible", baseUrl: "https://one.invalid/v1", apiKey: "dummy-a", model: "first", batchSize: 21 };
  const responses = { "/api/local-llm/status": localStatus(), "/api/model-settings": { ok: true, settings: null } };
  const { page, sandbox } = startPage({ savedSettings: { ...cloud, apiKey: "" }, responses });
  page.element("#llmApiKey").value = cloud.apiKey;
  await settle();
  const current = () => vm.runInContext("getModelSettings()", sandbox);
  page.element("#llmModel").value = "edited";
  page.listeners("#llmModel").input[0]();
  switchProvider(page, "local");
  assert.equal(current().apiKey, "");
  assert.equal(current().baseUrl, "");
  assert.ok(!JSON.stringify(current()).includes("dummy-a"));
  page.element("#localLlmModel").value = "hy-mt2-7b";
  page.element("#translationGlossary").value = "shared terms";
  page.element("#translationBatchSize").value = "6";
  switchProvider(page, "claude");
  assert.equal(current().apiKey, "");
  page.element("#llmApiKey").value = "dummy-b";
  page.element("#llmModel").value = "other";
  switchProvider(page, "openai-compatible");
  assert.equal(current().apiKey, "dummy-a");
  assert.equal(current().model, "edited");
  assert.equal(current().baseUrl, cloud.baseUrl);
  assert.equal(current().batchSize, 21);
  assert.equal(current().glossary, "shared terms");
  assert.ok(!JSON.stringify(current()).includes("dummy-b"));
  switchProvider(page, "local");
  assert.equal(current().model, "hy-mt2-7b");
  assert.equal(current().batchSize, 6);
  vm.runInContext("saveModelSettings()", sandbox);
  const savedSettings = JSON.parse(sandbox.localStorage.getItem("aiSubtitleModelSettings"));
  assert.doesNotMatch(JSON.stringify(savedSettings), /dummy-a|dummy-b/);
  const secureSettings = vm.runInContext("modelSettingsSnapshot()", sandbox);
  const reopened = startPage({ savedSettings, responses: {
    ...responses, "/api/model-settings": { settings: secureSettings }
  } });
  await settle();
  const after = () => vm.runInContext("getModelSettings()", reopened.sandbox);
  assert.equal(after().model, "hy-mt2-7b");
  switchProvider(reopened.page, "openai-compatible");
  assert.equal(after().apiKey, "dummy-a");
  assert.equal(after().model, "edited");
  switchProvider(reopened.page, "claude");
  assert.equal(after().apiKey, "dummy-b");
  assert.equal(after().model, "other");
});

test("new cloud keys stay session-only across provider switches and ordinary saves", () => {
  const { page, sandbox } = startPage({ savedSettings: { provider: "openai", model: "cloud" } });
  page.element("#llmApiKey").value = "session-test-only";
  page.listeners("#llmApiKey").input[0]();
  switchProvider(page, "custom");
  assert.equal(page.element("#llmApiKey").value, "");
  page.element("#llmApiKey").value = "persist-test";
  switchProvider(page, "local");
  vm.runInContext("saveModelSettings()", sandbox);
  const stored = sandbox.localStorage.getItem("aiSubtitleModelSettings");
  assert.ok(!stored.includes("session-test-only"));
  assert.ok(!stored.includes("persist-test"));
  switchProvider(page, "openai");
  assert.equal(vm.runInContext("getModelSettings().sessionOnlyApiKey", sandbox), true);
  assert.equal(page.element("#llmApiKey").value, "session-test-only");
  switchProvider(page, "custom");
  assert.equal(vm.runInContext("getModelSettings().sessionOnlyApiKey", sandbox), true);
  assert.equal(page.element("#llmApiKey").value, "persist-test");
});

test("saved local model on the server beats an earlier default from the catalog", async () => {
  const { page, sandbox } = startPage({ responses: { "/api/local-llm/status": localStatus() } });
  await settle();
  vm.runInContext('applyModelSettings({provider:"local", model:"hy-mt2-7b"})', sandbox);
  assert.equal(page.element("#localLlmModel").value, "hy-mt2-7b");
});

test("a local startup profile does not wipe a surviving cloud configuration in browser storage", async () => {
  const { page, sandbox } = startPage({
    savedSettings: { provider: "openai-compatible", apiKey: "surviving-test", baseUrl: "https://saved.invalid", model: "custom-model" },
    responses: { "/api/model-settings": { settings: { provider: "local", model: "hy-mt2-7b" } } }
  });
  await settle();
  assert.equal(page.element("#llmProvider").value, "local");
  switchProvider(page, "openai-compatible");
  const active = vm.runInContext("getModelSettings()", sandbox);
  assert.equal(active.apiKey, "surviving-test");
  assert.equal(active.model, "custom-model");
  assert.equal(active.baseUrl, "https://saved.invalid");
});

test("a slow settings load cannot undo a provider switch made during startup", async () => {
  const { page } = startPage({
    savedSettings: { provider: "openai", model: "current" },
    responses: { "/api/model-settings": { settings: { provider: "gemini", model: "older" } } }
  });
  switchProvider(page, "local");
  await settle();
  assert.equal(page.element("#llmProvider").value, "local");
});

test("an old model list response cannot replace a newly selected provider's model", async () => {
  const { page, sandbox } = startPage({ savedSettings: { provider: "openai", apiKey: "dummy-a", model: "first" } });
  let finish;
  sandbox.fetch = url => url === "/api/llm-models"
    ? new Promise(resolve => { finish = resolve; })
    : Promise.resolve({ ok: true, json: async () => ({}) });
  sandbox.document.createDocumentFragment = () => ({ append() {} });
  const pending = vm.runInContext("refreshLlmModels()", sandbox);
  switchProvider(page, "claude");
  page.element("#llmModel").value = "new-model";
  finish({ ok: true, json: async () => ({ models: [{ id: "late-model" }] }) });
  await pending;
  assert.equal(page.element("#llmModel").value, "new-model");
});

test("a failed connection test for the previous provider does not block the current provider", async () => {
  const { page, sandbox } = startPage({ savedSettings: { provider: "openai", apiKey: "dummy", model: "test" } });
  let finish;
  sandbox.fetch = url => url === "/api/test-llm"
    ? new Promise(resolve => { finish = resolve; })
    : Promise.resolve({ ok: true, json: async () => ({}) });
  const pending = page.listeners("#testModelButton").click[0]();
  switchProvider(page, "local");
  finish({ ok: false, json: async () => ({ error: "previous connection failed" }) });
  await pending;
  assert.equal(vm.runInContext("lastLlmConfigError", sandbox), "");
  assert.doesNotMatch(page.element("#settingsStatus").textContent, /previous connection failed/);
});

test("the pending autosave of the same settings does not invalidate a model list request", async () => {
  const { page, sandbox } = startPage({ savedSettings: { provider: "openai", apiKey: "dummy", model: "" } });
  let autosave, finish;
  sandbox.setTimeout = (callback, delay) => { if (delay === 180) autosave = callback; };
  sandbox.document.createDocumentFragment = () => ({ append() {} });
  sandbox.fetch = url => url === "/api/llm-models"
    ? new Promise(resolve => { finish = resolve; })
    : Promise.resolve({ ok: true, json: async () => ({}) });
  page.element("#llmModel").value = "";
  page.listeners("#llmModel").input[0]();
  const pending = vm.runInContext("refreshLlmModels()", sandbox);
  autosave();
  finish({ ok: true, json: async () => ({ models: [{ id: "chosen-model" }] }) });
  await pending;
  assert.equal(page.element("#llmModel").value, "chosen-model");
});

test("an immediate switch during cold startup preserves the cloud profile still loading from disk", async () => {
  const cloud = { provider: "gemini", model: "saved-cloud-model", apiKey: "disk-only-demo", baseUrl: "https://example.invalid/v1" };
  const { page, sandbox } = startPage({ responses: { "/api/model-settings": { settings: cloud } } });
  const writes = [];
  sandbox.fetch = async (url, options) => {
    if (url === "/api/model-settings" && options?.method === "POST") writes.push(JSON.parse(options.body).settings);
    return { ok: true, json: async () => ({}) };
  };
  switchProvider(page, "local");
  await settle();
  assert.equal(page.element("#llmProvider").value, "local");
  assert.equal(writes.at(-1).provider, "local");
  assert.equal(writes.at(-1).providerProfiles.gemini.apiKey, "disk-only-demo");
  switchProvider(page, "gemini");
  assert.equal(page.element("#llmModel").value, "saved-cloud-model");
  assert.equal(page.element("#llmApiKey").value, "disk-only-demo");
});

test("pending cloud form edits take priority over the startup read", async () => {
  const { page, sandbox } = startPage({ responses: { "/api/model-settings": {
    settings: { provider: "gemini", model: "old-model", apiKey: "old-demo" }
  } } });
  page.element("#llmApiKey").value = "new-demo";
  page.listeners("#llmApiKey").input[0]();
  page.element("#llmModel").value = "new-model";
  page.listeners("#llmModel").input[0]();
  switchProvider(page, "local");
  await settle();
  switchProvider(page, "gemini");
  assert.equal(vm.runInContext("getModelSettings().apiKey", sandbox), "new-demo");
  assert.equal(page.element("#llmModel").value, "new-model");
});

test("new keys default to session only and browser storage never retains an HF token", async () => {
  const { page, sandbox } = startPage();
  assert.equal(vm.runInContext("getModelSettings().sessionOnlyApiKey", sandbox), true);
  assert.equal(vm.runInContext("getAsrSettings().sessionOnlyHfToken", sandbox), true);
  page.element("#asrHfToken").value = "synthetic-private";
  page.listeners("#asrHfToken").input[0]();
  assert.doesNotMatch(sandbox.localStorage.getItem("aiSubtitleAsrSettings"), /synthetic-private|hfToken/);
  assert.equal(vm.runInContext("getAsrSettings().hfToken", sandbox), "synthetic-private");
});

test("late settings response cannot erase a newly entered HF token", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { settings: { updatedAt: Date.now() + 60000, asr: { hfToken: "old-value", sessionOnlyHfToken: false } } }
  } });
  page.element("#asrHfToken").value = "new-value";
  page.listeners("#asrHfToken").input[0]();
  await settle();
  assert.equal(page.element("#asrHfToken").value, "new-value");
  assert.doesNotMatch(sandbox.localStorage.getItem("aiSubtitleAsrSettings"), /old-value|new-value/);
});

test("old browser credentials wait for consent and only the confirmed key is removed", async () => {
  const old = { provider: "openai", model: "old", apiKey: "example-legacy", providerProfiles: {
    claude: { apiKey: "other-legacy" }
  } };
  const { page, sandbox } = startPage({ savedSettings: old, responses: { "/api/model-settings": { ok: true, settings: null } } });
  const commands = [];
  let success = false;
  sandbox.fetch = async (_url, options) => {
    const { credential } = JSON.parse(options.body);
    if (!credential) return { ok: true, json: async () => ({ ok: true }) };
    commands.push(credential);
    return { ok: success, json: async () => ({ ok: success, id: credential.id, value: credential.value,
      credential: { kind: "locked", baseUrl: credential.baseUrl } }) };
  };
  await settle();
  assert.equal(commands.length, 0);
  assert.equal(page.element("#modelCredentialAction").textContent, "迁移旧密钥");
  const click = page.listeners("#modelCredentialAction").click[0];
  const pending = click();
  await settle();
  assert.match(page.element("#appConfirmMessage").textContent, /明文/);
  page.listeners("#appConfirmSecondary").click.at(-1)();
  await pending;
  assert.equal(commands.length, 0);
  sandbox.showAppConfirm = async () => true;
  await click();
  assert.equal(commands[0].action, "remember");
  assert.equal(commands[0].value, old.apiKey);
  assert.equal(JSON.parse(sandbox.localStorage.getItem("aiSubtitleModelSettings")).apiKey, old.apiKey);
  success = true;
  await click();
  const stored = sandbox.localStorage.getItem("aiSubtitleModelSettings");
  assert.doesNotMatch(stored, /example-legacy/);
  assert.match(stored, /other-legacy/);
  assert.equal(page.element("#modelCredentialAction").textContent, "已记住");
});

test("HF migration only on confirmation, denied access does not retry on save", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/app-settings": { ok: true, settings: { asr: { hfToken: "" }, updatedAt: 1 },
      credentials: { pyannote: { kind: "legacy", baseUrl: "" } } },
    "/api/model-settings": { ok: true, settings: null }
  } });
  await settle();
  const commands = [];
  sandbox.fetch = async (url, options) => {
    const { credential } = JSON.parse(options.body);
    if (!credential) return { ok: true, json: async () => ({ ok: true }) };
    commands.push(credential);
    assert.equal(url, "/api/app-settings");
    return { ok: false, json: async () => ({ ok: false }) };
  };
  assert.equal(page.element("#asrCredentialAction").textContent, "迁移旧密钥");
  sandbox.showAppConfirm = async () => false;
  await page.listeners("#asrCredentialAction").click[0]();
  assert.equal(commands.length, 0);
  sandbox.showAppConfirm = async () => true;
  await page.listeners("#asrCredentialAction").click[0]();
  assert.deepEqual(commands, [{ action: "migrate", id: "pyannote", baseUrl: "" }]);
  await page.listeners("#saveSettingsButton").click[0]();
  assert.equal(commands.length, 1);
  assert.equal(page.element("#asrCredentialAction").textContent, "迁移旧密钥");
  assert.match(page.element("#credentialWarning").textContent, /未完成/);
});

test("saving preferences does not remember a new key, explicit remember and forget stay scoped", async () => {
  const { page, sandbox } = startPage({ responses: {
    "/api/model-settings": { ok: true, settings: { provider: "openai", model: "sample" } },
    "/api/app-settings": { ok: true, settings: null }
  } });
  await settle();
  const actions = [];
  sandbox.fetch = async (_url, options) => {
    const { credential } = JSON.parse(options.body);
    if (!credential) return { ok: true, json: async () => ({ ok: true }) };
    actions.push(credential.action);
    return { ok: true, json: async () => ({ ok: true, id: credential.id, value: credential.value,
      credential: credential.action === "forget" ? null : { kind: "locked", baseUrl: credential.baseUrl } }) };
  };
  sandbox.showAppConfirm = async () => true;
  page.element("#llmApiKey").value = "new-test-value";
  page.listeners("#llmApiKey").input[0]();
  await page.listeners("#saveSettingsButton").click[0]();
  assert.deepEqual(actions, []);
  await page.listeners("#modelCredentialAction").click[0]();
  assert.deepEqual(actions, ["remember"]);
  assert.equal(page.element("#modelCredentialAction").textContent, "已记住");
  assert.doesNotMatch(sandbox.localStorage.getItem("aiSubtitleModelSettings"), /new-test-value/);
  page.element("#llmBaseUrl").value = "https://other.invalid";
  page.listeners("#llmBaseUrl").input[0]();
  assert.equal(page.element("#llmApiKey").value, "");
  assert.equal(page.element("#modelCredentialAction").disabled, true);
  await page.listeners("#modelCredentialForget").click[0]();
  assert.deepEqual(actions, ["remember", "forget"]);
  assert.equal(page.element("#modelCredentialAction").textContent, "记住密钥");
});

test("migrating a disk HF token does not delete a different browser credential", async () => {
  const { page, sandbox } = startPage({ savedAsrSettings: { hfToken: "other-copy" }, responses: {
    "/api/app-settings": { ok: true, settings: { asr: {}, updatedAt: 1 },
      credentials: { pyannote: { kind: "legacy", baseUrl: "" } } }
  } });
  await settle();
  sandbox.showAppConfirm = async () => true;
  sandbox.fetch = async () => ({ ok: true, json: async () => ({ ok: true, id: "pyannote",
    value: "migrated", credential: { kind: "locked", baseUrl: "" } }) });
  await page.listeners("#asrCredentialAction").click[0]();
  assert.equal(page.element("#asrHfToken").value, "");
  assert.equal(page.element("#asrCredentialAction").textContent, "已记住");
  assert.match(sandbox.localStorage.getItem("aiSubtitleAsrSettings"), /other-copy/);
  assert.match(page.element("#credentialWarning").textContent, /另有一份旧密钥/);
});

test("a ready pyannote model is independent of CUDA installation, selecting CPU updates the environment only", async () => {
  const { page } = startPage({ savedAsrSettings: { diarizationEngine: "pyannote" }, responses: {
    "/api/app-settings": { ok: true, settings: null },
    "/api/speaker-models": { ok: true, models: { pyannote: {
      ready: true, bytes: 32551947, totalBytes: 32551947, missing: [],
      runtimes: {
        auto: { ready: false, device: "cuda", totalBytes: 2453463384, partialBytes: 7e8 },
        cpu: { ready: true, device: "cpu" }
      }
    } } }
  } });
  await settle();
  const el = id => page.element("#" + id);
  assert.match(el("speakerModelState").textContent, /已就绪/);
  assert.equal(el("downloadSpeakerModelButton").disabled, true);
  assert.match(el("speakerRuntimeName").textContent, /CUDA/);
  assert.match(el("speakerRuntimeStatus").textContent, /2.45 GB.*700 MB/);
  assert.equal(el("installSpeakerRuntimeButton").textContent, "继续安装");
  el("asrDiarizeDevice").value = "cpu";
  page.listeners("#asrDiarizeDevice").change[0]();
  assert.match(el("speakerRuntimeName").textContent, /CPU/);
  assert.equal(el("installSpeakerRuntimeButton").disabled, true);
  assert.equal(el("speakerRuntimeState").textContent, "已就绪");
});

test("speaker models switch independently of ASR and use the current HF key only for pyannote", async () => {
  const models = {
    funasr: { ready: true, bytes: 67791553, totalBytes: 67791553, missing: [] },
    pyannote: { ready: false, partialBytes: 5e6, totalBytes: 32551947, needsToken: true, missing: ["声纹提取"] }
  };
  const { page, sandbox } = startPage({ responses: {
    "/api/speaker-models": { ok: true, models },
    "/api/app-settings": { ok: true, settings: { updatedAt: 1, asr: { diarize: false } },
      credentials: { pyannote: { kind: "locked", baseUrl: "" } } }
  } });
  await settle();
  const el = id => page.element("#" + id);
  const button = el("downloadSpeakerModelButton");
  assert.match(el("speakerModelState").textContent, /已就绪.*68 MB/);
  assert.equal(button.disabled, true);
  el("asrDiarizationEngine").value = "pyannote";
  page.listeners("#asrDiarizationEngine").change[0]();
  await settle();
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "继续下载");
  assert.match(el("speakerModelStatus").textContent, /已缓存.*声纹提取/);
  const requests = [];
  sandbox.fetch = async (url, options) => {
    if (url === "/api/speaker-models/download") {
      requests.push(JSON.parse(options.body));
      if (requests.length === 1) return { ok: false, json: async () => ({ error: "授权失败" }) };
      models.pyannote = { ready: true, totalBytes: 32551947, missing: [] };
    }
    return { ok: true, json: async () => ({ ok: true, models }) };
  };
  await page.listeners("#downloadSpeakerModelButton").click[0]();
  assert.deepEqual(requests[0], { engine: "pyannote", useSavedHfToken: true });
  assert.equal(button.textContent, "重试");
  el("asrHfToken").value = "temporary";
  assert.equal(JSON.stringify(sandbox.speakerModelPayload("funasr")), '{"engine":"funasr"}');
  await page.listeners("#downloadSpeakerModelButton").click[0]();
  assert.deepEqual(requests[1], { engine: "pyannote", hfToken: "temporary" });
  assert.match(el("speakerModelState").textContent, /已就绪.*33 MB/);
  assert.equal(button.disabled, true);
  assert.equal(el("asrDiarize").checked, false);
});

test("remembered cloud and HF credentials work on launch without unlocking or filling password fields", async () => {
  const baseUrl = "https://one.invalid/v1";
  const { page, sandbox } = startPage({ responses: {
    "/api/model-settings": { ok: true, settings: { provider: "openai", model: "demo", baseUrl },
      credentials: { openai: { kind: "locked", baseUrl } } },
    "/api/app-settings": { ok: true, settings: { updatedAt: 1, asr: { diarizationEngine: "pyannote", diarize: true } },
      credentials: { pyannote: { kind: "locked", baseUrl: "" } } }
  } });
  await settle();
  const el = id => page.element("#" + id);
  for (const section of ["model", "asr"]) {
    assert.equal(el(section + "CredentialAction").textContent, "已记住");
    assert.match(el(section + "CredentialNote").textContent, /自动/);
  }
  assert.equal(el("llmApiKey").value, "");
  assert.equal(el("asrHfToken").value, "");
  assert.equal(sandbox.getModelConfigProblem(), "");
  assert.equal(sandbox.getModelSettings().useSavedApiKey, true);
  assert.equal(sandbox.recognitionSettings().diarizationEngine, "pyannote");
  assert.equal(sandbox.recognitionSettings().diarize, true);
  assert.equal(sandbox.recognitionSettings().useSavedHfToken, true);
  assert.equal(sandbox.modelSettingsSnapshot().useSavedApiKey, undefined);
  el("asrHfToken").value = "temp";
  assert.equal(sandbox.recognitionSettings().useSavedHfToken, undefined);
  el("asrHfToken").value = "";
  el("asrDiarizationEngine").value = "funasr";
  assert.equal(sandbox.recognitionSettings().useSavedHfToken, undefined);
  switchProvider(page, "claude");
  assert.equal(sandbox.getModelSettings().useSavedApiKey, undefined);
  switchProvider(page, "openai");
  assert.equal(sandbox.getModelSettings().useSavedApiKey, true);
  el("llmApiKey").value = "temporary";
  page.listeners("#llmApiKey").input[0]();
  assert.equal(sandbox.getModelSettings().useSavedApiKey, undefined);
  el("llmApiKey").value = "";
  el("llmBaseUrl").value = "https://other.invalid";
  page.listeners("#llmBaseUrl").input[0]();
  assert.equal(sandbox.getModelSettings().useSavedApiKey, undefined);
  assert.match(sandbox.getModelConfigProblem(), /地址已变更/);
  el("llmBaseUrl").value = baseUrl;
  page.listeners("#llmBaseUrl").input[0]();
  assert.equal(sandbox.getModelSettings().useSavedApiKey, true);
});

test("a remember response arriving after a provider switch never populates the next provider", async () => {
  const baseUrl = "https://example.invalid";
  const { page, sandbox } = startPage({ responses: {
    "/api/model-settings": { ok: true, settings: { provider: "openai", baseUrl, model: "cloud" },
      credentials: { openai: { kind: "locked", baseUrl } } }
  } });
  await settle();
  assert.equal(page.element("#modelCredentialAction").textContent, "已记住");
  page.element("#llmApiKey").value = "for-first-only";
  page.listeners("#llmApiKey").input[0]();
  sandbox.showAppConfirm = async () => true;
  let finish;
  sandbox.fetch = async (_url, options) => {
    const { credential } = JSON.parse(options.body);
    if (!credential) return { ok: true, json: async () => ({ ok: true }) };
    assert.equal(credential.action, "remember");
    return new Promise(resolve => { finish = resolve; });
  };
  const pending = page.listeners("#modelCredentialAction").click[0]();
  await settle();
  switchProvider(page, "claude");
  finish({ ok: true, json: async () => ({ ok: true, id: "openai", value: "for-first-only",
    credential: { kind: "locked", baseUrl } }) });
  await pending;
  assert.equal(page.element("#llmApiKey").value, "");
  assert.doesNotMatch(sandbox.localStorage.getItem("aiSubtitleModelSettings"), /for-first-only/);
  switchProvider(page, "openai");
  assert.equal(page.element("#llmApiKey").value, "");
  assert.equal(sandbox.getModelSettings().useSavedApiKey, true);
});

test("failed initial model read prevents automatic saves from clearing existing provider secrets", async () => {
  const { page, sandbox } = startPage();
  let posts = 0;
  sandbox.fetch = async (_url, options) => {
    if (options?.method === "POST") posts++;
    return { ok: false, json: async () => ({ error: "locked" }) };
  };
  await vm.runInContext("loadPersistedModelSettings()", sandbox);
  switchProvider(page, "local");
  await settle();
  assert.equal(posts, 0);
  assert.match(page.element("#credentialWarning").textContent, /暂停写入/);
});

test("legal notices load on demand from local files and stay plain text", async () => {
  const { page, sandbox } = startPage();
  await settle();
  const requests = [];
  const sample = "<b>test notice</b>";
  sandbox.fetch = async url => {
    requests.push(url);
    return { ok: true, text: async () => sample };
  };
  for (const [id, file] of [
    ["projectLicense", "/LICENSE"], ["projectNotices", "/NOTICE.md"],
    ["featherLicense", "/licenses/Feather-MIT.txt"],
    ["pythonLicense", "/licenses/Python-runtime.txt"], ["videoCaptionerLicense", "/licenses/VideoCaptioner-GPL-3.0.txt"]
  ]) {
    const block = page.element("#" + id);
    block.open = true;
    const toggle = page.listeners("#" + id).toggle[0];
    await toggle();
    await toggle();
    assert.equal(requests.at(-1), file);
    assert.equal(block.querySelector("pre").textContent, sample);
    assert.equal(block.querySelector("pre").innerHTML, "");
  }
  assert.equal(requests.length, 5);
});

test("resource drawer shows actual backend and rates, protects running work and distinguishes released models", async () => {
  const status = {
    memory: { available: 5 * 1024 ** 3, total: 16 * 1024 ** 3, estimated: true },
    translation: { id: "hy-mt2-1.8b", name: "Hy-MT2", state: "busy", device: "CPU", cpuFallback: true,
      limit: 2, slots: 4, activeRequests: 1, speed: 50.7, bufferBytes: 2 * 1024 ** 3 },
    recognition: { active: [{ name: "Cohere <img>", device: "Metal", rss: 128 * 1024 ** 2 }] }
  };
  const { page, sandbox } = startPage({ responses: { "/api/model-resources": status } });
  await settle();
  page.listeners("#footerGpuSummary").click[0]();
  await settle();
  assert.match(page.element("#footerGpuSummary").textContent, /Metal.*CPU 回退.*2 路/);
  const translate = page.element("#translationResources");
  assert.match(translate.innerHTML, /50.7 token\/s/);
  assert.match(translate.innerHTML, /引擎缓冲区合计/);
  assert.match(page.element("#resourceMemory").textContent, /估计可用 5.0 GiB/);
  assert.match(page.element("#recognitionResources").innerHTML, /&lt;img&gt;.*128 MiB/);
  const button = page.element("#unloadLocalModelButton");
  assert.equal(button.disabled, true);
  status.translation.state = "ready";
  status.translation.activeRequests = 0;
  status.recognition = { active: [], recent: { name: "Cohere", device: "CPU", speed: 9, finishedAt: Date.now() } };
  await sandbox.refreshModelResources();
  assert.equal(button.disabled, false);
  assert.match(page.element("#recognitionResources").innerHTML, /上次运行.*9.0 倍实时/);
  const requests = [];
  sandbox.fetch = async (url, init) => {
    if (url === "/api/local-llm/unload") {
      requests.push(JSON.parse(init.body));
      status.translation = { state: "idle" };
    }
    return { ok: true, json: async () => status };
  };
  await page.listeners("#unloadLocalModelButton").click[0]();
  await settle();
  assert.deepEqual(requests, [{ modelId: "hy-mt2-1.8b" }]);
  assert.equal(button.disabled, true);
  assert.equal(page.element("#translationState").textContent, "未加载");
  assert.match(page.element("#resourceMessage").textContent, /已保留/);
});
