// ---------------------------------------------------------------------------
// Local service token: the launcher opens this page with ?token=... and the
// local server requires it on every route except the page assets and
// /api/health. Same-origin fetch calls get it as an x-subtitle-token header
// automatically; URLs handed to the browser (downloads/media) need it as a
// query param instead — use withServerToken() for those.
// ---------------------------------------------------------------------------
const serverToken = new URLSearchParams(window.location.search).get("token") || "";

const nativeFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  if (!serverToken) {
    return nativeFetch(input, init);
  }
  const requestUrl = typeof input === "string" || input instanceof URL ? String(input) : input?.url || "";
  let sameOrigin = false;
  try {
    sameOrigin = new URL(requestUrl, window.location.href).origin === window.location.origin;
  } catch {
    sameOrigin = false;
  }
  if (!sameOrigin) {
    return nativeFetch(input, init);
  }
  const headers = new Headers(init.headers || (typeof input === "object" && input?.headers) || undefined);
  if (!headers.has("x-subtitle-token")) {
    headers.set("x-subtitle-token", serverToken);
  }
  return nativeFetch(input, { ...init, headers });
};

function withServerToken(url) {
  if (!serverToken) {
    return url;
  }
  return `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(serverToken)}`;
}

const text = {
  unsupported: "\u683c\u5f0f\u4e0d\u652f\u6301",
  imported: "\u5df2\u5bfc\u5165",
  readPending: "\u5df2\u8bfb\u53d6\u6587\u4ef6\uff0c\u7b49\u5f85\u5a92\u4f53\u5143\u6570\u636e",
  readDone: "\u5df2\u8bfb\u53d6\u5a92\u4f53\u4fe1\u606f",
  unknown: "\u672a\u77e5",
  extracting: "\u6b63\u5728\u63d0\u53d6\u97f3\u9891",
  extractDone: "\u97f3\u9891\u63d0\u53d6\u5b8c\u6210",
  extractFailed: "\u63d0\u53d6\u5931\u8d25",
  serverReady: "\u672c\u5730\u670d\u52a1\u5df2\u5c31\u7eea",
  serverOffline: "\u672c\u5730\u670d\u52a1\u672a\u542f\u52a8",
  ffmpegReady: "FFmpeg \u5df2\u5c31\u7eea",
  noFile: "\u8bf7\u5148\u9009\u62e9\u89c6\u9891",
  recognizeQueued: "\u97f3\u9891\u5df2\u5c31\u7eea\uff0c\u5373\u5c06\u5f00\u59cb\u8bed\u97f3\u8bc6\u522b",
  transcribing: "\u6b63\u5728\u8bed\u97f3\u8bc6\u522b",
  transcribeDone: "\u8bed\u97f3\u8bc6\u522b\u5b8c\u6210",
  transcribeFailed: "\u8bc6\u522b\u5931\u8d25",
  translating: "\u6b63\u5728\u667a\u80fd\u7ffb\u8bd1",
  translateDone: "\u7ffb\u8bd1\u5b8c\u6210",
  translateFailed: "\u7ffb\u8bd1\u5931\u8d25",
  exporting: "\u6b63\u5728\u538b\u5236\u5bfc\u51fa",
  exportDone: "\u538b\u5236\u5bfc\u51fa\u5b8c\u6210",
  exportFailed: "\u5bfc\u51fa\u5931\u8d25",
  cleanupDone: "\u7f13\u5b58\u5df2\u6e05\u7406",
  cancelled: "\u4efb\u52a1\u5df2\u505c\u6b62"
};

const dropZone = document.querySelector("#dropZone");
const videoInput = document.querySelector("#videoInput");
const chooseButton = document.querySelector("#chooseButton");
const onlineImportButton = document.querySelector("#onlineImportButton");
const subtitleImportButton = document.querySelector("#subtitleImportButton");
const subtitleInput = document.querySelector("#subtitleInput");
const fileTitle = document.querySelector("#fileTitle");
const fileState = document.querySelector("#fileState");
const metaSize = document.querySelector("#metaSize");
const metaDuration = document.querySelector("#metaDuration");
const metaResolution = document.querySelector("#metaResolution");
const metaType = document.querySelector("#metaType");
const nextButton = document.querySelector("#nextButton");
const retranslateButton = document.querySelector("#retranslateButton");
const openExportFolderButton = document.querySelector("#openExportFolderButton");
const topbarStep = document.querySelector(".topbar .eyebrow");
const topbarTitle = document.querySelector(".topbar h1");
const navImport = document.querySelector("#navImport");
const navTasks = document.querySelector("#navTasks");
const navSubtitles = document.querySelector("#navSubtitles");
const navExports = document.querySelector("#navExports");
const navSubtitleStyle = document.querySelector("#navSubtitleStyle");
const queueEmpty = document.querySelector("#queueEmpty");
const taskRow = document.querySelector("#taskRow");
const taskName = document.querySelector("#taskName");
const taskDetail = document.querySelector("#taskDetail");
const taskStatus = document.querySelector("#taskStatus");
const progressBar = document.querySelector("#progressBar");
const taskStopButton = document.querySelector("#taskStopButton");
const taskDownloadButton = document.querySelector("#taskDownloadButton");
const taskResumeButton = document.querySelector("#taskResumeButton");
const taskRestartButton = document.querySelector("#taskRestartButton");
// Set when a resumable step starts; called as resumeAction(restart) by the
// pinned 继续 (restart=false) / 重新开始 (restart=true) buttons after a stop.
let resumeAction = null;
// True while a user-initiated stop is in flight, so whichever endTask runs
// first (the aborted step's finally, or stopCurrentTask's) shows the
// 继续/重新开始 controls instead of clearing them.
let stoppingTask = false;

function setTaskControl(mode) {
  const show = (el, on) => {
    if (el) {
      el.classList.toggle("hidden", !on);
    }
  };
  show(taskStopButton, mode === "stop");
  show(taskDownloadButton, false);
  dockDownload = null;
  show(taskResumeButton, mode === "resume");
  show(taskRestartButton, mode === "resume");
  if (taskStopButton) taskStopButton.disabled = false;
  if (taskResumeButton) taskResumeButton.disabled = false;
  if (taskRestartButton) taskRestartButton.disabled = false;
}
const taskLog = document.querySelector("#taskLog");
const taskWarning = document.querySelector("#taskWarning");
const batchList = document.querySelector("#batchList");
const batchChooseButton = document.querySelector("#batchChooseButton");
const recentJobs = document.querySelector("#recentJobs");

function showTaskWarning(message, options = {}) {
  if (!taskWarning) {
    return;
  }
  if (!message) {
    taskWarning.textContent = "";
    taskWarning.classList.add("hidden");
    return;
  }
  taskWarning.textContent = `⚠ ${message}`;
  // 降级完成（XXL CUDA→CPU、改用内置引擎等）时在警示后给出“重试”入口，
  // 点击清警示并用现有 transcribeAudio 重入逻辑重跑当前识别。
  if (typeof options.onRetry === "function") {
    const retryButton = document.createElement("button");
    retryButton.type = "button";
    retryButton.className = "task-warning-retry";
    retryButton.textContent = "重试";
    retryButton.addEventListener("click", () => {
      showTaskWarning("");
      options.onRetry();
    });
    taskWarning.appendChild(retryButton);
  }
  taskWarning.classList.remove("hidden");
}
const runtimeStatus = document.querySelector("#runtimeStatus");
const runtimeCard = document.querySelector(".runtime-card");
const headerGpuStatus = document.querySelector("#headerGpuStatus");
const headerCudaStatus = document.querySelector("#headerCudaStatus");
const checkFfmpegButton = document.querySelector("#checkFfmpegButton");
const installFfmpegButton = document.querySelector("#installFfmpegButton");
const headerCheckCudaButton = document.querySelector("#headerCheckCudaButton");
const headerInstallCudaButton = document.querySelector("#headerInstallCudaButton");
const stepImport = document.querySelector("#stepImport");
const stepExtract = document.querySelector("#stepExtract");
const stepTranscribe = document.querySelector("#stepTranscribe");
const stepExport = document.querySelector("#stepExport");
const cleanupButton = document.querySelector("#cleanupButton");
const subtitlePanel = document.querySelector("#subtitlePanel");
const subtitleTitle = document.querySelector("#subtitleTitle");
const subtitleCount = document.querySelector("#subtitleCount");
const subtitleRows = document.querySelector("#subtitleRows");
const subtitleTableWrap = document.querySelector(".subtitle-table-wrap");
const saveSubtitlesButton = document.querySelector("#saveSubtitlesButton");
const subtitleDownloadSection = document.querySelector("#subtitleDownloadSection");
const subtitleDownloadSelect = document.querySelector("#subtitleDownloadSelect");
const subtitleDownloadButton = document.querySelector("#subtitleDownloadButton");
const batchDownloadButton = document.querySelector("#batchDownloadButton");
const modelSettingsButton = document.querySelector("#modelSettingsButton");
const settingsPanel = document.querySelector("#settingsPanel");
const settingsBackdrop = document.querySelector("#settingsBackdrop");
const settingsTabs = document.querySelectorAll(".settings-tab");
const settingsPages = document.querySelectorAll(".settings-page");
const closeSettingsButton = document.querySelector("#closeSettingsButton");
const saveSettingsButton = document.querySelector("#saveSettingsButton");
const testModelButton = document.querySelector("#testModelButton");
const asrModel = document.querySelector("#asrModel");
const asrLanguage = document.querySelector("#asrLanguage");
const asrChineseEngine = document.querySelector("#asrChineseEngine");
const asrChineseEngineHint = document.querySelector("#asrChineseEngineHint");
const cohereRetryWindows = document.querySelector("#cohereRetryWindows");
const cohereAsrModel = document.querySelector("#cohereAsrModel");
const refreshCohereAsrButton = document.querySelector("#refreshCohereAsrButton");
const funAsrAutoHint = document.querySelector("#funAsrAutoHint");
const funRuntimeState = document.querySelector("#funRuntimeState");
const funRuntimeNote = document.querySelector("#funRuntimeNote");
const installFunRuntime = document.querySelector("#installFunRuntime");
const asrDeviceField = document.querySelector("#asrDeviceField");
const xxlEngineAction = document.querySelector("#xxlEngineAction");
const downloadCohereAsrButton = document.querySelector("#downloadCohereAsrButton");
const deleteCohereAsrButton = document.querySelector("#deleteCohereAsrButton");
const cohereAsrStatus = document.querySelector("#cohereAsrStatus");
const cohereDevice = document.querySelector("#cohereDevice");
const cohereDeviceStatus = document.querySelector("#cohereDeviceStatus");
const asrDevice = document.querySelector("#asrDevice");
const asrComputeType = document.querySelector("#asrComputeType");
const asrVadFilter = document.querySelector("#asrVadFilter");
const asrVadThreshold = document.querySelector("#asrVadThreshold");
const asrVadMethod = document.querySelector("#asrVadMethod");
const asrVadSilence = document.querySelector("#asrVadSilence");
const asrWordTimestamps = document.querySelector("#asrWordTimestamps");
const asrDenoiseMode = document.querySelector("#asrDenoiseMode");
const asrDiarize = document.querySelector("#asrDiarize");
const asrMaxSpeakers = document.querySelector("#asrMaxSpeakers");
const asrDiarizationEngine = document.querySelector("#asrDiarizationEngine");
const speakerModelName = document.querySelector("#speakerModelName");
const speakerModelState = document.querySelector("#speakerModelState");
const speakerModelStatus = document.querySelector("#speakerModelStatus");
const refreshSpeakerModelsButton = document.querySelector("#refreshSpeakerModelsButton");
const downloadSpeakerModelButton = document.querySelector("#downloadSpeakerModelButton");
const speakerRuntimeName = document.querySelector("#speakerRuntimeName");
const speakerRuntimeState = document.querySelector("#speakerRuntimeState");
const speakerRuntimeStatus = document.querySelector("#speakerRuntimeStatus");
const installSpeakerRuntimeButton = document.querySelector("#installSpeakerRuntimeButton");
const asrHfToken = document.querySelector("#asrHfToken");
const asrHfTokenOption = document.querySelector("#asrHfTokenOption");
const asrDiarizeDevice = document.querySelector("#asrDiarizeDevice");
const asrDiarizeDeviceOption = document.querySelector("#asrDiarizeDeviceOption");
const denoiseAction = document.querySelector("#denoiseAction");
const denoiseStatus = document.querySelector("#denoiseStatus");
const installDenoiseButton = document.querySelector("#installDenoiseButton");
const xxlEngineStatus = document.querySelector("#xxlEngineStatus");
const downloadXxlEngineButton = document.querySelector("#downloadXxlEngineButton");
const xxlEngineMissingHint = document.querySelector("#xxlEngineMissingHint");
const downloadAsrButton = document.querySelector("#downloadAsrButton");
const whisperDownloadStatus = document.querySelector("#whisperDownloadStatus");
const deleteAsrModelButton = document.querySelector("#deleteAsrModelButton");
const refreshAsrModelsButton = document.querySelector("#refreshAsrModelsButton");
const asrModelStatus = document.querySelector("#asrModelStatus");
const cudaStatus = document.querySelector("#cudaStatus");
const checkCudaButton = document.querySelector("#checkCudaButton");
const installCudaButton = document.querySelector("#installCudaButton");
const cudaStopButton = document.querySelector("#cudaStopButton");
const cudaTransfer = document.querySelector("#cudaTransfer");
const cudaTransferTitle = document.querySelector("#cudaTransferTitle");
const cudaTransferPercent = document.querySelector("#cudaTransferPercent");
const cudaTransferBar = document.querySelector("#cudaTransferBar");
const cudaTransferInfo = document.querySelector("#cudaTransferInfo");
const cudaTransferNote = document.querySelector("#cudaTransferNote");
const settingsFfmpegStatus = document.querySelector("#settingsFfmpegStatus");
const settingsCheckFfmpegButton = document.querySelector("#settingsCheckFfmpegButton");
const settingsInstallFfmpegButton = document.querySelector("#settingsInstallFfmpegButton");
const llmProvider = document.querySelector("#llmProvider");
const llmApiKey = document.querySelector("#llmApiKey");
const llmNoApiKeyOption = document.querySelector("#llmNoApiKeyOption");
const llmNoApiKey = document.querySelector("#llmNoApiKey");
const llmSkipMusicTranslation = document.querySelector("#llmSkipMusicTranslation");
const ignoreTranslationMemory = document.querySelector("#ignoreTranslationMemory");
const confirmFreshTranslation = document.querySelector("#confirmFreshTranslation");
const llmBaseUrl = document.querySelector("#llmBaseUrl");
const llmModel = document.querySelector("#llmModel");
const localLlmModel = document.querySelector("#localLlmModel");
const downloadLocalLlmButton = document.querySelector("#downloadLocalLlmButton");
const deleteLocalLlmButton = document.querySelector("#deleteLocalLlmButton");
const localLlmStatus = document.querySelector("#localLlmStatus");
const llmModelOptions = document.querySelector("#llmModelOptions");
const llmModelSuggestions = document.querySelector("#llmModelSuggestions");
const refreshLlmModelsButton = document.querySelector("#refreshLlmModelsButton");
const targetLanguage = document.querySelector("#targetLanguage");
const translationBatchSize = document.querySelector("#translationBatchSize");
const asrCorrectionMode = document.querySelector("#asrCorrectionMode");
const correctionProvider = document.querySelector("#correctionProvider");
const correctionHint = document.querySelector("#correctionHint");
const translationGlossary = document.querySelector("#translationGlossary");
const settingsStatus = document.querySelector("#settingsStatus");
const exportPanel = document.querySelector("#exportPanel");
const exportBackdrop = document.querySelector("#exportBackdrop");
const exportStatus = document.querySelector("#exportStatus");
const resultList = document.querySelector("#resultList");
const exportPreflight = document.querySelector("#exportPreflight");
const closeExportButton = document.querySelector("#closeExportButton");
const subtitleMode = document.querySelector("#subtitleMode");
const exportCrf = document.querySelector("#exportCrf");
const exportPreset = document.querySelector("#exportPreset");
const exportOutputDir = document.querySelector("#exportOutputDir");
const chooseExportFolderButton = document.querySelector("#chooseExportFolderButton");
const resetExportFolderButton = document.querySelector("#resetExportFolderButton");
const subtitleFont = document.querySelector("#subtitleFont");
// libass on macOS (CoreText) cannot reach Microsoft YaHei or PingFang SC: most
// CJK glyphs burn in as boxes. These ship with macOS and render Chinese and
// Japanese; the first is the default (server.js defaultSubtitleFontName).
const MAC_SUBTITLE_FONTS = ["Hiragino Sans GB", "Hiragino Sans", "Heiti SC", "Songti SC", "Hiragino Mincho ProN", "Arial Unicode MS"];
const isMacClient = /Macintosh|Mac OS X/.test(navigator.userAgent);
const defaultSubtitleFont = isMacClient ? MAC_SUBTITLE_FONTS[0] : "Microsoft YaHei";
if (isMacClient) {
  subtitleFont.replaceChildren(...MAC_SUBTITLE_FONTS.map((name) => new Option(name, name)));
}
const subtitleFontSize = document.querySelector("#subtitleFontSize");
const subtitleSecondaryFontSize = document.querySelector("#subtitleSecondaryFontSize");
const subtitleOutline = document.querySelector("#subtitleOutline");
const subtitleShadow = document.querySelector("#subtitleShadow");
const subtitleMarginV = document.querySelector("#subtitleMarginV");
const subtitleDisplayTiming = document.querySelector("#subtitleDisplayTiming");
const subtitleSpeakerColors = document.querySelector("#subtitleSpeakerColors");
const subtitleSourceColor = document.querySelector("#subtitleSourceColor");
const subtitleTranslatedColor = document.querySelector("#subtitleTranslatedColor");
const cleanupAfterExport = document.querySelector("#cleanupAfterExport");
const appConfirmBackdrop = document.querySelector("#appConfirmBackdrop");
const appConfirmDialog = appConfirmBackdrop?.querySelector(".app-modal");
const appConfirmEyebrow = document.querySelector("#appConfirmEyebrow");
const appConfirmTitle = document.querySelector("#appConfirmTitle");
const appConfirmMessage = document.querySelector("#appConfirmMessage");
const appConfirmDetail = document.querySelector("#appConfirmDetail");
const appConfirmAlternate = document.querySelector("#appConfirmAlternate");
const appConfirmPrimary = document.querySelector("#appConfirmPrimary");
const appConfirmSecondary = document.querySelector("#appConfirmSecondary");
const appConfirmClose = document.querySelector("#appConfirmClose");
const onlineImportBackdrop = document.querySelector("#onlineImportBackdrop");
const onlineImportClose = document.querySelector("#onlineImportClose");
const onlineImportCancel = document.querySelector("#onlineImportCancel");
const onlineImportStart = document.querySelector("#onlineImportStart");
const onlineVideoUrl = document.querySelector("#onlineVideoUrl");
const onlineVideoOutputDir = document.querySelector("#onlineVideoOutputDir");
const chooseOnlineVideoFolderButton = document.querySelector("#chooseOnlineVideoFolderButton");
const onlineVideoQuality = document.querySelector("#onlineVideoQuality");
const onlineVideoProxy = document.querySelector("#onlineVideoProxy");
const onlineVideoCookies = document.querySelector("#onlineVideoCookies");
const chooseOnlineVideoCookiesButton = document.querySelector("#chooseOnlineVideoCookiesButton");
const updateYtDlpButton = document.querySelector("#updateYtDlpButton");
const onlineImportStatus = document.querySelector("#onlineImportStatus");
const mainGrid = document.querySelector(".main-grid");
const inspectPanel = document.querySelector(".inspect-panel");
const queuePanel = document.querySelector(".queue-panel");
const workflowSteps = [stepImport, stepExtract, stepTranscribe, stepExport];
let sideSettingsPanel = null;
let asrSettingsBlock = null;
let llmSettingsBlock = null;
let styleSettingsBlock = null;
let llmConfigAlert = null;
let lastLlmConfigError = "";

// Studio UI redesign elements & state (declared above startup calls so init
// helpers never hit a TDZ error under saved configs).
const STUDIO_SPEAKER_HEX_PALETTE = [
  "#f98f5b",
  "#6fd66f",
  "#5bc0f9",
  "#7a7ae9",
  "#ea7f9d",
  "#eac85b",
  "#c88fea",
  "#48e0b5"
];
const STUDIO_THEME_KEY = "aiSubtitleStudioTheme";
const STUDIO_DOCK_HEIGHT_KEY = "aiSubtitleStudioDockHeight";
const topbarEngineChip = document.querySelector("#topbarEngineChip");
const topbarEngineLabel = document.querySelector("#topbarEngineLabel");
const themeToggleButton = document.querySelector("#themeToggleButton");
const themeToggleLabel = document.querySelector("#themeToggleLabel");
const railLogToggle = document.querySelector("#railLogToggle");
const envHealthButton = document.querySelector("#envHealthButton");
const runtimeSummary = document.querySelector("#runtimeSummary");
const runtimeAsrHint = document.querySelector("#runtimeAsrHint");
const runtimeAsrMessage = document.querySelector("#runtimeAsrMessage");
const runtimeAsrAction = document.querySelector("#runtimeAsrAction");
const stepEnvironment = document.querySelector("#stepEnvironment");
const stepEnvironmentMessage = document.querySelector("#stepEnvironmentMessage");
const stepEnvironmentAction = document.querySelector("#stepEnvironmentAction");
const studioPreviewMeta = document.querySelector("#studioPreviewMeta");
const studioPreviewStage = document.querySelector("#studioPreviewStage");
const studioPreviewRes = document.querySelector("#studioPreviewRes");
const studioPreviewSpeaker = document.querySelector("#studioPreviewSpeaker");
const studioPreviewSpeakerDot = document.querySelector("#studioPreviewSpeakerDot");
const studioPreviewSpeakerLabel = document.querySelector("#studioPreviewSpeakerLabel");
const studioPreviewTranslated = document.querySelector("#studioPreviewTranslated");
const studioPreviewSource = document.querySelector("#studioPreviewSource");
const studioPreviewPlayBtn = document.querySelector("#studioPreviewPlayBtn");
const studioPreviewProgress = document.querySelector("#studioPreviewProgress");
const studioPreviewTime = document.querySelector("#studioPreviewTime");
const studioPreviewAudio = document.querySelector("#studioPreviewAudio");
const exportPreviewStyleBadge = document.querySelector("#exportPreviewStyleBadge");
const exportPreviewStage = document.querySelector("#exportPreviewStage");
const exportPreviewTime = document.querySelector("#exportPreviewTime");
const exportPreviewSpeaker = document.querySelector("#exportPreviewSpeaker");
const exportPreviewSpeakerDot = document.querySelector("#exportPreviewSpeakerDot");
const exportPreviewSpeakerLabel = document.querySelector("#exportPreviewSpeakerLabel");
const exportPreviewTranslated = document.querySelector("#exportPreviewTranslated");
const exportPreviewSource = document.querySelector("#exportPreviewSource");
const subtitleSearchInput = document.querySelector("#subtitleSearchInput");
const subtitleSearchClear = document.querySelector("#subtitleSearchClear");
const subtitleSpeakerFilters = document.querySelector("#subtitleSpeakerFilters");
const subtitleFilterMeta = document.querySelector("#subtitleFilterMeta");
const bottomLogDock = document.querySelector("#bottomLogDock");
const logResizeHandle = document.querySelector("#logResizeHandle");
const copyLogButton = document.querySelector("#copyLogButton");
const dockTabs = document.querySelectorAll(".dock-tab");
const dockSizeButtons = document.querySelectorAll(".dock-size-btn");
const dockBatchBadge = document.querySelector("#dockBatchBadge");
const dockHistoryBadge = document.querySelector("#dockHistoryBadge");
const footerHealthDot = document.querySelector("#footerHealthDot");
const footerRuntimeSummary = document.querySelector("#footerRuntimeSummary");
const footerGpuSummary = document.querySelector("#footerGpuSummary");
const footerEngineSummary = document.querySelector("#footerEngineSummary");
const footerLogToggle = document.querySelector("#footerLogToggle");
const footerLogLabel = document.querySelector("#footerLogLabel");
let currentAudioFile = null;
let selectedSubtitleIndex = -1;
let subtitleSearchQuery = "";
let subtitleSpeakerFilter = "all";
let studioDockLastOpenHeight = 200;
let studioPreviewStopSec = null;
let studioPreviewPending = null;
let studioPreviewGeneration = 0;
let settingsDrawerOpen = false;

const providerDefaults = {
  gemini: { baseUrl: "https://generativelanguage.googleapis.com/v1beta", model: "gemini-3-flash-preview", batchSize: 10 },
  openai: { baseUrl: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  claude: { baseUrl: "https://api.anthropic.com", model: "claude-3-5-haiku-latest" },
  openrouter: { baseUrl: "https://openrouter.ai/api/v1", model: "openai/gpt-4o-mini" },
  local: { baseUrl: "", model: "", noApiKey: true },
  "openai-compatible": { baseUrl: "http://127.0.0.1:8000/v1", model: "", noApiKey: false },
  custom: { baseUrl: "", model: "" }
};

// Read while the saved settings are applied at startup, so these stay above
// the startup calls (an access before the declaration stops the whole script).
let latestLocalLlmStatus = null;
let localLlmDownloadInProgress = false;
let savedLocalLlmModelId = "";
const COHERE_SUPPORTED_LANGUAGES = new Set(["auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]);
let latestCohereAsrStatus = null;
let cohereStatusRequest = 0;
let cohereStatusError = "";
let cohereAsrDownloadInProgress = false;
let speakerModelStatuses = null;
let speakerModelProbe = 0;
let speakerModelBusy = false;
let speakerRuntimeBusy = false;
let savedCohereAsrModelId = "";
let latestXxlEngineStatus = null;
let xxlDownloadInProgress = false;

let selectedFile = null;
let selectedFilePath = "";
let currentJobId = null;
let currentStage = "import";
let currentTranscriptFile = null;
let currentTranslatedFile = null;
let currentBilingualFile = null;
let currentTranslatedAssFile = null;
let currentBilingualAssFile = null;
let currentTranslatedVttFile = null;
let currentBilingualVttFile = null;
let currentStyledSubtitleFile = null;
let currentExportFile = null;
let currentSubtitleSegments = [];
// File names alone cannot distinguish a late response after A -> B -> A.
let subtitleLoadSequence = 0;
let ffmpegState = "checking";
let ffmpegProbe = 0;
let latestCudaStatus = null;
let checkingCuda = true;
let installingCuda = false;
let currentDownload = null;
let dockDownload = null;
const interruptedDownloads = new Map();
const downloadStops = new Map();
let cudaTransferState = { phase: "idle" };
let cudaControlPending = false;
let cudaInstallPromise = null;
let activeWorkflowStep = "import";
let stageWorkbench = null;
let audioStage = null;
let sideSettingsScroll = null;
let activeTaskController = null;
let activeTaskId = "";
// Multi-file batch state (declared here so init-time updateActionButtons/
// canOpenWorkflowStep can read batchMode without a TDZ error).
let batchMode = false;
let batchItems = [];
let batchActive = false;
let batchController = null;
let batchCurrentTaskId = "";
let batchStopRequested = false;
let batchSelectedIndex = -1;
let activeTaskJobId = "";
let denoiseInstalled = null;
let whisperModels = null;
let preferredWhisperId = "";
let whisperModelBusy = false;
let whisperListRequest = 0;
let lastAsrEngine = "whisper";
let funStatusRequest = 0;
let funStatus = null;
let asrModelCheckFailed = false;
let utilityProgressTimer = null;
let taskLogPollTimer = null;
let taskLogPollFailures = 0;
let taskLogServerUnreachable = false;
let taskLogPollInFlight = false;
// The task log box shows one entry per task, in order: the server's lines
// plus local notes. A step that chains straight into the next (extraction ->
// recognition) keeps its entry above the next one; any other task starts the
// box afresh.
let taskLogEntries = [];
// A status poll without an answer within this time counts as a failed poll.
// A backend whose event loop is blocked (e.g. a synchronous first-run
// dependency probe) never rejects the request, so without a timeout the
// outage went unnoticed and polls piled up; one poll is in flight at a time.
const TASK_STATUS_POLL_TIMEOUT_MS = 4000;
let subtitleDownloadUserPicked = false;
let pendingDeleteAsrModel = "";
let pendingDeleteAsrTimer = null;
let modelSettingsSaveTimer = null;
let modelSettingsRevision = 0;
let modelSettingsWrite = Promise.resolve();
let startupProfileEdits = new Set();
let saveAfterModelLoad = false;
// The select has already changed when its event fires. Keep the identity
// of the form being left so even edits inside the debounce interval survive.
let displayedModelProvider = "";
const inactiveModelProfiles = new Map();
let appSettingsSaveTimer = null;
let appSettingsWrite = Promise.resolve();
let hfTokenEdited = false;
// Delay replacing a legacy browser copy until the server has confirmed
// migration. Never write a newly entered credential to localStorage.
const pendingBrowserMigration = new Set();
const browserCredentials = new Map();
const savedCredentials = new Map();
let credentialBusy = "";
let modelLoadFailed = false;
const credentialWarnings = new Map();
let activeAppConfirmFinish = null;
let llmAvailableModels = [];
const exportOutputDirKey = "ai-subtitle-export-output-dir";
const onlineVideoOutputDirKey = "ai-subtitle-online-video-output-dir";
const onlineVideoQualityKey = "ai-subtitle-online-video-quality";
const onlineVideoProxyKey = "ai-subtitle-online-video-proxy";
const onlineVideoCookiesKey = "ai-subtitle-online-video-cookies";

function showAppConfirm(options = {}) {
  const title = options.title || "\u9700\u8981\u786e\u8ba4";
  const message = options.message || "";
  const detail = options.detail || "";
  const fallbackText = [title, message, detail].filter(Boolean).join("\n\n");
  if (!appConfirmBackdrop || !appConfirmDialog || !appConfirmPrimary || !appConfirmSecondary) {
    return Promise.resolve(window.confirm(fallbackText));
  }

  return new Promise((resolve) => {
    // Re-entrant call: close the previous dialog as "cancelled" first, so two
    // sets of listeners never stack on the same buttons.
    activeAppConfirmFinish?.(false);
    const tone = options.tone || "warning";
    const finish = (value) => {
      appConfirmAlternate?.removeEventListener("click", onAlternate);
      appConfirmPrimary.removeEventListener("click", onPrimary);
      appConfirmSecondary.removeEventListener("click", onSecondary);
      appConfirmClose?.removeEventListener("click", onSecondary);
      document.removeEventListener("keydown", onKeydown);
      appConfirmBackdrop.classList.add("hidden");
      appConfirmBackdrop.setAttribute("aria-hidden", "true");
      if (activeAppConfirmFinish === finish) {
        activeAppConfirmFinish = null;
      }
      resolve(value);
    };
    activeAppConfirmFinish = finish;
    document.querySelector("#confirmFreshRow")?.classList.toggle("hidden", options.freshTranslation == null);
    if (confirmFreshTranslation) confirmFreshTranslation.checked = options.freshTranslation === true;
    const onAlternate = () => finish(options.alternateValue);
    const onPrimary = () => finish(true);
    const onSecondary = () => finish(false);
    const onKeydown = (event) => {
      if (event.key === "Escape") {
        finish(false);
      }
    };

    appConfirmDialog.classList.remove("warning", "danger");
    if (tone === "warning" || tone === "danger") {
      appConfirmDialog.classList.add(tone);
    }
    if (appConfirmEyebrow) {
      appConfirmEyebrow.textContent = options.eyebrow || "\u64cd\u4f5c\u63d0\u793a";
    }
    if (appConfirmTitle) {
      appConfirmTitle.textContent = title;
    }
    if (appConfirmMessage) {
      appConfirmMessage.textContent = message;
    }
    if (appConfirmDetail) {
      appConfirmDetail.textContent = detail;
      appConfirmDetail.classList.toggle("hidden", !detail);
    }
    appConfirmPrimary.textContent = options.primaryText || "\u786e\u5b9a";
    // secondaryText: null renders a notification-only dialog (primary button only).
    const hasSecondary = options.secondaryText !== null;
    appConfirmSecondary.classList.toggle("hidden", !hasSecondary);
    if (hasSecondary) {
      appConfirmSecondary.textContent = options.secondaryText || "\u53d6\u6d88";
    }

    if (appConfirmAlternate) {
      appConfirmAlternate.classList.toggle("hidden", !options.alternateText);
      appConfirmAlternate.textContent = options.alternateText || "";
      if (options.alternateText) appConfirmAlternate.addEventListener("click", onAlternate);
    }
    appConfirmPrimary.addEventListener("click", onPrimary);
    appConfirmSecondary.addEventListener("click", onSecondary);
    appConfirmClose?.addEventListener("click", onSecondary);
    document.addEventListener("keydown", onKeydown);
    appConfirmBackdrop.classList.remove("hidden");
    appConfirmBackdrop.setAttribute("aria-hidden", "false");
    appConfirmPrimary.focus();
  });
}

initStudioShellUi();
setupStageWorkbench();
setWorkflowView("import");
loadAsrSettings();
loadModelSettings();
const startupModelSettings = loadPersistedModelSettings();
const migratedLocalStyle = loadSubtitleStyleSettings();
loadExportOutputDir();
loadExportSettings();
renderEnvironment();
updateLiveSubtitlePreviews();
const startupAppSettings = loadPersistedAppSettings();
// Read the saved engine first. A cold FFmpeg or Python check can otherwise
// occupy the local server until the settings request times out.
const startupServerCheck = startupAppSettings.then(checkServer);
// Opened subtitle files use the persisted target language and style.
const startupSettingsReady = Promise.allSettled([startupModelSettings, startupAppSettings, startupServerCheck]);
loadRecentJobs();
refreshAsrModels();
refreshCohereAsrStatus();
refreshLocalLlmStatus();
startupAppSettings.then(() => {
  refreshSpeakerModels();
  refreshDenoiseStatus();
  refreshCudaStatus();
});
// Subtitle files opened with the app (Finder "Open With", double-click, a
// file on the command line): listen first, then take the early arrivals.
if (window.subtitleBridge?.onOpenSubtitleFiles) {
  window.subtitleBridge.onOpenSubtitleFiles(openSubtitleFiles);
  Promise.resolve(window.subtitleBridge.takePendingSubtitleFiles?.())
    .then(openSubtitleFiles)
    .catch(() => {});
}

const openPicker = async () => {
  if (window.subtitleBridge?.chooseVideo) {
    const fileInfo = await window.subtitleBridge.chooseVideo();
    if (fileInfo) {
      loadVideo(createVideoDescriptor(fileInfo), fileInfo.path, fileInfo.url);
    }
    return;
  }
  videoInput.click();
};

chooseButton.addEventListener("click", openPicker);
onlineImportButton?.addEventListener("click", openOnlineImportDialog);
subtitleImportButton?.addEventListener("click", chooseSubtitleFiles);
subtitleInput?.addEventListener("change", (event) => {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  openSubtitleFiles(files);
});
onlineImportClose?.addEventListener("click", closeOnlineImportDialog);
onlineImportCancel?.addEventListener("click", closeOnlineImportDialog);
onlineImportBackdrop?.addEventListener("click", (event) => {
  if (event.target === onlineImportBackdrop) {
    closeOnlineImportDialog();
  }
});
onlineImportStart?.addEventListener("click", importOnlineVideo);
chooseOnlineVideoFolderButton?.addEventListener("click", chooseOnlineVideoFolder);
chooseOnlineVideoCookiesButton?.addEventListener("click", chooseOnlineVideoCookies);
updateYtDlpButton?.addEventListener("click", updateYtDlp);

videoInput.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (file) {
    if (!isSupportedVideoFile(file)) {
      setState(fileState, text.unsupported, "error");
    } else {
      loadVideo(file, await getLocalFilePath(file));
    }
  }
  event.target.value = "";
});

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  });
});

dropZone.addEventListener("drop", async (event) => {
  const files = Array.from(event.dataTransfer.files || []);
  const [file] = files;
  if (!file) {
    return;
  }

  // Dropped subtitle files open like "Open With" / 导入字幕文件 (local paths in
  // the desktop app, uploaded content in browser mode).
  const subtitleFiles = files.filter((entry) => isSubtitleFileName(entry.name));
  if (subtitleFiles.length > 0) {
    openSubtitleFiles(await Promise.all(subtitleFiles.map(async (entry) => (await getLocalFilePath(entry)) || entry)));
    return;
  }

  if (!isSupportedVideoFile(file)) {
    setState(fileState, text.unsupported, "error");
    return;
  }

  if (!(await confirmStopActiveTask())) {
    return;
  }

  loadVideo(file, await getLocalFilePath(file));
});

nextButton.addEventListener("click", handlePrimaryAction);
retranslateButton.addEventListener("click", async () => {
  await translateSubtitles({ force: true });
});

async function handlePrimaryAction() {
  if (batchMode) {
    await handleBatchPrimaryAction();
    return;
  }

  if (!selectedFile && !currentJobId) {
    taskDetail.textContent = text.noFile;
    return;
  }

  if (activeWorkflowStep === "import") {
    setWorkflowView("extract");
    return;
  }

  if (activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe") {
    if (currentJobId) {
      await transcribeAudio({ force: ["transcribed", "translated", "exported"].includes(currentStage) });
      return;
    }
    await extractAudio(selectedFile);
    return;
  }

  if (activeWorkflowStep === "translate") {
    if (currentStage === "transcribed") {
      await translateSubtitles();
      return;
    }
    setWorkflowView("export");
    return;
  }

  if (activeWorkflowStep === "export") {
    await exportVideo();
    return;
  }

  if (currentStage === "audio-extracted") {
    await transcribeAudio();
    return;
  }

  if (currentStage === "transcribed") {
    await translateSubtitles();
    return;
  }

  if (currentStage === "translated") {
    if (activeWorkflowStep !== "export") {
      setWorkflowView("export");
      nextButton.textContent = "\u5f00\u59cb\u538b\u5236\u5bfc\u51fa";
      return;
    }
    await exportVideo();
    return;
  }

  if (currentStage === "exported") {
    if (activeWorkflowStep !== "export") {
      setWorkflowView("export");
      nextButton.textContent = "\u91cd\u65b0\u538b\u5236\u5bfc\u51fa";
      return;
    }
    await exportVideo();
    return;
  }

  await extractAudio(selectedFile);
}

// Batch mode: the step button runs the current step for ALL files, using the
// settings the user just configured in the side panel — same step gating as
// the single-file flow, so each settings page stays meaningful.
async function handleBatchPrimaryAction() {
  if (!batchItems.length) {
    return;
  }
  if (!(await ensureSubtitleEditsSaved())) {
    return;
  }
  if (activeWorkflowStep === "import") {
    setWorkflowView("transcribe");
    return;
  }
  if (activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe") {
    // All recognized already → the button reads "重新批量识别" = redo all.
    const allRecognized = batchItems.every((item) => item.transcriptFile);
    await runBatchRecognize({ restart: allRecognized });
    return;
  }
  if (activeWorkflowStep === "translate") {
    if (!ignoreTranslationMemory.checked && batchItems.every((item) => itemTranslated(item))) {
      setWorkflowView("export");
      return;
    }
    await runBatchTranslate();
    return;
  }
  if (activeWorkflowStep === "export") {
    // All exported already → the button reads "重新批量压制" = redo all.
    const allExported = batchItems.every((item) => item.exportFile);
    await runBatchExport({ restart: allExported });
    return;
  }
}

cleanupButton.addEventListener("click", async () => {
  const confirmed = await showAppConfirm({
    title: "\u6e05\u7406\u4efb\u52a1\u7f13\u5b58",
    message: "\u5c06\u6e05\u7a7a\u5f53\u524d\u4efb\u52a1\u5217\u8868\uff0c\u5e76\u5220\u9664\u4e0a\u4f20\u89c6\u9891\u548c\u4e2d\u95f4 WAV \u97f3\u9891\u7f13\u5b58\u3002",
    detail: "\u5df2\u751f\u6210\u7684\u5b57\u5e55\u548c\u5bfc\u51fa\u89c6\u9891\u6587\u4ef6\u4f1a\u4fdd\u7559\u3002",
    primaryText: "\u786e\u8ba4\u6e05\u7406",
    secondaryText: "\u53d6\u6d88",
    tone: "danger"
  });
  if (!confirmed) {
    return;
  }

  try {
    const response = await fetch("/api/cleanup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "all-temp" })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u6e05\u7406\u5931\u8d25");
    }

    // Every job went with the temp files; drop the one on screen too. The
    // cache size goes into the message: runtimeStatus is the FFmpeg badge.
    if (currentJobId) {
      resetCurrentJobAfterDelete();
    }
    taskDetail.textContent = `${text.cleanupDone}: ${result.deleted.length} files / ${result.cache.totalSize}`;
    renderRecentJobs([]);
  } catch (error) {
    taskDetail.textContent = error.message;
  }
});

saveSubtitlesButton.addEventListener("click", saveSubtitleEdits);
openExportFolderButton.addEventListener("click", () => openOutputFolder("exports", { folder: exportOutputDir.value.trim() }));
closeExportButton.addEventListener("click", closeExportPanel);
exportBackdrop.addEventListener("click", closeExportPanel);
checkFfmpegButton.addEventListener("click", refreshFfmpegStatus);
bindDownload(installFfmpegButton, "headerFfmpegStopButton", installFfmpeg);
settingsCheckFfmpegButton.addEventListener("click", refreshFfmpegStatus);
bindDownload(settingsInstallFfmpegButton, "ffmpegStopButton", installFfmpeg);
subtitleMode.addEventListener("change", () => {
  saveExportSettings();
  renderResultFiles();
  runExportPreflight();
  updateLiveSubtitlePreviews();
});
for (const control of [exportCrf, exportPreset, cleanupAfterExport]) {
  control.addEventListener("input", saveExportSettings);
  control.addEventListener("change", saveExportSettings);
}
chooseExportFolderButton.addEventListener("click", chooseExportFolder);
resetExportFolderButton.addEventListener("click", () => {
  exportOutputDir.value = "";
  localStorage.removeItem(exportOutputDirKey);
  saveExportSettings();
  runExportPreflight();
});
subtitleDownloadSelect.addEventListener("change", () => {
  subtitleDownloadUserPicked = true;
  updateSubtitleDownloadButton();
});
subtitleDownloadButton.addEventListener("click", refreshSubtitleBeforeDownload);
batchDownloadButton?.addEventListener("click", downloadBatchSubtitles);
taskStopButton.addEventListener("click", stopCurrentTask);
taskDownloadButton.addEventListener("click", downloadPrimaryAction);
const headerCudaStopButton = document.querySelector("#headerCudaStopButton");
headerCudaStopButton.addEventListener("click", () => interruptCuda("stop"));
cudaStopButton.addEventListener("click", () => interruptCuda("stop"));
taskResumeButton.addEventListener("click", () => {
  const action = resumeAction;
  if (action) {
    action(false);
  }
});
taskRestartButton.addEventListener("click", () => {
  const action = resumeAction;
  if (action) {
    action(true);
  }
});

navImport.addEventListener("click", () => {
  setWorkflowView("import");
  scrollToPanel(mainGrid, navImport);
});
navTasks.addEventListener("click", () => {
  ensureStudioDockOpen();
  setStudioDockTab(batchMode && batchItems.length ? "batch" : "history");
  setActiveNav(navTasks);
});
navSubtitles.addEventListener("click", () => {
  if (!canOpenWorkflowStep("transcribe")) {
    taskDetail.textContent = "\u8bf7\u5148\u5b8c\u6210\u8bed\u97f3\u8bc6\u522b";
    ensureStudioDockOpen();
    setStudioDockTab("log");
    setActiveNav(navTasks);
    return;
  }
  setWorkflowView(currentStage === "translated" || currentStage === "exported" ? "translate" : "transcribe");
  scrollToPanel(mainGrid, navSubtitles);
});
navExports.addEventListener("click", () => {
  if (!canOpenWorkflowStep("export")) {
    taskDetail.textContent = "\u8bf7\u5148\u5b8c\u6210\u667a\u80fd\u7ffb\u8bd1";
    ensureStudioDockOpen();
    setStudioDockTab("log");
    setActiveNav(navTasks);
    return;
  }
  setWorkflowView("export");
  showExportPanelIfNeeded();
  scrollToPanel(mainGrid, navExports);
});
navSubtitleStyle.addEventListener("click", () => {
  if (canOpenWorkflowStep("export")) {
    setWorkflowView("export");
    setTimeout(() => subtitleFont.focus(), 250);
    return;
  }
  openModelSettings("style");
});

modelSettingsButton.addEventListener("click", () => {
  const defaultTab = activeWorkflowStep === "translate"
    ? "llm"
    : activeWorkflowStep === "export"
      ? "style"
      : "asr";
  openModelSettings(defaultTab);
});

stepImport.addEventListener("click", () => setWorkflowView("import"));
stepExtract.addEventListener("click", () => setWorkflowView("extract"));
stepTranscribe.addEventListener("click", () => setWorkflowView("translate"));
stepExport.addEventListener("click", () => setWorkflowView("export"));

const resourceUpdate = document.querySelector("#resourceUpdate");
const resourceMessage = document.querySelector("#resourceMessage");
const unloadLocalModelButton = document.querySelector("#unloadLocalModelButton");
let resourceTimer;
let resourcePageOpen = false;
let resourcePending = false;
let resourceReload = false;
let resourceUnloading = false;
let resourceModelId = "";
let resourceTesting = 0;
let resourceVersion = 0;

function resourceSize(bytes) {
  return bytes >= 1024 ** 3 ? (bytes / 1024 ** 3).toFixed(1) + " GiB" : Math.round(bytes / 1024 ** 2) + " MiB";
}

function resourceDetails(model, translation, recent = false) {
  if (!model) return "<p>本次启动后暂无运行记录</p>";
  const speed = model.speed > 0 ? model.speed.toFixed(1) + (translation ? " token/s" : " 倍实时") : "未报告";
  const device = model.device || (recent || model.slots ? "未报告" : "等待引擎报告");
  const rows = [["推理设备", device + (model.cpuFallback ? "（GPU 不可用，已回退）" : "")]];
  if (!model.speaker) rows.push([translation ? "最近生成速度" : "识别速度", speed]);
  if (!recent) {
    if (model.rss) rows.push(["进程常驻内存", resourceSize(model.rss)]);
    else if (model.bufferBytes) rows.push(["引擎缓冲区合计", resourceSize(model.bufferBytes)]);
    else if (model.weights) rows.push(["模型文件大小", resourceSize(model.weights)]);
    else rows.push(["进程常驻内存", "暂不可用"]);
    if (model.limit) rows.push(["运行中 / 并发限制", model.activeRequests + " / " + model.limit + " 路（启动上限 " + model.slots + "）"]);
    if (model.layers?.total) rows.push(["GPU 加载层数", model.layers.gpu + " / " + model.layers.total]);
  }
  const previous = model.success === false ? "上次未完成" : "上次运行";
  const label = recent ? previous + " · " + new Date(model.finishedAt).toLocaleTimeString() + " · " : "";
  const hint = !recent && !model.rss && (model.weights || model.bufferBytes)
    ? "<p>暂时无法读取进程内存，以上大小仅供参考。</p>" : "";
  return "<strong>" + escapeHtml(label + model.name) + "</strong><dl>" + rows.map(([title, value]) =>
    "<div><dt>" + title + "</dt><dd>" + escapeHtml(value) + "</dd></div>").join("") + "</dl>" + hint;
}

function renderResourceStatus({ memory, translation, recognition }) {
  const active = recognition.active;
  const state = translation.state;
  const labels = { idle: "未加载", loading: "加载中", busy: "使用中", ready: "已加载 · 空闲" };
  const summary = [];
  for (const item of active) {
    const prefix = item.speaker ? "说话人分离" : "识别";
    const device = item.cpuFallback ? "CPU 回退" : item.device || "等待设备";
    summary.push(prefix + " · " + device);
  }
  if (state !== "idle") {
    const device = translation.cpuFallback ? "CPU 回退" : translation.device || (state === "loading" ? labels[state] : "设备未报告");
    summary.push([translation.name || "翻译", device, translation.limit && translation.limit + " 路"].filter(Boolean).join(" · "));
  }
  footerGpuSummary.textContent = summary.join("  /  ") || "模型资源 · 空闲";
  footerGpuSummary.title = footerGpuSummary.textContent + " · 点击查看模型资源";
  if (!resourcePageOpen) return;
  if (state !== "idle" && resourceMessage.dataset.unloaded === "true") resourceMessage.textContent = "";
  resourceUpdate.textContent = "自动更新 · " + new Date().toLocaleTimeString();
  document.querySelector("#resourceMemory").textContent = (memory.estimated ? "估计可用 " : "可用 ") +
    resourceSize(memory.available) + " / 共 " + resourceSize(memory.total);
  document.querySelector("#resourceMemoryBar").value = memory.total ? memory.available / memory.total * 100 : 0;
  const status = (selector, text, running) => {
    const tag = document.querySelector(selector);
    tag.textContent = text;
    tag.classList.toggle("running", running);
  };
  status("#translationState", labels[state], state !== "idle");
  status("#recognitionState", active.length ? "识别中" : recognition.recent ? "已释放" : "空闲", active.length > 0);
  document.querySelector("#translationResources").innerHTML = state === "idle"
    ? resourceDetails(translation.recent, true, true) : resourceDetails(translation, true);
  document.querySelector("#recognitionResources").innerHTML = active.length
    ? active.map(item => resourceDetails(item, false)).join("")
    : resourceDetails(recognition.recent, false, true);
  resourceModelId = state === "ready" ? translation.id : "";
  unloadLocalModelButton.disabled = !resourceModelId || resourceUnloading;
}

function scheduleResourceRefresh(delay = 0) {
  window.clearTimeout(resourceTimer);
  resourceTimer = window.setTimeout(refreshModelResources, delay);
}

async function refreshModelResources() {
  if (resourcePending || resourceUnloading) {
    resourceReload = true;
    return;
  }
  const version = resourceVersion;
  resourcePending = true;
  let next = 0;
  try {
    const response = await fetch("/api/model-resources", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (resourceUnloading || version !== resourceVersion) return;
    renderResourceStatus(data);
    if (data.recognition.active.length || ["busy", "loading"].includes(data.translation.state)) next = 1200;
    else if (data.translation.state === "ready") next = 12000;
  } catch {
    resourceUpdate.textContent = "暂时无法获取状态";
    footerGpuSummary.textContent = "模型资源 · 状态未知";
    footerGpuSummary.title = "点击查看模型资源";
    unloadLocalModelButton.disabled = true;
    resourceModelId = "";
  } finally {
    resourcePending = false;
    if (activeTaskController || batchActive || resourceTesting || resourcePageOpen) next = 1500;
    if (resourceReload || next) scheduleResourceRefresh(resourceReload ? 0 : next);
    resourceReload = false;
  }
}

footerGpuSummary.addEventListener("click", () => openModelSettings("resources"));
unloadLocalModelButton.addEventListener("click", async () => {
  if (resourceUnloading || !resourceModelId) return;
  resourceVersion++;
  resourceUnloading = true;
  unloadLocalModelButton.disabled = true;
  resourceMessage.dataset.unloaded = "false";
  resourceMessage.textContent = "正在卸载…";
  try {
    const response = await fetch("/api/local-llm/unload", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelId: resourceModelId }), signal: AbortSignal.timeout(10000)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "卸载失败");
    resourceMessage.dataset.unloaded = "true";
    resourceMessage.textContent = "已卸载，模型文件已保留。";
  } catch (error) {
    resourceMessage.textContent = formatFetchError(error);
  } finally {
    resourceModelId = "";
    resourceUnloading = false;
    refreshModelResources();
  }
});
scheduleResourceRefresh();

function openModelSettings(tab = "llm") {
  settingsDrawerOpen = true;
  mountSettingsBlocksInDrawer();
  setSettingsTab(tab);
  settingsPanel.classList.remove("hidden");
  settingsBackdrop.classList.remove("hidden");
  setActiveNav(tab === "style" ? navSubtitleStyle : modelSettingsButton);
}

function closeModelSettings() {
  resourcePageOpen = false;
  settingsDrawerOpen = false;
  settingsPanel.classList.add("hidden");
  settingsBackdrop.classList.add("hidden");
  restoreSettingsBlocksFromDrawer();
  updateWorkflowChrome();
  renderEnvironment();
  updateLiveSubtitlePreviews();
}

function setSettingsTab(tab) {
  resourcePageOpen = tab === "resources";
  if (resourcePageOpen) {
    settingsPanel.querySelector(".settings-body").scrollTop = 0;
    resourceMessage.textContent = "";
    resourceModelId = "";
    unloadLocalModelButton.disabled = true;
    refreshModelResources();
  }
  if (tab === "asr") refreshSpeakerModels();
  for (const button of settingsTabs) {
    button.classList.toggle("active", button.dataset.settingsTab === tab);
  }
  for (const page of settingsPages) {
    page.classList.toggle("hidden", page.dataset.settingsPage !== tab);
  }
  if (tab === "runtime") {
    settingsPanel.querySelector(".settings-body").scrollTop = 0;
    if (ffmpegState !== "installing") refreshFfmpegStatus();
    if (!checkingCuda && !installingCuda) refreshCudaStatus();
  }
}

// Use the existing authenticated, same-origin fetch wrapper. Notices are
// local plain text. Never interpret their Markdown or HTML as active markup.
for (const [id, file] of [
  ["projectLicense", "/LICENSE"],
  ["projectNotices", "/NOTICE.md"],
  ["featherLicense", "/licenses/Feather-MIT.txt"],
  ["pythonLicense", "/licenses/Python-runtime.txt"],
  ["videoCaptionerLicense", "/licenses/VideoCaptioner-GPL-3.0.txt"]
]) {
  const details = document.getElementById(id);
  let loaded = false;
  details?.addEventListener("toggle", async () => {
    if (!details.open || loaded) return;
    loaded = true;
    const panel = details.querySelector("pre");
    try {
      const response = await fetch(file);
      if (!response.ok) throw new Error("Notice unavailable");
      panel.textContent = await response.text();
    } catch {
      loaded = false;
      panel.textContent = "无法读取许可文件，请重新展开此项重试。";
    }
  });
}

for (const tabButton of settingsTabs) {
  tabButton.addEventListener("click", () => setSettingsTab(tabButton.dataset.settingsTab));
}

closeSettingsButton.addEventListener("click", closeModelSettings);
settingsBackdrop.addEventListener("click", closeModelSettings);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !settingsPanel.classList.contains("hidden")) {
    closeModelSettings();
  }
});

function openExportPanel() {
  showExportPanelIfNeeded();
  setWorkflowView("export");
}

function closeExportPanel() {
  exportPanel.classList.add("hidden");
  exportBackdrop.classList.add("hidden");
}

function setupStageWorkbench() {
  stageWorkbench = document.createElement("section");
  stageWorkbench.className = "stage-workbench";
  stageWorkbench.id = "stageWorkbench";
  mainGrid.insertBefore(stageWorkbench, dropZone);

  dropZone.classList.add("stage-view");
  dropZone.dataset.workflowStep = "import";
  stageWorkbench.append(dropZone);

  audioStage = document.createElement("section");
  audioStage.className = "stage-view stage-card hidden";
  audioStage.dataset.workflowStep = "extract";
  audioStage.innerHTML = `
    <div class="panel-header">
      <div>
        <p class="eyebrow">音频预处理</p>
        <h2>提取可识别音轨</h2>
      </div>
      <span class="pill subtle" id="audioStageState">等待视频</span>
    </div>
    <div class="flow-visual" aria-label="audio extraction flow">
      <div class="flow-node">
        <strong>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="2" y="4" width="20" height="16" rx="2"></rect>
            <polygon points="10 9 15 12 10 15 10 9"></polygon>
          </svg>
        </strong>
        <span>视频源</span>
      </div>
      <div class="flow-line"></div>
      <div class="flow-node">
        <strong>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
          </svg>
        </strong>
        <span>FFmpeg</span>
      </div>
      <div class="flow-line"></div>
      <div class="flow-node">
        <strong>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
            <line x1="12" y1="19" x2="12" y2="23"></line>
          </svg>
        </strong>
        <span>16kHz WAV</span>
      </div>
    </div>
    <div class="stage-summary-grid">
      <div><span>当前状态</span><strong id="audioStageStatus">请先导入视频</strong></div>
      <div><span>处理方式</span><strong id="audioStageMethod">FFmpeg WAV 16k + VAD</strong></div>
      <div><span>下一步</span><strong>语音识别</strong></div>
    </div>
  `;
  stageWorkbench.append(audioStage);
  sideSettingsPanel = document.createElement("div");
  sideSettingsPanel.className = "side-settings-panel hidden";
  sideSettingsScroll = document.createElement("div");
  sideSettingsScroll.className = "side-settings-scroll";
  sideSettingsPanel.append(sideSettingsScroll);
  inspectPanel.insertBefore(sideSettingsPanel, stepEnvironment);

  asrSettingsBlock = document.querySelector('[data-settings-page="asr"] .settings-block');
  if (asrSettingsBlock) {
    asrSettingsBlock.classList.add("embedded-settings", "side-settings-block");
  }

  subtitlePanel.classList.add("stage-view");
  subtitlePanel.dataset.workflowStep = "transcribe";
  stageWorkbench.append(subtitlePanel);
  llmSettingsBlock = document.querySelector('[data-settings-page="llm"] .settings-block');
  if (llmSettingsBlock) {
    llmSettingsBlock.classList.add("embedded-settings", "side-settings-block", "hidden");
    llmConfigAlert = document.createElement("div");
    llmConfigAlert.className = "config-alert hidden";
  }

  exportPanel.classList.add("stage-view");
  exportPanel.dataset.workflowStep = "export";
  exportPanel.classList.add("hidden");
  closeExportButton.classList.add("hidden");
  stageWorkbench.append(exportPanel);
  styleSettingsBlock = document.querySelector('[data-settings-page="style"] .settings-block');
  const exportControls = exportPanel.querySelector(".export-controls");
  if (styleSettingsBlock && exportControls) {
    styleSettingsBlock.classList.add("embedded-settings");
    exportPanel.insertBefore(styleSettingsBlock, exportControls.nextSibling);
  }

  exportBackdrop.classList.add("hidden");
}

function setWorkflowView(step, options = {}) {
  // In batch mode the recognize step shows the audio-extraction stage (the
  // VID→FF→WAV visual) until something is recognized, then the per-file
  // subtitle table — so the center is never blank.
  if (batchMode && (step === "extract" || step === "transcribe")) {
    step = batchItems.some((item) => itemRecognized(item)) ? "transcribe" : "extract";
  }
  if (!canOpenWorkflowStep(step)) {
    taskDetail.textContent = workflowBlockedMessage(step);
    return false;
  }

  activeWorkflowStep = step;
  if (step === "translate") {
    subtitlePanel.dataset.workflowStep = "translate";
    subtitleTitle.textContent = currentTranslatedFile ? "\u7ffb\u8bd1\u7ed3\u679c" : "\u667a\u80fd\u7ffb\u8bd1";
    llmSettingsBlock?.classList.remove("hidden");
  } else if (step === "transcribe") {
    subtitlePanel.dataset.workflowStep = "transcribe";
    if (!currentTranslatedFile) {
      subtitleTitle.textContent = "\u8bc6\u522b\u7ed3\u679c";
    }
    llmSettingsBlock?.classList.add("hidden");
  }

  for (const view of stageWorkbench.querySelectorAll(".stage-view")) {
    const viewStep = view.dataset.workflowStep;
    const shouldShow = viewStep === step || (view === subtitlePanel && step === "translate");
    view.classList.toggle("hidden", !shouldShow);
  }

  updateWorkflowChrome();
  updateSideSettingsPanel();
  updateSubtitleDownloadUI();
  if (step === "export") {
    showExportPanelIfNeeded();
  }
  // In batch mode, fill the center panel with the selected (or first) file's
  // subtitles for the 识别/翻译 steps so it is never blank.
  if (batchMode) {
    refreshBatchStageView();
  }
  if (!options.skipScroll) {
    mainGrid.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  return true;
}

function updateSideSettingsPanel() {
  if (!sideSettingsPanel || settingsDrawerOpen) {
    return;
  }

  const needsAsr = activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe";
  const needsLlm = activeWorkflowStep === "translate";

  sideSettingsPanel.classList.toggle("hidden", !needsAsr && !needsLlm);
  inspectPanel.classList.toggle("settings-mode", needsAsr || needsLlm);

  if (needsAsr && asrSettingsBlock) {
    if (sideSettingsScroll) {
      sideSettingsPanel.replaceChildren(sideSettingsScroll);
      sideSettingsScroll.replaceChildren(asrSettingsBlock);
    } else {
      sideSettingsPanel.replaceChildren(asrSettingsBlock);
    }
    asrSettingsBlock.classList.remove("hidden");
  } else if (needsLlm && llmSettingsBlock) {
    if (sideSettingsScroll) {
      if (llmConfigAlert) {
        sideSettingsPanel.replaceChildren(llmConfigAlert, sideSettingsScroll);
      } else {
        sideSettingsPanel.replaceChildren(sideSettingsScroll);
      }
      sideSettingsScroll.replaceChildren(llmSettingsBlock);
    } else {
      if (llmConfigAlert) {
        sideSettingsPanel.replaceChildren(llmConfigAlert, llmSettingsBlock);
      } else {
        sideSettingsPanel.replaceChildren(llmSettingsBlock);
      }
    }
    llmSettingsBlock.classList.remove("hidden");
    updateLlmConfigAlert();
  } else {
    if (sideSettingsScroll) {
      sideSettingsScroll.replaceChildren();
      sideSettingsPanel.replaceChildren(sideSettingsScroll);
    } else {
      sideSettingsPanel.replaceChildren();
    }
  }
}

function canOpenWorkflowStep(step) {
  const order = workflowStepIndex(step);
  const ceiling = batchMode ? batchMaxStep() : maxAvailableWorkflowStep();
  return order <= workflowStepIndex(ceiling);
}

function maxAvailableWorkflowStep() {
  if (currentStage === "exported") {
    return "export";
  }
  if (currentStage === "translated" || currentTranslatedFile || currentBilingualFile) {
    return "export";
  }
  if (currentStage === "transcribed" || currentTranscriptFile) {
    return "translate";
  }
  if (currentStage === "audio-extracted" || currentJobId) {
    return "transcribe";
  }
  if (selectedFile) {
    return "extract";
  }
  return "import";
}

function workflowStepIndex(step) {
  const order = {
    import: 0,
    extract: 1,
    transcribe: 1,
    translate: 2,
    export: 3
  };
  return order[step] ?? 0;
}

function workflowStepFromStage(stage) {
  const steps = {
    import: "import",
    "audio-extracted": "transcribe",
    transcribed: "translate",
    translated: "translate",
    exported: "export"
  };
  return steps[stage] || "import";
}

function workflowBlockedMessage(step) {
  const messages = {
    extract: "\u8bf7\u5148\u5bfc\u5165\u89c6\u9891",
    transcribe: "\u8bf7\u5148\u63d0\u53d6\u97f3\u9891",
    translate: "\u8bf7\u5148\u5b8c\u6210\u8bed\u97f3\u8bc6\u522b",
    export: "\u8bf7\u5148\u5b8c\u6210\u667a\u80fd\u7ffb\u8bd1"
  };
  return messages[step] || "";
}

function updateWorkflowChrome() {
  const meta = {
    import: { eyebrow: "\u7b2c\u4e00\u6b65", title: "\u5bfc\u5165\u89c6\u9891", nav: navImport, step: stepImport },
    extract: { eyebrow: "\u7b2c\u4e8c\u6b65", title: "\u8bc6\u522b\u5b57\u5e55", nav: navImport, step: stepExtract },
    transcribe: { eyebrow: "\u7b2c\u4e8c\u6b65", title: "\u8bc6\u522b\u5b57\u5e55", nav: navSubtitles, step: stepExtract },
    translate: { eyebrow: "\u7b2c\u4e09\u6b65", title: "\u7ffb\u8bd1\u4e0e\u6821\u5bf9", nav: navSubtitles, step: stepTranscribe },
    export: { eyebrow: "\u7b2c\u56db\u6b65", title: "\u538b\u5236\u5bfc\u51fa", nav: navExports, step: stepExport }
  };
  const current = meta[activeWorkflowStep] || meta.import;
  topbarStep.textContent = current.eyebrow;
  topbarTitle.textContent = current.title;
  setActiveNav(current.nav);
  inspectPanel.classList.toggle("export-mode", activeWorkflowStep === "export");

  const maxIndex = workflowStepIndex(batchMode ? batchMaxStep() : maxAvailableWorkflowStep());
  for (const [index, item] of workflowSteps.entries()) {
    item.classList.toggle("active", index <= maxIndex);
    item.classList.toggle("current", item === current.step);
    item.classList.toggle("locked", index > maxIndex);
    item.setAttribute?.("aria-disabled", index > maxIndex ? "true" : "false");
  }
  updateActionButtons();
  updateAudioStage();
}

function updateActionButtons() {
  renderEnvironment();
  if (batchMode) {
    updateBatchActionButtons();
    return;
  }
  const hasTask = Boolean(selectedFile || currentJobId);
  const hasTranscript = Boolean(currentTranscriptFile || ["transcribed", "translated", "exported"].includes(currentStage));
  const hasTranslation = Boolean(currentTranslatedFile || currentBilingualFile || ["translated", "exported"].includes(currentStage));

  nextButton.disabled = !hasTask || Boolean(activeTaskController);
  retranslateButton.classList.toggle("hidden", !(activeWorkflowStep === "translate" && hasTranslation));
  retranslateButton.disabled = Boolean(activeTaskController);
  openExportFolderButton.classList.toggle("hidden", activeWorkflowStep !== "export");
  openExportFolderButton.disabled = Boolean(activeTaskController);

  if (activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe") {
    nextButton.textContent = hasTranscript ? "\u91cd\u65b0\u8bc6\u522b" : currentJobId ? "\u5f00\u59cb\u8bc6\u522b\u5b57\u5e55" : "\u63d0\u53d6\u5e76\u8bc6\u522b";
    return;
  }

  if (activeWorkflowStep === "translate") {
    nextButton.textContent = hasTranslation ? "\u8fdb\u5165\u538b\u5236\u5bfc\u51fa" : "\u5f00\u59cb\u667a\u80fd\u7ffb\u8bd1";
    nextButton.disabled = !hasTranscript || Boolean(activeTaskController);
    return;
  }

  if (activeWorkflowStep === "export") {
    nextButton.textContent = currentStage === "exported" ? "\u91cd\u65b0\u538b\u5236\u5bfc\u51fa" : "\u5f00\u59cb\u538b\u5236\u5bfc\u51fa";
    nextButton.disabled = !hasTranslation || Boolean(activeTaskController);
    return;
  }

  nextButton.textContent = "\u8fdb\u5165\u97f3\u9891\u63d0\u53d6";
}

function updateBatchActionButtons() {
  const busy = Boolean(activeTaskController);
  const hasFiles = batchItems.length > 0;
  const anyRecognized = batchItems.some((item) => itemRecognized(item));
  const allRecognized = hasFiles && batchItems.every((item) => itemRecognized(item));
  const anyTranslated = batchItems.some((item) => itemTranslated(item));
  const allTranslated = hasFiles && batchItems.every((item) => itemTranslated(item));
  const allExported = hasFiles && batchItems.every((item) => itemExported(item));

  retranslateButton.classList.add("hidden");
  openExportFolderButton.classList.toggle("hidden", activeWorkflowStep !== "export");
  openExportFolderButton.disabled = busy;

  if (activeWorkflowStep === "import") {
    nextButton.textContent = "\u8fdb\u5165\u8bc6\u522b\u5b57\u5e55";
    nextButton.disabled = !hasFiles || busy;
    return;
  }
  if (activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe") {
    nextButton.textContent = allRecognized ? "\u91cd\u65b0\u6279\u91cf\u8bc6\u522b" : "\u5f00\u59cb\u6279\u91cf\u8bc6\u522b";
    nextButton.disabled = !hasFiles || busy;
    return;
  }
  if (activeWorkflowStep === "translate") {
    nextButton.textContent = ignoreTranslationMemory.checked ? "整批重新翻译" : anyTranslated ? (allTranslated ? "\u8fdb\u5165\u538b\u5236\u5bfc\u51fa" : "\u7ee7\u7eed\u6279\u91cf\u7ffb\u8bd1") : "\u5f00\u59cb\u6279\u91cf\u7ffb\u8bd1";
    nextButton.disabled = !anyRecognized || busy;
    return;
  }
  if (activeWorkflowStep === "export") {
    nextButton.textContent = allExported ? "\u91cd\u65b0\u6279\u91cf\u538b\u5236" : "\u5f00\u59cb\u6279\u91cf\u538b\u5236";
    nextButton.disabled = !anyTranslated || busy;
    return;
  }
  nextButton.textContent = "\u5f00\u59cb\u6279\u91cf\u8bc6\u522b";
  nextButton.disabled = !hasFiles || busy;
}

function updateAudioStage() {
  const state = document.querySelector("#audioStageState");
  const status = document.querySelector("#audioStageStatus");
  const method = document.querySelector("#audioStageMethod");
  if (!state || !status) {
    return;
  }
  if (method) {
    const settings = getAsrSettings();
    const parts = ["FFmpeg WAV 16k"];
    if (usesWhisper()) {
      if (settings.denoiseMode === "mdx-net") parts.push("MDX-Net");
      parts.push(settings.vadFilter === "on" ? `VAD ${settings.vadSilenceMs}ms / ${settings.vadThreshold}` : "VAD 关闭");
      parts.push(settings.wordTimestamps === "on" ? "单字时间戳" : "原始时间戳");
    } else {
      parts.push(isCohereAsrSelectedAndSupported() ? "Cohere Transcribe 2.0" : "FunASR Paraformer-zh");
    }
    method.textContent = parts.join(" + ");
  }
  if (ffmpegState !== "ready" && needsAudioExtraction()) {
    state.textContent = ffmpegState === "missing" ? "待安装" : ffmpegState === "error" ? "检测失败" : "准备中";
    status.textContent = runtimeStatus.textContent;
    return;
  }
  if (batchMode) {
    const recognized = batchItems.filter((item) => itemRecognized(item)).length;
    state.textContent = recognized ? "\u5df2\u5c31\u7eea" : "\u5f85\u8bc6\u522b";
    status.textContent = recognized
      ? `\u5df2\u8bc6\u522b ${recognized}/${batchItems.length} \u4e2a\u6587\u4ef6`
      : `\u5df2\u9009\u62e9 ${batchItems.length} \u4e2a\u6587\u4ef6\uff0c\u914d\u7f6e\u8bc6\u522b\u8bbe\u7f6e\u540e\u70b9\u201c\u5f00\u59cb\u6279\u91cf\u8bc6\u522b\u201d`;
    return;
  }
  if (!selectedFile && !currentJobId) {
    state.textContent = "\u7b49\u5f85\u89c6\u9891";
    status.textContent = "\u8bf7\u5148\u5bfc\u5165\u89c6\u9891";
    return;
  }
  if (["audio-extracted", "transcribed", "translated", "exported"].includes(currentStage)) {
    state.textContent = "\u5df2\u5b8c\u6210";
    status.textContent = taskDetail.textContent || "\u97f3\u9891\u5df2\u63d0\u53d6";
    return;
  }
  if (taskStatus.textContent === text.extracting) {
    state.textContent = "\u5904\u7406\u4e2d";
    status.textContent = taskDetail.textContent;
    return;
  }
  state.textContent = "\u5df2\u5c31\u7eea";
  status.textContent = "\u89c6\u9891\u5df2\u5bfc\u5165\uff0c\u53ef\u4ee5\u63d0\u53d6\u97f3\u9891";
}

function beginTask(jobId = currentJobId, { continueLog = false, onProgress } = {}) {
  taskDetail.title = "";
  activeTaskController = new AbortController();
  scheduleResourceRefresh();
  activeTaskId = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  activeTaskJobId = jobId || "";
  // Default: this task is not resumable. Resumable steps (recognize/translate)
  // set resumeAction right after calling beginTask.
  resumeAction = null;
  setTaskControl("stop");
  retranslateButton.disabled = true;
  const displayName = getActiveTaskDisplayName();
  if (displayName && (jobId || currentJobId || selectedFile)) {
    taskName.textContent = displayName;
  }
  if (!continueLog) {
    resetTaskLog();
  }
  taskLogEntries.push({ taskId: activeTaskId, logs: [], notes: [] });
  showTaskWarning("");
  if (typeof ensureStudioDockOpen === "function") {
    ensureStudioDockOpen();
  }
  if (typeof setStudioDockTab === "function") {
    setStudioDockTab(typeof batchMode !== "undefined" && batchMode ? "batch" : "log");
  }
  startTaskLogPolling(onProgress);
  return activeTaskController;
}

function getActiveTaskDisplayName() {
  const candidate = selectedFile?.name || fileTitle.textContent || taskName.textContent || "";
  const displayName = cleanJobDisplayName(candidate);
  return isPlaceholderValue(displayName) ? "" : displayName;
}

function beginUtilityProgress(title, detail, startPercent = 12, maxPercent = 88, onProgress) {
  clearUtilityProgress();
  const controller = beginTask("", { onProgress });
  updateActionButtons();
  queueEmpty.classList.add("hidden");
  taskRow.classList.remove("hidden");
  taskName.textContent = title;
  taskDetail.textContent = detail;
  taskStatus.textContent = "\u5904\u7406\u4e2d";
  let percent = startPercent;
  progressBar.style.width = `${percent}%`;
  if (maxPercent > startPercent) {
    utilityProgressTimer = window.setInterval(() => {
      percent = Math.min(maxPercent, percent + Math.max(1, Math.round((maxPercent - percent) * 0.12)));
      progressBar.style.width = `${percent}%`;
    }, 900);
  }
  return controller;
}

function updateUtilityProgress(detail, percent) {
  taskDetail.textContent = detail;
  if (typeof percent === "number") {
    progressBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
  }
}

function resetTaskLog() {
  taskLogEntries = [];
  taskLog.textContent = "";
  taskLog.classList.add("hidden");
}

function isTaskLogPinnedToBottom() {
  return taskLog.scrollHeight - taskLog.scrollTop - taskLog.clientHeight <= 4;
}

function appendTaskLogLine(line) {
  if (!taskLogEntries.length) {
    taskLogEntries.push({ taskId: "", logs: [], notes: [] });
  }
  const entry = taskLogEntries.at(-1);
  // Kept after the server lines showing now, so later polls neither wipe it
  // nor push it below newer lines.
  entry.notes.push({ at: entry.logs.length, line });
  renderTaskLogs();
}

function renderTaskLogs() {
  const lines = taskLogEntries.flatMap((entry) => {
    const entryLines = [...entry.logs];
    // Latest note first, so the earlier notes' positions stay valid.
    for (let index = entry.notes.length - 1; index >= 0; index -= 1) {
      const note = entry.notes[index];
      entryLines.splice(Math.min(note.at, entryLines.length), 0, note.line);
    }
    return entryLines;
  });
  if (!lines.length) {
    return;
  }
  const stickToBottom = isTaskLogPinnedToBottom();
  taskLog.classList.remove("hidden");
  taskLog.textContent = lines.join("\n");
  if (stickToBottom) {
    taskLog.scrollTop = taskLog.scrollHeight;
  }
}

// A task's last lines can land after its final poll (a 1 s audio extraction
// never sees one): fetch them once when it ends. An entry dropped by a fresh
// task in the meantime stays dropped.
async function flushTaskLog(taskId) {
  const entry = taskLogEntries.find((item) => item.taskId === taskId);
  if (!entry) {
    return;
  }
  try {
    const response = await fetch(`/api/tasks/status?taskId=${encodeURIComponent(taskId)}`, {
      signal: AbortSignal.timeout(TASK_STATUS_POLL_TIMEOUT_MS)
    });
    const result = await response.json();
    if (response.ok && Array.isArray(result.logs) && taskLogEntries.includes(entry)) {
      entry.logs = result.logs;
      renderTaskLogs();
    }
  } catch {
    // The polled lines stay.
  }
}

function startTaskLogPolling(onProgress) {
  stopTaskLogPolling();
  taskLogPollTimer = window.setInterval(async () => {
    // Read the task id live each tick: in batch mode every file is its own
    // sub-task, so the log/status must follow the currently-running one rather
    // than a stale id captured when the step began.
    const taskId = activeTaskId;
    if (!taskId || taskLogPollInFlight) {
      return;
    }
    taskLogPollInFlight = true;
    const pollController = new AbortController();
    const pollTimeout = window.setTimeout(() => pollController.abort(), TASK_STATUS_POLL_TIMEOUT_MS);
    try {
      const response = await fetch(`/api/tasks/status?taskId=${encodeURIComponent(taskId)}`, {
        signal: pollController.signal
      });
      const result = await response.json();
      if (taskId !== activeTaskId || !response.ok) {
        return;
      }
      taskLogPollFailures = 0;
      if (taskLogServerUnreachable) {
        taskLogServerUnreachable = false;
        taskDetail.textContent = "";
      }
      if (Array.isArray(result.logs) && result.logs.length) {
        let entry = taskLogEntries.find((item) => item.taskId === taskId);
        if (!entry) {
          // Batch mode switches activeTaskId per file without beginTask:
          // each file's log replaces the previous one.
          entry = { taskId, logs: [], notes: [] };
          taskLogEntries = [entry];
        }
        entry.logs = result.logs;
        renderTaskLogs();
      }
      if (result.progress) onProgress?.(result.progress);
      // Transfers own the dock until the original POST settles.
      if (installingCuda || currentDownload) return;
      // In batch mode the status/detail/progress are driven by the batch loop
      // (setStep). Let the poll only refresh the rolling log box here.
      if (batchMode) {
        return;
      }
      if (result.progress?.detail) {
        taskDetail.textContent = result.progress.detail;
        const detailText = String(result.progress.detail || "");
        if (/^Translation:/i.test(detailText)) {
          taskStatus.textContent = text.translating;
        } else if (/^AI correction:/i.test(detailText)) {
          taskStatus.textContent = "正在 AI 校正";
        } else if (/^ASR:/i.test(detailText)) {
          taskStatus.textContent = text.transcribing;
        } else if (/在线视频下载|在线视频处理/.test(detailText)) {
          taskStatus.textContent = "在线视频";
        }
      }
      if (typeof result.progress?.percent === "number" && result.progress.percent > 0) {
        clearUtilityProgress();
        const currentPercent = Number.parseFloat(progressBar.style.width) || 0;
        const nextPercent = Math.max(2, Math.min(100, result.progress.percent));
        progressBar.style.width = `${Math.max(currentPercent, nextPercent)}%`;
      }
      if (result.progress?.terminal === "failed") {
        finishUtilityProgress(result.progress.status || "\u4efb\u52a1\u5931\u8d25", result.progress.detail || "\u4efb\u52a1\u5931\u8d25", false);
      }
    } catch {
      // Keep UI responsive on transient failures, but surface a persistent
      // local-service outage after several consecutive failed polls.
      if (taskId !== activeTaskId) return;
      taskLogPollFailures += 1;
      if (taskLogPollFailures >= 5 && !taskLogServerUnreachable) {
        taskLogServerUnreachable = true;
        onProgress?.({ detail: "本地服务未响应，正在重试连接…" });
        taskDetail.textContent = "\u672c\u5730\u670d\u52a1\u672a\u54cd\u5e94\uff0c\u4efb\u52a1\u72b6\u6001\u672a\u77e5\uff1b\u82e5\u6301\u7eed\u65e0\u54cd\u5e94\uff0c\u8bf7\u91cd\u542f\u5e94\u7528";
      }
    } finally {
      window.clearTimeout(pollTimeout);
      taskLogPollInFlight = false;
    }
  }, 1200);
}

function stopTaskLogPolling() {
  if (taskLogPollTimer) {
    window.clearInterval(taskLogPollTimer);
    taskLogPollTimer = null;
  }
  taskLogPollFailures = 0;
  taskLogServerUnreachable = false;
}

function finishUtilityProgress(status, detail, ok = true) {
  clearUtilityProgress();
  stopTaskLogPolling();
  taskStatus.textContent = status;
  taskDetail.textContent = detail;
  progressBar.style.width = ok ? "100%" : "35%";
  endTask();
}

function clearUtilityProgress() {
  if (utilityProgressTimer) {
    window.clearInterval(utilityProgressTimer);
    utilityProgressTimer = null;
  }
}

function endTask(controller = activeTaskController, { stopped = false } = {}) {
  if (controller && controller !== activeTaskController) {
    return;
  }
  const endedTaskId = activeTaskId;
  activeTaskController = null;
  scheduleResourceRefresh();
  activeTaskId = "";
  activeTaskJobId = "";
  // After an explicit stop of a resumable step, offer 继续 / 重新开始 in the
  // pinned toolbar. Otherwise (success/failure/non-resumable) clear controls.
  if ((stopped || stoppingTask) && resumeAction) {
    setTaskControl("resume");
  } else {
    resumeAction = null;
    setTaskControl("idle");
  }
  stoppingTask = false;
  stopTaskLogPolling();
  if (endedTaskId) {
    flushTaskLog(endedTaskId);
  }
  updateActionButtons();
}

function getTaskHeaders(extra = {}) {
  return activeTaskId ? { ...extra, "X-Task-Id": activeTaskId } : extra;
}

function isAbortError(error) {
  return error?.name === "AbortError" || /aborted|abort/i.test(String(error?.message || ""));
}

async function stopCurrentTask() {
  if (currentDownload) return interruptDownload("stop");
  if (installingCuda) return interruptCuda("stop");
  if (batchActive) {
    return stopBatch();
  }
  if (!activeTaskController) {
    return;
  }

  stoppingTask = true;
  taskStopButton.disabled = true;
  taskStatus.textContent = text.cancelled;
  taskDetail.textContent = "\u6b63\u5728\u901a\u77e5\u540e\u53f0\u505c\u6b62\u4efb\u52a1";
  const taskId = activeTaskId;
  const jobId = activeTaskJobId || currentJobId;
  activeTaskController.abort();

  try {
    await fetch("/api/tasks/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ taskId, jobId })
    });
  } catch {
    // The local request was already aborted; the UI still leaves the task stopped.
  } finally {
    nextButton.disabled = false;
    progressBar.style.width = "0%";
    if (resumeAction) {
      taskStatus.textContent = "\u5df2\u505c\u6b62";
      taskDetail.textContent = "\u5df2\u505c\u6b62\u3002\u70b9\u201c\u7ee7\u7eed\u201d\u4ece\u65ad\u70b9\u7eed\u8dd1\uff08\u4fdd\u7559\u5df2\u5b8c\u6210\u90e8\u5206\uff09\uff0c\u6216\u70b9\u201c\u91cd\u65b0\u5f00\u59cb\u201d\u4ece\u5934\u5904\u7406\u3002";
      appendTaskLogLine("\u4efb\u52a1\u5df2\u505c\u6b62\u3002\u53ef\u70b9\u201c\u7ee7\u7eed\u201d\u7eed\u8dd1\uff08\u590d\u7528\u5df2\u5b8c\u6210\u90e8\u5206\uff09\uff0c\u6216\u201c\u91cd\u65b0\u5f00\u59cb\u201d\u4ece\u5934\u5f00\u59cb\u3002");
    } else {
      taskDetail.textContent = "\u5df2\u53d1\u9001\u505c\u6b62\u8bf7\u6c42";
      appendTaskLogLine("\u4efb\u52a1\u5df2\u505c\u6b62\u3002\u5df2\u4e0b\u8f7d\u7684\u7f13\u5b58\u6216\u4e34\u65f6\u6587\u4ef6\u4f1a\u4fdd\u7559\u3002");
    }
    endTask(undefined, { stopped: true });
  }
}

// Guard for entries that switch the current file/job while a task may be
// running: offer to stop the running task first; cancelling leaves
// everything as-is. stopCurrentTask() dispatches to stopBatch() in batch mode.
async function confirmStopActiveTask() {
  if (!activeTaskController && !batchActive) {
    return true;
  }
  const confirmed = await showAppConfirm({
    title: "\u5f53\u524d\u6709\u4efb\u52a1\u8fdb\u884c\u4e2d",
    message: "\u5207\u6362\u5c06\u505c\u6b62\u5f53\u524d\u6b63\u5728\u8fdb\u884c\u7684\u4efb\u52a1\uff0c\u5df2\u5b8c\u6210\u7684\u8fdb\u5ea6\u4f1a\u4fdd\u7559\u3002",
    primaryText: "\u505c\u6b62\u5e76\u5207\u6362",
    secondaryText: "\u53d6\u6d88",
    tone: "warning"
  });
  if (!confirmed) {
    return false;
  }
  await stopCurrentTask();
  return !installingCuda && !currentDownload;
}

// ---------------------------------------------------------------------------
// Multi-file batch (additive — single-file flow above is untouched).
// Step-major: the user walks the SAME 4-step workflow (导入 → 识别 → 翻译 →
// 压制) and configures each step's settings (engine/model, LLM, export) in the
// existing side panels BEFORE clicking the step button — which then runs that
// step for ALL selected files via the existing server endpoints. Stop pauses
// the current step; 继续 resumes its unfinished files; 重新开始 redoes the
// whole step. State lives per item; step gating mirrors the single-file flow.
// ---------------------------------------------------------------------------
function batchStateLabel(item) {
  const doneLabel = item.pendingTranslationRows?.length ? "原文已改，待翻译" : item.exportFile ? "已导出" : "已完成";
  const map = {
    pending: "等待中",
    running: item.stepLabel ? `处理中 · ${item.stepLabel}` : "处理中",
    done: doneLabel,
    error: `失败：${item.error || "未知错误"}`,
    stopped: "已停止"
  };
  return map[item.status] || "";
}

// Mirror getSelectedSubtitleFile() but per batch item (no per-file globals).
function batchSelectedSubtitle(item) {
  if (subtitleMode && subtitleMode.value === "translated") {
    return item.translatedAssFile || item.translatedFile || item.bilingualFile || "";
  }
  return (
    item.bilingualAssFile ||
    item.bilingualFile ||
    item.translatedAssFile ||
    item.translatedFile ||
    ""
  );
}

function renderBatchList() {
  if (dockBatchBadge) {
    dockBatchBadge.textContent = String(batchItems.length);
    dockBatchBadge.classList.toggle("hidden", batchItems.length === 0);
  }
  if (!batchItems.length) {
    batchList.classList.add("hidden");
    batchList.innerHTML = "";
    return;
  }
  batchList.classList.remove("hidden");
  batchList.innerHTML = "";
  batchItems.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = `batch-item is-${item.status}`;
    if (index === batchSelectedIndex) {
      row.classList.add("is-selected");
    }
    const name = document.createElement("span");
    name.className = "batch-name";
    name.textContent = `${index + 1}. ${item.name}`;
    const state = document.createElement("span");
    state.className = "batch-state";
    state.textContent = batchStateLabel(item);
    row.append(name, state);
    // Clicking a recognized file shows it in the center panel for review/edit
    // (stays in batch mode). Files with nothing yet are not clickable.
    if (itemRecognized(item)) {
      row.addEventListener("click", () => showBatchItem(index));
    } else {
      row.style.cursor = "default";
    }
    batchList.appendChild(row);
  });
}

async function pickBatchFiles() {
  if (window.subtitleBridge?.chooseVideos) {
    const infos = await window.subtitleBridge.chooseVideos();
    return (infos || [])
      .filter((info) => info && info.path)
      .map((info) => ({ name: info.name, path: info.path, size: info.size || 0 }));
  }
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "video/*,.wmv";
    input.multiple = true;
    input.addEventListener("change", async () => {
      const files = Array.from(input.files || []);
      const items = [];
      for (const file of files) {
        const filePath = await getLocalFilePath(file);
        items.push({ name: file.name, path: filePath, size: file.size || 0, file: filePath ? null : file });
      }
      resolve(items);
    });
    input.click();
  });
}

async function batchFetch(url, body) {
  batchCurrentTaskId = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  activeTaskId = batchCurrentTaskId;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Task-Id": batchCurrentTaskId },
    signal: batchController.signal,
    body: JSON.stringify(body)
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(result.error || "请求失败");
  }
  return result;
}

async function startBatchFromButton() {
  if (batchActive) {
    return;
  }
  if (activeTaskController) {
    taskDetail.textContent = "当前有任务正在进行，请先停止或等待完成。";
    return;
  }
  if (!(await ensureSubtitleEditsSaved())) {
    return;
  }
  const items = await pickBatchFiles();
  if (!items.length) {
    return;
  }
  const usable = items.filter((item) => item.path);
  if (usable.length < items.length) {
    await showAppConfirm({
      title: "部分文件无法批量",
      message: "网页方式选择的视频拿不到本地路径，已跳过。请用本批量按钮（原生选择器）选择本地文件。",
      primaryText: "知道了",
      secondaryText: null,
      tone: "warning"
    });
  }
  if (!usable.length) {
    return;
  }
  batchItems = usable.map((item) => ({
    name: item.name,
    path: item.path,
    size: item.size || 0,
    jobId: null,
    transcriptFile: null,
    translatedFile: null,
    bilingualFile: "",
    translatedAssFile: "",
    bilingualAssFile: "",
    translatedVttFile: "",
    bilingualVttFile: "",
    corrected: false,
    exported: false,
    exportFile: "",
    segments: [],
    warning: "",
    status: "pending",
    stepLabel: "",
    error: ""
  }));
  enterBatchMode();
}

// Switch the whole UI into batch mode and land on the 识别字幕 step so the
// user configures the ASR engine/model before running recognition on all files.
function enterBatchMode() {
  batchMode = true;
  currentAudioFile = null;
  stopStudioPreviewAudio();
  batchSelectedIndex = -1;
  selectedFile = null;
  currentJobId = null;
  currentStage = "import";
  currentTranscriptFile = null;
  currentTranslatedFile = null;
  currentBilingualFile = null;
  currentTranslatedAssFile = null;
  currentBilingualAssFile = null;
  currentTranslatedVttFile = null;
  currentBilingualVttFile = null;
  currentStyledSubtitleFile = null;
  currentExportFile = null;
  clearSubtitleTable();
  resumeAction = null;
  stoppingTask = false;
  showTaskWarning("");
  resetTaskLog();
  subtitleRows.innerHTML = "";
  subtitlePanel.classList.add("hidden");
  queueEmpty.classList.add("hidden");
  taskRow.classList.remove("hidden");
  taskName.textContent = "批量处理";
  taskStatus.textContent = "待识别";
  taskDetail.textContent = `已选择 ${batchItems.length} 个文件。请在右侧选择识别引擎/模型，然后点“开始批量识别”。`;
  progressBar.style.width = "0%";
  setTaskControl("idle");
  renderBatchList();
  setWorkflowView("transcribe", { skipScroll: true });
  updateWorkflowChrome();
}

function itemRecognized(item) {
  return Boolean(item && item.transcriptFile);
}

function itemTranslated(item) {
  return Boolean(item && (item.translatedFile || item.bilingualFile));
}

function itemExported(item) {
  return Boolean(item && item.exportFile);
}

// Load one batch file's subtitles into the center panel for review/edit and
// point the single-file "current*" state at it (so saving edits works), while
// staying in batch mode. Highlights the row in the list.
async function showBatchItem(index) {
  if (index < 0 || index >= batchItems.length) {
    return;
  }
  const item = batchItems[index];
  const request = ++subtitleLoadSequence;
  // Saved into the item being left (current* still point at it).
  if (!(await ensureSubtitleEditsSaved())) {
    renderBatchList();
    return;
  }
  if (request !== subtitleLoadSequence || !batchMode || batchItems[index] !== item) {
    return;
  }
  // Switching items invalidates a manually picked download format (it matched
  // the previous item's files); re-clicking the same row keeps the choice.
  if (batchSelectedIndex !== index) {
    subtitleDownloadUserPicked = false;
  }
  batchSelectedIndex = index;
  if (!item.jobId || !item.transcriptFile) {
    // Nothing recognized to show yet — just highlight the row.
    renderBatchList();
    return;
  }
  // Never leave the previous file's rows editable under the new job.
  // Export has no table, but uses the selected cue in the live preview.
  if (activeWorkflowStep !== "export" || currentJobId !== item.jobId) {
    clearSubtitleTable();
  }
  currentJobId = item.jobId;
  currentAudioFile = item.audioFile || null;
  stopStudioPreviewAudio();
  currentTranscriptFile = item.transcriptFile;
  currentTranslatedFile = item.translatedFile || null;
  currentBilingualFile = item.bilingualFile || null;
  currentTranslatedAssFile = item.translatedAssFile || null;
  currentBilingualAssFile = item.bilingualAssFile || null;
  currentTranslatedVttFile = item.translatedVttFile || null;
  currentBilingualVttFile = item.bilingualVttFile || null;
  currentExportFile = item.exportFile || null;
  currentStyledSubtitleFile = getSelectedSubtitleFile();
  if (activeWorkflowStep === "export") {
    if (!currentSubtitleSegments.length && item.segments?.length) {
      renderSubtitles(item.segments, item.segments.length);
    }
    showBatchItemMedia(item);
  }
  renderBatchList();
  renderResultFiles();
  // Export uses the cached translation above and never needs a transcript fetch.
  if (activeWorkflowStep !== "transcribe" && activeWorkflowStep !== "translate") {
    return;
  }
  const onTranslate = activeWorkflowStep === "translate";
  try {
    // Translations live in separate files (not the transcript sidecar), so on
    // the 翻译 step render the stored translate-response segments (source +
    // translation, editable). Otherwise show the recognized source text.
    if (onTranslate && Array.isArray(item.segments) && item.segments.length) {
      renderSubtitles(item.segments, item.segments.length);
      subtitleTitle.textContent = "翻译结果";
    } else {
      if (!(await loadSubtitles(item.transcriptFile, item.pendingTranslationRows))) {
        return;
      }
      subtitleTitle.textContent = onTranslate ? "智能翻译" : "识别结果";
    }
  } catch (error) {
    taskDetail.textContent = formatFetchError(error);
  }
}

// Populate the right-side media info (preview + size/duration/resolution/type)
// for the selected batch file — used mainly on the 压制导出 step.
function showBatchItemMedia(item) {
  fileTitle.textContent = item.name;
  fetchMediaInfo({ jobId: item.jobId || "", filePath: item.path || "", size: item.size || 0, name: item.name });
}

// Refresh the center panel for the current step: show the selected file (or the
// first recognized one) on the 识别/翻译 steps; nothing to show elsewhere.
function refreshBatchStageView() {
  if (!batchMode) {
    return;
  }
  if (activeWorkflowStep === "transcribe" || activeWorkflowStep === "translate") {
    let idx = batchSelectedIndex;
    if (idx < 0 || !itemRecognized(batchItems[idx])) {
      idx = batchItems.findIndex((item) => itemRecognized(item));
    }
    if (idx >= 0) {
      showBatchItem(idx);
    } else {
      subtitlePanel.classList.add("hidden");
      subtitleRows.innerHTML = "";
    }
  } else if (activeWorkflowStep === "export") {
    // Bind a translated file so the result-files panel / preflight have context.
    let idx = batchSelectedIndex;
    if (idx < 0 || !itemTranslated(batchItems[idx])) {
      idx = batchItems.findIndex((item) => itemTranslated(item));
    }
    if (idx >= 0) {
      showBatchItem(idx);
    }
  }
}

// Leave batch mode (called when the user imports/opens a single file). Clears
// the batch list so the queue shows only the single-file task.
function exitBatchMode() {
  if (!batchMode) {
    return;
  }
  ++subtitleLoadSequence;
  batchMode = false;
  batchActive = false;
  batchItems = [];
  batchSelectedIndex = -1;
  renderBatchList();
}

// Highest step the batch has unlocked, mirroring maxAvailableWorkflowStep().
function batchMaxStep() {
  if (batchItems.some((item) => itemExported(item))) {
    return "export";
  }
  if (batchItems.some((item) => itemTranslated(item))) {
    return "export";
  }
  if (batchItems.some((item) => itemRecognized(item))) {
    return "translate";
  }
  if (batchItems.length) {
    return "transcribe";
  }
  return "import";
}

function batchNextStepHint(stepName) {
  if (stepName === "识别") {
    return "已进入“翻译校对”，配置大模型后点“开始批量翻译”。";
  }
  if (stepName === "翻译") {
    return "可点上方“压制导出”，配置参数后批量压制。";
  }
  if (stepName === "压制") {
    return "全部完成，点击列表中的文件可单独查看。";
  }
  return "";
}

// Shared per-step batch runner: loops every file through `processItem` using
// the current UI settings, isolates per-file errors, and wires stop/继续/重新.
async function runBatchLoop({ stepName, isItemDone, processItem, restart = false }) {
  if (!batchItems.length || batchActive) {
    return;
  }
  batchActive = true;
  batchStopRequested = false;
  batchController = new AbortController();
  activeTaskController = batchController;
  scheduleResourceRefresh();
  activeTaskId = "";
  showTaskWarning("");
  resetTaskLog();
  queueEmpty.classList.add("hidden");
  taskRow.classList.remove("hidden");
  taskName.textContent = `批量${stepName}`;
  setTaskControl("stop");
  updateActionButtons(); // disable the step button while running (Bug 4)
  startTaskLogPolling();

  for (const item of batchItems) {
    item.status = !restart && isItemDone(item) ? "done" : "pending";
    item.stepLabel = "";
    if (item.status === "pending") {
      item.error = "";
    }
  }
  renderBatchList();

  try {
    for (let index = 0; index < batchItems.length; index += 1) {
      if (batchStopRequested) {
        break;
      }
      const item = batchItems[index];
      if (!restart && isItemDone(item)) {
        continue;
      }
      item.status = "running";
      item.error = "";
      const setStep = (label) => {
        item.stepLabel = label;
        taskStatus.textContent = `批量${stepName}中`;
        taskDetail.textContent = `（${index + 1}/${batchItems.length}）${item.name}${label ? ` · ${label}` : ""}`;
        progressBar.style.width = `${Math.round((index / batchItems.length) * 100)}%`;
        renderBatchList();
      };
      try {
        await processItem(item, { index, restart, setStep });
        item.status = "done";
        item.stepLabel = "";
        renderBatchList();
        loadRecentJobs();
        // Live preview: surface the first finished file in the center panel so
        // it fills in during the run rather than only at the end.
        if (batchSelectedIndex < 0) {
          showBatchItem(index);
        }
      } catch (error) {
        if (isAbortError(error) || batchStopRequested) {
          item.status = "stopped";
          renderBatchList();
          break;
        }
        item.status = "error";
        item.error = formatFetchError(error);
        renderBatchList();
        // One file failing shouldn't abort the whole step — move on.
      }
    }
  } finally {
    batchActive = false;
    activeTaskController = null;
    scheduleResourceRefresh();
    activeTaskId = "";
    stopTaskLogPolling();
    stoppingTask = false;
    const done = batchItems.filter((item) => isItemDone(item)).length;
    progressBar.style.width = `${batchItems.length ? Math.round((done / batchItems.length) * 100) : 100}%`;
    const failed = batchItems.filter((item) => item.status === "error").length;
    const leftover = batchItems.some((item) => ["pending", "stopped", "error"].includes(item.status));
    if (batchStopRequested && leftover) {
      taskStatus.textContent = "已停止";
      taskDetail.textContent = `批量${stepName}已停止（完成 ${done}/${batchItems.length}）。点“继续”处理剩余文件，或“重新开始”本步重做。`;
      setTaskControl("resume");
    } else {
      taskStatus.textContent = `批量${stepName}完成`;
      taskDetail.textContent = `完成 ${done}/${batchItems.length}${failed ? `，失败 ${failed}（点失败项可重试/查看）` : ""}。${batchNextStepHint(stepName)}`;
      if (!leftover) {
        resumeAction = null;
      }
      setTaskControl(leftover ? "resume" : "idle");
    }
    renderBatchList();
    // Recognition finishing auto-advances to 翻译校对 (which has a review step,
    // so we stay there afterwards); translate/export stay put for review.
    if (!batchStopRequested && stepName === "识别" && batchItems.some((item) => item.transcriptFile)) {
      setWorkflowView("translate", { skipScroll: true });
    } else {
      updateWorkflowChrome();
      refreshBatchStageView();
    }
  }
}

// Step 2 — recognition (extract audio + transcribe) for every file.
async function runBatchRecognize({ restart = false } = {}) {
  if (batchActive) {
    return;
  }
  if (batchNeedsExtraction(restart) && needsFfmpegSetup()) return;
  // Same pre-flight as the single-file recognize button, run once up front so a
  // missing model / bad CUDA fails fast with guidance instead of erroring on
  // every file (e.g. "Whisper model tiny is not downloaded yet").
  // FunASR only handles Chinese: with an explicit non-zh language the server
  // routes to Whisper anyway, so the Whisper model/CUDA gates must still run.
  const usingFunAsr = activeAsrEngine() === "funasr";
  const usingCohere = isCohereAsrSelectedAndSupported();
  if (!usingFunAsr && !usingCohere && !whisperModelReady()) {
    setWorkflowView("transcribe", { skipScroll: true });
    taskStatus.textContent = "无法批量识别";
    taskDetail.textContent = whisperModelProblem();
    asrModel.focus();
    return;
  }
  if (!usingFunAsr && !usingCohere && !(await validateCudaSelection())) {
    taskStatus.textContent = "无法批量识别";
    taskDetail.textContent = "已选择 NVIDIA CUDA，但当前环境不可用。请切换到 CPU，或安装 CUDA 后再试。";
    return;
  }
  if (usingCohere) {
    const cohereStatus = await refreshCohereAsrStatus();
    const selectedCohere = getCohereAsrModelInfo();
    if (cohereStatus?.runtime?.supported === false) {
      taskStatus.textContent = "无法批量识别";
      taskDetail.textContent = "当前平台暂不支持 Cohere Transcribe 2 引擎，请切换到 Whisper。";
      return;
    }
    if (!cohereStatus?.runtime?.installed || !selectedCohere?.downloaded) {
      const downloaded = await ensureCohereAsrForTranscribe({
        modelId: selectedCohere?.id || getSelectedCohereAsrModelId(),
        missingRuntime: !cohereStatus?.runtime?.installed,
        missingModel: !selectedCohere?.downloaded
      });
      if (!downloaded) {
        if (dockDownload) return;
        taskStatus.textContent = "无法批量识别";
        taskDetail.textContent = "Cohere 识别需要先下载引擎和语音模型，已取消。";
        return;
      }
    }
  }
  const gpuProblem = usingCohere && cohereGpuProblem();
  if (gpuProblem) {
    taskStatus.textContent = "无法批量识别";
    taskDetail.textContent = gpuProblem;
    return;
  }
  // Whisper 引擎强绑定 XXL：批量前一次性引导下载，避免每个文件都 409。
  if (!usingFunAsr && !usingCohere) {
    const xxlStatus = await refreshXxlEngineStatus();
    if (xxlEngineNeedsDownload(xxlStatus)) {
      const downloaded = await ensureXxlEngineForTranscribe();
      if (!downloaded) {
        if (dockDownload) return;
        taskStatus.textContent = "无法批量识别";
        taskDetail.textContent = "Whisper 识别需要 XXL 引擎，已取消。";
        return;
      }
    }
  }
  if (!usingFunAsr && !usingCohere && !(await validateDenoiseSelection())) {
    taskStatus.textContent = "无法批量识别";
    return;
  }
  resumeAction = (again) => runBatchRecognize({ restart: Boolean(again) });
  const asrConfig = recognitionSettings();
  return runBatchLoop({
    stepName: "识别",
    restart,
    isItemDone: (item) => itemRecognized(item),
    processItem: async (item, { restart, setStep }) => {
      if (restart) {
        delete item.pendingTranslationRows;
        item.transcriptFile = null;
        item.translatedFile = null;
        item.bilingualFile = "";
        item.translatedAssFile = "";
        item.bilingualAssFile = "";
        item.translatedVttFile = "";
        item.bilingualVttFile = "";
        item.segments = [];
        item.corrected = false;
        item.exported = false;
        item.exportFile = "";
      }
      if (!item.jobId) {
        setStep("提取音频");
        const extracted = await batchFetch("/api/extract-audio", { filePath: item.path, name: item.name });
        item.jobId = extracted.jobId;
      }
      setStep("识别字幕");
      let recognized;
      try {
        recognized = await batchFetch("/api/transcribe", { jobId: item.jobId, asrConfig });
      } catch (error) {
        // 清理缓存 may have removed the extracted WAV (or the whole job) since
        // this item's jobId was created — re-extract from the source video once
        // and retry instead of failing the file.
        if (!isAbortError(error) && /audio cache was not found|job not found/i.test(String(error?.message || ""))) {
          setStep("提取音频");
          const extracted = await batchFetch("/api/extract-audio", { filePath: item.path, name: item.name });
          item.jobId = extracted.jobId;
          setStep("识别字幕");
          recognized = await batchFetch("/api/transcribe", { jobId: item.jobId, asrConfig });
        } else {
          throw error;
        }
      }
      item.transcriptFile = recognized.transcriptFile;
      item.warning = recognized.warning || "";
    }
  });
}

// Step 3 — AI correction (if enabled) + translation for every file.
ignoreTranslationMemory.addEventListener("change", () => {
  if (batchMode) updateBatchActionButtons();
});

async function runBatchTranslate({ restart = false, resume = false, fresh = ignoreTranslationMemory.checked,
  freshItems = new Map() } = {}) {
  if (batchActive) {
    return;
  }
  const modelSettings = getModelSettings();
  const configProblem = getModelConfigProblem(modelSettings);
  if (configProblem) {
    setWorkflowView("translate", { skipScroll: true });
    updateLlmConfigAlert(configProblem);
    await showAppConfirm({
      title: "翻译配置不完整",
      message: configProblem,
      primaryText: "知道了",
      secondaryText: "取消",
      tone: "warning"
    });
    return;
  }
  const correction = correctionSettings(modelSettings);
  const sendForCorrection = correction !== modelSettings && correction.correctionMode !== "off";
  if (sendForCorrection && !await confirmBatchCorrection(correction)) return;
  if (fresh && !resume && !await showAppConfirm({
    title: "整批重新翻译", message: "将重新翻译这批任务，包括已有译文的项目。原有翻译记忆会保留。",
    primaryText: "重新翻译", secondaryText: "取消"
  })) return;
  ignoreTranslationMemory.checked = false;
  resumeAction = (again) => runBatchTranslate({ restart: Boolean(again), resume: !again, fresh,
    freshItems: again ? new Map() : freshItems });
  const tgt = targetLanguage.value || "zh-CN";
  const subtitleStyle = getSubtitleStyleSettings();
  const correctionOn = modelSettings.correctionMode !== "off";
  await runBatchLoop({
    stepName: "翻译",
    restart,
    isItemDone: (item) => itemTranslated(item) && (!fresh || freshItems.get(item.jobId) === "done"),
    processItem: async (item, { restart, setStep }) => {
      if (!itemRecognized(item)) {
        throw new Error("尚未识别字幕");
      }
      if (restart) {
        item.translatedFile = null;
        item.bilingualFile = "";
        item.translatedAssFile = "";
        item.bilingualAssFile = "";
        item.translatedVttFile = "";
        item.bilingualVttFile = "";
        item.segments = [];
        item.exported = false;
        item.exportFile = "";
      }
      if (correctionOn && (restart || !item.corrected)) {
        setStep(isLocalModelProvider(correction.provider) ? "离线整理" : "AI 校正");
        const corrected = await batchFetch("/api/correct-transcript", {
          jobId: item.jobId,
          file: item.transcriptFile,
          llmConfig: correction,
          mode: correction.correctionMode,
          restart
        });
        if (corrected.correctedTranscriptFile) {
          item.transcriptFile = corrected.correctedTranscriptFile;
        }
        item.corrected = true;
      }
      setStep("翻译");
      const resumeFresh = fresh && resume && freshItems.get(item.jobId) === "started";
      if (fresh) freshItems.set(item.jobId, "started");
      const translated = await batchFetch("/api/translate", {
        jobId: item.jobId,
        file: item.transcriptFile,
        targetLanguage: tgt,
        llmConfig: modelSettings,
        subtitleStyle,
        ignoreTranslationMemory: fresh,
        resumeFresh,
        restart
      });
      delete item.pendingTranslationRows;
      if (fresh) freshItems.set(item.jobId, "done");
      item.exported = false;
      item.exportFile = "";
      item.translatedFile = translated.translatedFile || "";
      item.bilingualFile = translated.bilingualFile || "";
      item.translatedAssFile = translated.translatedAssFile || "";
      item.bilingualAssFile = translated.bilingualAssFile || "";
      item.translatedVttFile = translated.translatedVttFile || "";
      item.bilingualVttFile = translated.bilingualVttFile || "";
      item.segments = Array.isArray(translated.segments) ? translated.segments : [];
    }
  });
}

// Step 4 — hard-burn export for every file using the current export settings.
function runBatchExport({ restart = false } = {}) {
  if (batchActive || needsFfmpegSetup()) {
    return Promise.resolve();
  }
  resumeAction = (again) => runBatchExport({ restart: Boolean(again) });
  const subtitleStyle = getSubtitleStyleSettings();
  const exportBase = {
    crf: Number(exportCrf.value || 23),
    preset: exportPreset.value || "veryfast",
    outputDir: exportOutputDir.value.trim(),
    subtitleStyle
  };
  return runBatchLoop({
    stepName: "压制",
    restart,
    isItemDone: (item) => itemExported(item),
    processItem: async (item, { setStep }) => {
      if (!itemTranslated(item)) {
        throw new Error("尚未翻译");
      }
      setStep("压制导出");
      const exported = await batchFetch("/api/export", {
        jobId: item.jobId,
        subtitleFile: batchSelectedSubtitle(item),
        ...exportBase
      });
      item.exportFile = exported.outputFile || "";
      item.exported = true;
    }
  });
}

async function stopBatch() {
  if (!batchActive) {
    return;
  }
  stoppingTask = true;
  batchStopRequested = true;
  taskStopButton.disabled = true;
  taskStatus.textContent = "正在停止批量";
  taskDetail.textContent = "正在停止当前文件…";
  const taskId = batchCurrentTaskId;
  if (batchController) {
    batchController.abort();
  }
  try {
    await fetch("/api/tasks/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ taskId, jobId: "" })
    });
  } catch {
    // already aborted locally
  }
}

batchChooseButton?.addEventListener("click", startBatchFromButton);

for (const element of [
  subtitleFont,
  subtitleFontSize,
  subtitleSecondaryFontSize,
  subtitleOutline,
  subtitleShadow,
  subtitleMarginV,
  subtitleSourceColor,
  subtitleTranslatedColor,
  subtitleSpeakerColors,
  subtitleDisplayTiming
]) {
  if (!element) {
    continue;
  }
  element.addEventListener("input", saveSubtitleStyleSettings);
  element.addEventListener("change", saveSubtitleStyleSettings);
}

for (const element of [
  asrModel,
  asrLanguage,
  asrComputeType,
  asrVadFilter,
  asrVadThreshold,
  asrVadMethod,
  asrVadSilence,
  asrWordTimestamps,
  asrDenoiseMode,
  asrDiarize,
  asrMaxSpeakers,
  asrDiarizationEngine,
  asrDiarizeDevice
].filter(Boolean)) {
  element.addEventListener("change", () => {
    if (element === asrModel) {
      forgetDownload(downloadAsrButton);
      preferredWhisperId = asrModel.value;
      resetDeleteAsrConfirm();
      resetWhisperDownloadStatus();
      updateAsrSelectionStatus();
    }
    if (element === asrLanguage) updateAsrEngineUi();
    if (element === asrDiarizationEngine) {
      forgetDownload(downloadSpeakerModelButton);
      refreshSpeakerModels();
    }
    if (element === asrDiarizationEngine || element === asrDiarizeDevice) forgetDownload(installSpeakerRuntimeButton);
    saveAsrSettings();
    updateAudioStage();
    updateDenoiseUi();
    updateDiarizationEngineUi();
  });
}

// The token field saves on typing (like the LLM API key), not just on blur.
if (asrHfToken) {
  const onTokenEdit = () => {
    hfTokenEdited = true;
    renderCredentialActions("asr");
    saveAsrSettings();
  };
  asrHfToken.addEventListener("input", onTokenEdit);
  asrHfToken.addEventListener("change", onTokenEdit);
}

// The HF token input and the pyannote acceleration select only make sense
// with the pyannote engine selected (cam++ keeps its own device logic).
function updateDiarizationEngineUi() {
  if (!asrDiarizationEngine) {
    return;
  }
  const hidePyannoteOnly = asrDiarizationEngine.value !== "pyannote";
  if (asrHfTokenOption) {
    asrHfTokenOption.classList.toggle("hidden", hidePyannoteOnly);
  }
  if (asrDiarizeDeviceOption) {
    asrDiarizeDeviceOption.classList.toggle("hidden", hidePyannoteOnly);
  }
  renderSpeakerModelStatus();
}

function speakerSize(bytes) {
  if (bytes >= 1e9) return (bytes / 1e9).toFixed(2) + " GB";
  return bytes >= 1e6 ? (bytes / 1e6).toFixed(bytes < 10e6 ? 1 : 0) + " MB" : formatBytes(bytes || 0);
}

function selectedSpeakerRuntime() {
  const engine = normalizeAsrDiarizationEngine(asrDiarizationEngine.value);
  const diarizeDevice = normalizeAsrDiarizeDevice(asrDiarizeDevice.value);
  return { engine, diarizeDevice, runtime: speakerModelStatuses?.[engine]?.runtimes?.[diarizeDevice] };
}

function renderSpeakerRuntimeStatus() {
  const { engine, runtime } = selectedSpeakerRuntime();
  const device = { cpu: "CPU", cuda: "CUDA", mps: "Apple GPU" }[runtime?.device];
  speakerRuntimeName.textContent = device ? "分离环境 · " + device : "分离环境";
  if (speakerRuntimeBusy) {
    setState(speakerRuntimeState, "准备中", "");
    restoreDownloadControls(installSpeakerRuntimeButton, false);
    return;
  }
  const ready = runtime?.ready;
  const failed = !runtime && (speakerModelStatuses?.[engine]?.runtimeError || speakerModelStatuses?.[engine]?.error);
  const phase = failed ? "检查失败" : !runtime ? "检查中…" : ready ? "已就绪" :
    runtime.partialBytes ? "未完成" : "待安装";
  setState(speakerRuntimeState, phase, ready ? "ok" : failed ? "error" : "");
  installSpeakerRuntimeButton.disabled = !runtime || ready;
  installSpeakerRuntimeButton.textContent = ready ? "已安装" : runtime?.partialBytes ? "继续安装" : "安装环境";
  const size = runtime?.totalBytes ? "PyTorch 组件约 " + speakerSize(runtime.totalBytes) +
    (runtime.partialBytes ? "，已缓存 " + speakerSize(runtime.partialBytes) : "") + "。" : "";
  setState(speakerRuntimeStatus, failed || (runtime && !ready ? size + "可提前安装，首次使用时也会自动补齐依赖。" : ""), failed ? "error" : "");
  restoreDownloadControls(installSpeakerRuntimeButton, ready);
}

function installSpeakerRuntime() {
  const { engine, diarizeDevice, runtime } = selectedSpeakerRuntime();
  if (!runtime || runtime.ready) return false;
  return startDownload({
    buttons: [installSpeakerRuntimeButton], status: speakerRuntimeStatus,
    title: (engine === "pyannote" ? "pyannote" : "CAM++") + " 分离环境",
    url: "/api/speaker-runtime/install", picker: asrDiarizationEngine, modelId: engine,
    payload: { engine, diarizeDevice }, formatSize: speakerSize,
    setBusy(busy) {
      speakerRuntimeBusy = busy;
      renderSpeakerModelStatus();
    },
    async refresh() {
      await refreshSpeakerModels();
      if (engine === "funasr" && activeAsrEngine() === "funasr") await refreshFunRuntime();
    }
  });
}

function renderSpeakerModelStatus() {
  const engine = normalizeAsrDiarizationEngine(asrDiarizationEngine.value);
  const info = speakerModelStatuses?.[engine];
  const name = engine === "pyannote" ? "pyannote 3.1" : "CAM++";
  speakerModelName.textContent = name + " 分离模型";
  asrDiarizationEngine.disabled = speakerModelBusy || speakerRuntimeBusy;
  asrDiarizeDevice.disabled = speakerRuntimeBusy;
  refreshSpeakerModelsButton.disabled = speakerModelBusy || speakerRuntimeBusy;
  renderSpeakerRuntimeStatus();
  if (speakerModelBusy) {
    setState(speakerModelState, "下载中", "");
    restoreDownloadControls(downloadSpeakerModelButton, false);
    return;
  }
  const ready = info?.ready === true;
  const downloaded = (info?.bytes || 0) + (info?.partialBytes || 0);
  const partial = !ready && downloaded > 0;
  const size = info?.totalBytes ? " · " + speakerSize(info.totalBytes) : "";
  const problem = info?.error;
  const label = problem ? "检查失败" : !info ? "检查中…" : ready ? "已就绪" :
    partial ? "未完成" : "未下载";
  setState(speakerModelState, label + size, problem ? "error" : ready ? "ok" : "");
  const details = partial ? "已缓存 " + speakerSize(downloaded) + "，" : "";
  setState(speakerModelStatus, problem || (!info || ready ? "" : !info.missing.length ?
    "模型文件已齐全，可修复本地缓存索引。" : details + "待下载 · " + info.missing.join("、")), problem ? "error" : "");
  downloadSpeakerModelButton.textContent = ready ? "已下载" : partial ?
    info.missing.length ? "继续下载" : "修复索引" : "下载模型";
  downloadSpeakerModelButton.disabled = ready || !info || Boolean(problem);
  restoreDownloadControls(downloadSpeakerModelButton, ready);
}

async function refreshSpeakerModels() {
  const probe = ++speakerModelProbe;
  try {
    const response = await fetch("/api/speaker-models", { signal: AbortSignal.timeout(15000) });
    const result = await response.json();
    if (!response.ok || !result.models) throw new Error("Missing model status");
    if (probe !== speakerModelProbe) return;
    speakerModelStatuses = result.models;
  } catch {
    if (probe !== speakerModelProbe) return;
    const problem = { error: "无法检查分离模型，请点击刷新重试。" };
    speakerModelStatuses = { pyannote: problem, funasr: problem };
  }
  renderSpeakerModelStatus();
}

function speakerModelPayload(engine) {
  if (engine === "funasr") return { engine };
  const hfToken = asrHfToken.value.trim();
  if (hfToken) return { engine, hfToken };
  if (hasSavedCredential("pyannote")) return { engine, useSavedHfToken: true };
  if (speakerModelStatuses?.pyannote?.needsToken) {
    asrHfToken.focus();
    throw new Error("请先填写 HF Token 并接受下方两个模型的使用条款。");
  }
  return { engine };
}

async function downloadSpeakerModel() {
  const engine = normalizeAsrDiarizationEngine(asrDiarizationEngine.value);
  if (engine === "pyannote") await startupAppSettings;
  if (engine !== asrDiarizationEngine.value || speakerModelStatuses?.[engine]?.ready) return false;
  return startDownload({
    buttons: [downloadSpeakerModelButton], status: speakerModelStatus,
    title: (engine === "pyannote" ? "pyannote" : "CAM++") + " 分离模型",
    url: "/api/speaker-models/download", picker: asrDiarizationEngine, modelId: engine,
    makePayload: () => speakerModelPayload(engine), formatSize: speakerSize,
    setBusy(busy) {
      speakerModelBusy = busy;
      renderSpeakerModelStatus();
    },
    refresh: refreshSpeakerModels
  });
}

function funRuntimeSummary() {
  if (currentDownload?.buttons.includes(installFunRuntime) && !currentDownload.settled) return "安装中";
  if (!funStatus) return "检测中";
  if (funStatus.error) return "检测失败";
  if (funStatus.ready) return "环境已就绪";
  if (funStatus.version && funStatus.version !== funStatus.target) return "环境待更新";
  return funStatus.version ? "环境待修复" : "待安装环境";
}

function renderFunRuntime() {
  renderEnvironment();
  if (currentDownload?.buttons.includes(installFunRuntime)) {
    restoreDownloadControls(installFunRuntime, false);
    return;
  }
  const { ready, version, target = "1.5.0", error } = funStatus || {};
  const old = version && version !== target;
  installFunRuntime.disabled = Boolean(!funStatus || ready || error);
  installFunRuntime.textContent = ready ? "已安装" : old ? "更新至 " + target : version ? "修复环境" : "安装环境";
  const state = "FunASR " + (version || target) + " · " + funRuntimeSummary();
  const message = ready ? "分离开启时按 350 毫秒停顿断句。" : old ? "升级复用本机模型和已有的兼容依赖。" :
    "首次使用会安装依赖。Windows 全新环境需下载约 720 MB 的主要组件及其他依赖。";
  setState(funRuntimeState, state, error ? "error" : ready ? "ok" : "");
  setState(funRuntimeNote, error || message, error ? "error" : "");
  restoreDownloadControls(installFunRuntime, ready);
}

async function refreshFunRuntime() {
  const request = ++funStatusRequest;
  funStatus = null;
  renderFunRuntime();
  let result;
  try {
    const response = await fetch("/api/funasr/status");
    result = await response.json();
    if (!response.ok || !result?.ok || typeof result.ready !== "boolean") {
      throw new Error(result?.error || "检查失败，请刷新。");
    }
  } catch (error) {
    result = { error: formatFetchError(error) };
  }
  if (request !== funStatusRequest) return;
  funStatus = result;
  renderFunRuntime();
}

function installParaformerRuntime() {
  return startDownload({
    buttons: [installFunRuntime],
    status: funRuntimeNote,
    title: "FunASR 识别环境",
    url: "/api/speaker-runtime/install",
    payload: { engine: "paraformer" },
    setBusy: renderFunRuntime,
    async refresh() {
      await refreshFunRuntime();
      await refreshSpeakerModels();
    }
  });
}

function updateAsrEngineUi() {
  const selected = normalizeAsrChineseEngine(asrChineseEngine.value);
  const engine = activeAsrEngine();
  lastAsrEngine = selected;
  for (const name of ["whisper", "cohere", "funasr"]) {
    for (const field of document.querySelectorAll("." + name + "-asr-field")) {
      field.classList.toggle("hidden", name !== engine);
    }
  }
  asrChineseEngineHint.hidden = selected === engine;
  asrChineseEngineHint.textContent = selected === engine ? ""
    : (selected === "funasr" ? "FunASR 仅支持中文" : "Cohere 不支持所选语言") + "，本次将使用 Whisper 识别。";
  funAsrAutoHint.hidden = asrLanguage.value !== "auto";
  asrDeviceField.classList.toggle("hidden", engine !== "whisper");
  const cudaOption = asrDevice.querySelector('option[value="cuda"]');
  cudaOption.hidden = cudaOption.disabled = latestCudaStatus?.supported === false;
  if (cudaOption.disabled && asrDevice.value === "cuda") asrDevice.value = "auto";
  if (engine === "cohere") renderCohereAsrStatus();
  if (engine === "funasr") refreshFunRuntime();
  updateDenoiseUi();
  updateXxlEngineHint();
  updateAudioStage();
}

asrChineseEngine.addEventListener("change", async () => {
  if (asrChineseEngine.value === "funasr") {
    const confirmed = await showAppConfirm({
      title: "使用 FunASR 识别中文",
      message: "首次识别中文时会自动下载 Paraformer-zh 和配套模型，合计约 2.2 GB。",
      detail: "中英混说建议使用 Whisper。选择其他源语言时，程序会改用 Whisper。",
      primaryText: "使用 FunASR",
      secondaryText: "取消",
      tone: "warning"
    });
    if (!confirmed) asrChineseEngine.value = lastAsrEngine;
  }
  resetDeleteAsrConfirm();
  updateAsrEngineUi();
  saveAsrSettings();
  if (asrChineseEngine.value === "cohere" && !latestCohereAsrStatus) refreshCohereAsrStatus();
});

cohereRetryWindows?.addEventListener("change", saveAsrSettings);
cohereDevice.addEventListener("change", () => {
  renderCohereDevice();
  saveAsrSettings();
});
cohereAsrModel?.addEventListener("change", () => {
  forgetDownload(downloadCohereAsrButton);
  savedCohereAsrModelId = cohereAsrModel.value;
  renderCohereAsrStatus();
  saveAsrSettings();
});
refreshCohereAsrButton.addEventListener("click", refreshCohereAsrStatus);
bindDownload(downloadCohereAsrButton, "cohereStopButton", downloadCohereAsr);
bindDownload(installFunRuntime, "funRuntimeStop", installParaformerRuntime);
document.querySelector("#refreshFunRuntime").addEventListener("click", refreshFunRuntime);
bindDownload(downloadSpeakerModelButton, "speakerModelStopButton", downloadSpeakerModel);
bindDownload(installSpeakerRuntimeButton, "speakerRuntimeStopButton", installSpeakerRuntime);
refreshSpeakerModelsButton.addEventListener("click", () => refreshSpeakerModels());
deleteCohereAsrButton?.addEventListener("click", deleteCohereAsr);

asrDevice.addEventListener("change", async () => {
  saveAsrSettings();
  if (asrDevice.value === "cuda") {
    const ok = await validateCudaSelection();
    if (!ok) {
      taskDetail.textContent = "\u5f53\u524d\u73af\u5883\u4e0d\u652f\u6301 NVIDIA CUDA\uff0c\u8bf7\u6539\u7528 CPU \u6216\u5148\u5b89\u88c5 CUDA";
    }
  }
});

refreshAsrModelsButton.addEventListener("click", () => {
  resetWhisperDownloadStatus();
  return refreshAsrModels();
});
bindDownload(downloadAsrButton, "whisperStopButton", downloadSelectedAsrModel);
deleteAsrModelButton.addEventListener("click", deleteSelectedAsrModel);
installDenoiseButton.addEventListener("click", installDenoiseDependency);
bindDownload(downloadXxlEngineButton, "xxlStopButton", downloadXxlEngine);
checkCudaButton.addEventListener("click", refreshCudaStatus);
headerCheckCudaButton.addEventListener("click", refreshCudaStatus);
installCudaButton.addEventListener("click", cudaPrimaryAction);
headerInstallCudaButton.addEventListener("click", cudaPrimaryAction);

llmProvider.addEventListener("change", () => {
  const next = llmProvider.value;
  inactiveModelProfiles.set(displayedModelProvider, readProviderFields(displayedModelProvider));
  applyProviderFields(next, inactiveModelProfiles.get(next));
  settingsStatus.textContent = "";
  clearLlmModelOptions();
  lastLlmConfigError = "";
  saveModelSettings();
  updateLlmConfigAlert();
});

localLlmModel?.addEventListener("change", () => {
  forgetDownload(downloadLocalLlmButton);
  renderLocalLlmStatus();
  scheduleModelSettingsSave();
  updateLlmConfigAlert();
});
bindDownload(downloadLocalLlmButton, "localLlmStopButton", downloadLocalLlm);
deleteLocalLlmButton?.addEventListener("click", deleteLocalLlm);

[llmApiKey, llmNoApiKey, llmBaseUrl, llmModel, targetLanguage, translationBatchSize, asrCorrectionMode, correctionProvider, translationGlossary, llmSkipMusicTranslation].forEach((control) => {
  if (!control) {
    return;
  }
  const onModelEdit = () => {
    if ([correctionProvider, asrCorrectionMode, llmModel].includes(control)) updateCorrectionFields();
    lastLlmConfigError = "";
    if (control === llmBaseUrl || control === llmApiKey || control === llmNoApiKey) {
      clearLlmModelOptions();
    }
    if (control === llmBaseUrl && browserCredentials.get(displayedModelProvider)?.value === llmApiKey.value) {
      llmApiKey.value = "";
    }
    if (control === llmNoApiKey) {
      updateModelAuthFields();
    }
    renderCredentialActions("model");
    scheduleModelSettingsSave();
    updateLlmConfigAlert();
  };
  control.addEventListener("input", onModelEdit);
  control.addEventListener("change", onModelEdit);
});

for (const section of ["model", "asr"]) {
  document.querySelector("#" + section + "CredentialAction")?.addEventListener("click", () => handleCredentialAction(section));
  document.querySelector("#" + section + "CredentialForget")?.addEventListener("click", () => handleCredentialAction(section, true));
  renderCredentialActions(section);
}

llmModel.addEventListener("focus", () => showLlmModelSuggestions());
llmModel.addEventListener("click", () => showLlmModelSuggestions());
llmModel.addEventListener("input", () => showLlmModelSuggestions());
llmModel.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    hideLlmModelSuggestions();
  }
});
document.addEventListener("click", (event) => {
  if (!llmModelSuggestions || event.target.closest(".model-picker")) {
    return;
  }
  hideLlmModelSuggestions();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && onlineImportBackdrop && !onlineImportBackdrop.classList.contains("hidden")) {
    closeOnlineImportDialog();
  }
});

saveSettingsButton.addEventListener("click", async () => {
  saveAsrSettings();
  saveModelSettings();
  saveSubtitleStyleSettings();
  saveExportSettings();
  settingsStatus.textContent = "正在保存配置…";
  const revision = modelSettingsRevision;
  await startupModelSettings;
  await Promise.all([saveAppSettings(), modelSettingsWrite]);
  if (revision === modelSettingsRevision) {
    settingsStatus.textContent = credentialWarnings.size ? "请检查上方密钥保存提示。" : "配置已保存。";
  }
  updateLlmConfigAlert();
});

testModelButton.addEventListener("click", async () => {
  saveModelSettings();
  resourceTesting++;
  scheduleResourceRefresh();
  const revision = modelSettingsRevision;
  settingsStatus.textContent = "\u6b63\u5728\u6d4b\u8bd5\u914d\u7f6e";
  try {
    const response = await fetch("/api/test-llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ llmConfig: getModelSettings() })
    });
    const result = await response.json();
    if (revision !== modelSettingsRevision) return;
    if (!response.ok) {
      throw new Error(result.error || "\u6d4b\u8bd5\u5931\u8d25");
    }
    lastLlmConfigError = "";
    settingsStatus.textContent = `\u6d4b\u8bd5\u6210\u529f: ${result.provider}`;
    updateLlmConfigAlert("\u5927\u6a21\u578b\u8fde\u63a5\u6d4b\u8bd5\u6210\u529f\uff0c\u53ef\u4ee5\u8fdb\u884c AI \u6821\u6b63\u548c\u7ffb\u8bd1\u3002", "ok");
  } catch (error) {
    if (revision !== modelSettingsRevision) return;
    lastLlmConfigError = formatFetchError(error);
    settingsStatus.textContent = lastLlmConfigError;
    updateLlmConfigAlert();
  } finally {
    resourceTesting--;
    scheduleResourceRefresh();
  }
});

refreshLlmModelsButton.addEventListener("click", refreshLlmModels);

async function openOnlineImportDialog() {
  if (!onlineImportBackdrop || !onlineVideoUrl || !onlineVideoOutputDir) {
    return;
  }
  onlineVideoUrl.value = "";
  onlineVideoOutputDir.value = localStorage.getItem(onlineVideoOutputDirKey) || "";
  if (onlineVideoQuality) {
    onlineVideoQuality.value = localStorage.getItem(onlineVideoQualityKey) || "best";
  }
  if (onlineVideoProxy) {
    onlineVideoProxy.value = localStorage.getItem(onlineVideoProxyKey) || "";
    if (/[@?#]/.test(onlineVideoProxy.value)) localStorage.removeItem(onlineVideoProxyKey);
  }
  if (onlineVideoCookies) {
    onlineVideoCookies.value = localStorage.getItem(onlineVideoCookiesKey) || "";
  }
  setOnlineImportStatus("\u5efa\u8bae\u9009\u62e9\u78c1\u76d8\u7a7a\u95f4\u5145\u8db3\u7684\u76ee\u5f55\u3002");
  onlineImportBackdrop.classList.remove("hidden");
  onlineImportBackdrop.setAttribute("aria-hidden", "false");
  onlineVideoUrl.focus();
  if (!onlineVideoOutputDir.value) {
    try {
      const response = await fetch("/api/online-video/default-dir");
      const result = await response.json();
      if (response.ok && result.folder) {
        onlineVideoOutputDir.placeholder = `\u9ed8\u8ba4\uff1a${result.folder}`;
      }
    } catch {
      // The backend default is still used if the hint cannot be read.
    }
  }
}

function closeOnlineImportDialog() {
  if (!onlineImportBackdrop) {
    return;
  }
  onlineImportBackdrop.classList.add("hidden");
  onlineImportBackdrop.setAttribute("aria-hidden", "true");
}

function setOnlineImportStatus(message, kind = "") {
  if (!onlineImportStatus) {
    return;
  }
  onlineImportStatus.textContent = message;
  onlineImportStatus.classList.toggle("error", kind === "error");
}

async function chooseOnlineVideoFolder() {
  if (!onlineVideoOutputDir || !chooseOnlineVideoFolderButton) {
    return;
  }
  chooseOnlineVideoFolderButton.disabled = true;
  try {
    const response = await fetch("/api/select-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current: onlineVideoOutputDir.value.trim(),
        purpose: "online-video"
      })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u9009\u62e9\u76ee\u5f55\u5931\u8d25");
    }
    if (result.folder) {
      onlineVideoOutputDir.value = result.folder;
      localStorage.setItem(onlineVideoOutputDirKey, result.folder);
      setOnlineImportStatus("\u5df2\u9009\u62e9\u4fdd\u5b58\u76ee\u5f55\u3002");
    }
  } catch (error) {
    setOnlineImportStatus(formatFetchError(error), "error");
  } finally {
    chooseOnlineVideoFolderButton.disabled = false;
  }
}

async function chooseOnlineVideoCookies() {
  if (!onlineVideoCookies || !chooseOnlineVideoCookiesButton) {
    return;
  }
  chooseOnlineVideoCookiesButton.disabled = true;
  try {
    const response = await fetch("/api/select-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current: onlineVideoCookies.value.trim(),
        purpose: "online-cookies"
      })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u9009\u62e9 Cookies \u6587\u4ef6\u5931\u8d25");
    }
    if (result.file) {
      onlineVideoCookies.value = result.file;
      localStorage.setItem(onlineVideoCookiesKey, result.file);
      setOnlineImportStatus("\u5df2\u9009\u62e9 Cookies \u6587\u4ef6\u3002");
    }
  } catch (error) {
    setOnlineImportStatus(formatFetchError(error), "error");
  } finally {
    chooseOnlineVideoCookiesButton.disabled = false;
  }
}

async function updateYtDlp() {
  if (updateYtDlpButton) {
    updateYtDlpButton.disabled = true;
  }
  closeOnlineImportDialog();
  const controller = beginUtilityProgress("yt-dlp", "\u6b63\u5728\u66f4\u65b0 yt-dlp\uff0c\u8fd9\u53ef\u4ee5\u89e3\u51b3\u90e8\u5206\u7f51\u7ad9\u89c4\u5219\u53d8\u52a8\u5bfc\u81f4\u7684\u4e0b\u8f7d\u5931\u8d25", 12, 82);
  try {
    const response = await fetch("/api/online-video/update-ytdlp", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({}),
      signal: controller.signal
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "yt-dlp \u66f4\u65b0\u5931\u8d25");
    }
    finishUtilityProgress("yt-dlp", "yt-dlp \u5df2\u66f4\u65b0", true);
  } catch (error) {
    if (isAbortError(error)) {
      finishUtilityProgress(text.cancelled, "yt-dlp \u66f4\u65b0\u5df2\u505c\u6b62", false);
      return;
    }
    finishUtilityProgress("yt-dlp", formatFetchError(error), false);
  } finally {
    if (updateYtDlpButton) {
      updateYtDlpButton.disabled = false;
    }
  }
}

async function importOnlineVideo() {
  const url = onlineVideoUrl?.value.trim() || "";
  const outputDir = onlineVideoOutputDir?.value.trim() || "";
  const quality = onlineVideoQuality?.value || "best";
  const proxy = onlineVideoProxy?.value.trim() || "";
  const cookiesPath = onlineVideoCookies?.value.trim() || "";
  if (!/^https?:\/\//i.test(url)) {
    setOnlineImportStatus("\u8bf7\u8f93\u5165\u4ee5 http:// \u6216 https:// \u5f00\u5934\u7684\u5728\u7ebf\u89c6\u9891\u5730\u5740\u3002", "error");
    onlineVideoUrl?.focus();
    return;
  }
  if (proxy && !/^(https?|socks[45]?h?):\/\//i.test(proxy)) {
    setOnlineImportStatus("\u4ee3\u7406\u5730\u5740\u9700\u5305\u542b\u534f\u8bae\uff0c\u4f8b\u5982 http://127.0.0.1:7890 \u6216 socks5://127.0.0.1:1080\u3002", "error");
    onlineVideoProxy?.focus();
    return;
  }
  if (outputDir) {
    localStorage.setItem(onlineVideoOutputDirKey, outputDir);
  }
  localStorage.setItem(onlineVideoQualityKey, quality);
  if (proxy && !/[@?#]/.test(proxy)) {
    localStorage.setItem(onlineVideoProxyKey, proxy);
  } else {
    localStorage.removeItem(onlineVideoProxyKey);
  }
  if (cookiesPath) {
    localStorage.setItem(onlineVideoCookiesKey, cookiesPath);
  } else {
    localStorage.removeItem(onlineVideoCookiesKey);
  }

  closeOnlineImportDialog();
  onlineImportButton.disabled = true;
  const controller = beginUtilityProgress("\u5728\u7ebf\u89c6\u9891", "\u6b63\u5728\u8c03\u7528 yt-dlp \u4e0b\u8f7d\u89c6\u9891", 2, 2);
  try {
    const response = await fetch("/api/online-video/download", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ url, outputDir, quality, proxy, cookiesPath }),
      signal: controller.signal
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u5728\u7ebf\u89c6\u9891\u4e0b\u8f7d\u5931\u8d25");
    }
    if (!result.file?.path) {
      throw new Error(result.error || "\u5728\u7ebf\u89c6\u9891\u4e0b\u8f7d\u5931\u8d25");
    }
    finishUtilityProgress("\u5728\u7ebf\u89c6\u9891", "\u4e0b\u8f7d\u5b8c\u6210\uff0c\u5df2\u5bfc\u5165\u5f53\u524d\u89c6\u9891", true);
    const file = createVideoDescriptor(result.file || {});
    loadVideo(file, result.file.path);
    taskDetail.textContent = `\u5728\u7ebf\u89c6\u9891\u5df2\u4fdd\u5b58: ${result.folder || getBaseName(result.file.path)}`;
    progressBar.style.width = "100%";
  } catch (error) {
    if (isAbortError(error)) {
      finishUtilityProgress(text.cancelled, "\u5728\u7ebf\u89c6\u9891\u4e0b\u8f7d\u5df2\u505c\u6b62", false);
      return;
    }
    const message = formatFetchError(error);
    finishUtilityProgress("\u4e0b\u8f7d\u5931\u8d25", message, false);
  } finally {
    onlineImportButton.disabled = false;
  }
}

function createVideoDescriptor(fileInfo = {}) {
  return {
    name: fileInfo.name || getBaseName(fileInfo.path || "video"),
    size: Number(fileInfo.size || 0),
    type: fileInfo.type || inferVideoMime(fileInfo.name || fileInfo.path || "")
  };
}

async function getLocalFilePath(file) {
  if (!window.subtitleBridge?.getFilePath) {
    return "";
  }
  return window.subtitleBridge.getFilePath(file) || "";
}

function isSubtitleFileName(name) {
  return /\.(srt|ass|ssa)$/i.test(String(name || ""));
}

// Each opened subtitle file becomes a job at the proofreading step (the
// server keeps its cues and attaches a same-named video beside it); the
// first one is opened. Calls queue up so two quick opens never interleave.
let subtitleOpenQueue = Promise.resolve();

// 首页「导入字幕文件」: the desktop app's native picker returns paths; browser
// mode has no paths, so the hidden file input hands over File objects.
async function chooseSubtitleFiles() {
  if (window.subtitleBridge?.chooseSubtitles) {
    openSubtitleFiles(await window.subtitleBridge.chooseSubtitles());
    return;
  }
  subtitleInput.click();
}

// Entries are local paths, or File objects (browser mode) whose content is
// uploaded.
function openSubtitleFiles(entries) {
  const files = (Array.isArray(entries) ? entries : []).filter((entry) =>
    (typeof entry === "string" && entry) || (entry && typeof entry.arrayBuffer === "function" && entry.name)
  );
  if (files.length > 0) {
    subtitleOpenQueue = subtitleOpenQueue.then(() => importSubtitleFiles(files)).catch(() => {});
  }
  return subtitleOpenQueue;
}

async function subtitleImportRequest(entry) {
  if (typeof entry === "string") {
    return { name: entry.split(/[\\/]/).pop(), body: { filePath: entry } };
  }
  return { name: entry.name, body: { fileName: entry.name, contentBase64: arrayBufferToBase64(await entry.arrayBuffer()) } };
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let index = 0; index < bytes.length; index += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(index, index + 0x8000));
  }
  return btoa(binary);
}

async function importSubtitleFiles(filePaths) {
  await startupSettingsReady;
  // Settle a running task and unsaved edits first: once declined, nothing
  // may have been created on the server.
  if (!(await confirmStopActiveTask()) || !(await ensureSubtitleEditsSaved())) {
    return;
  }
  let opened = null;
  const failures = [];
  for (const entry of filePaths) {
    let name = typeof entry === "string" ? entry.split(/[\\/]/).pop() : entry.name;
    try {
      const request = await subtitleImportRequest(entry);
      name = request.name;
      const response = await fetch("/api/import-subtitle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...request.body,
          targetLanguage: targetLanguage.value,
          subtitleStyle: getSubtitleStyleSettings()
        })
      });
      const result = await response.json();
      if (!response.ok || !result.job) {
        throw new Error(result.error || "\u6253\u5f00\u5b57\u5e55\u5931\u8d25");
      }
      opened ||= result;
    } catch (error) {
      failures.push(`${name}\uff1a${formatFetchError(error)}`);
    }
  }
  await loadRecentJobs();
  if (opened) {
    await restoreJob(opened.job);
    if (currentJobId === opened.job.id) {
      taskDetail.textContent = importedSubtitleSummary(opened);
    }
  }
  if (failures.length > 0) {
    await showAppConfirm({
      title: "\u65e0\u6cd5\u6253\u5f00\u5b57\u5e55\u6587\u4ef6",
      message: failures.join("\n"),
      primaryText: "\u77e5\u9053\u4e86",
      secondaryText: null,
      tone: "warning"
    });
  }
}

function importedSubtitleSummary(result) {
  const parts = [`\u5df2\u6253\u5f00\u5b57\u5e55\u6587\u4ef6\uff0c\u5171 ${result.cueCount} \u6761`];
  if (result.bilingual) {
    parts.push("\u5df2\u8bc6\u522b\u4e3a\u53cc\u8bed\u5b57\u5e55\uff08\u539f\u6587 + \u8bd1\u6587\uff09");
  }
  if (result.skippedCount > 0) {
    parts.push(`\u8df3\u8fc7 ${result.skippedCount} \u6761\u7279\u6548/\u6392\u7248\u5b57\u5e55`);
  }
  parts.push(result.uploaded
    ? "\u6d4f\u89c8\u5668\u4e0a\u4f20\u7684\u5b57\u5e55\u4e0d\u5173\u8054\u89c6\u9891\uff1a\u53ef\u4ee5\u6821\u5bf9\u3001\u7ffb\u8bd1\u3001\u5bfc\u51fa\u5b57\u5e55"
    : result.video
    ? `\u5df2\u5173\u8054\u540c\u540d\u89c6\u9891 ${String(result.video).split(/[\\/]/).pop()}`
    : "\u6ca1\u6709\u627e\u5230\u540c\u540d\u89c6\u9891\uff1a\u53ef\u4ee5\u6821\u5bf9\u3001\u7ffb\u8bd1\u3001\u5bfc\u51fa\u5b57\u5e55\uff0c\u538b\u5236\u9700\u8981\u628a\u89c6\u9891\u653e\u5728\u5b57\u5e55\u65c1\u8fb9\u5e76\u540c\u540d");
  return parts.join("\uff1b");
}

function isSupportedVideoFile(file) {
  return Boolean(file?.type?.startsWith("video/") || /\.(mp4|mkv|mov|avi|webm|wmv|m4v|flv|ts|m2ts)$/i.test(file?.name || ""));
}

function inferVideoMime(name) {
  const extension = getExtension(name).toLowerCase();
  const types = {
    mp4: "video/mp4",
    m4v: "video/mp4",
    mkv: "video/x-matroska",
    mov: "video/quicktime",
    avi: "video/x-msvideo",
    webm: "video/webm",
    wmv: "video/x-ms-wmv",
    flv: "video/x-flv",
    ts: "video/mp2t",
    m2ts: "video/mp2t"
  };
  return types[extension] || "video/*";
}

function getBaseName(value) {
  return String(value || "")
    .split(/[\\/]/)
    .pop() || "video";
}

// Populate the right-side media info from the server (ffprobe). Works for any
// container; replaces the removed in-page <video> preview.
async function fetchMediaInfo({ jobId = "", filePath = "", size = 0, name = "" } = {}) {
  metaSize.textContent = size ? formatBytes(size) : "--";
  metaDuration.textContent = "--";
  metaResolution.textContent = "--";
  metaType.textContent = name ? getExtension(name).toUpperCase() : "--";
  if (!jobId && !filePath) {
    return;
  }
  try {
    const response = await fetch("/api/media-info", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jobId, filePath })
    });
    const result = await response.json();
    if (!response.ok) {
      return;
    }
    if (result.size) metaSize.textContent = formatBytes(result.size);
    if (result.duration) metaDuration.textContent = formatDuration(result.duration);
    if (result.width && result.height) {
      metaResolution.textContent = `${result.width} x ${result.height}`;
      if (studioPreviewRes) {
        studioPreviewRes.textContent = `${result.width}×${result.height}`;
      }
    }
    if (result.type) metaType.textContent = result.type;
  } catch {
    // keep whatever we already showed
  }
}

async function loadVideo(file, filePath = "") {
  if (!(await confirmStopActiveTask()) || !(await ensureSubtitleEditsSaved())) {
    return;
  }
  exitBatchMode();
  selectedFile = file;
  selectedFilePath = filePath || "";

  fileTitle.textContent = file.name;
  setState(fileState, text.imported, "ok");
  fetchMediaInfo({ filePath, size: file.size, name: file.name });
  nextButton.disabled = false;
  nextButton.textContent = "\u8fdb\u5165\u97f3\u9891\u63d0\u53d6";
  currentStage = "import";
  currentJobId = null;
  currentAudioFile = null;
  selectedSubtitleIndex = -1;
  stopStudioPreviewAudio();
  if (studioPreviewRes) {
    studioPreviewRes.textContent = "16:9 预览";
  }
  highlightRecentJob();
  selectedFilePath = filePath || "";
  currentTranscriptFile = null;
  currentTranslatedFile = null;
  currentBilingualFile = null;
  currentTranslatedAssFile = null;
  currentBilingualAssFile = null;
  currentTranslatedVttFile = null;
  currentBilingualVttFile = null;
  currentStyledSubtitleFile = null;
  currentExportFile = null;
  clearSubtitleTable();
  subtitlePanel.classList.add("hidden");
  closeExportPanel();
  resultList.innerHTML = "";
  subtitleDownloadSection.classList.add("hidden");
  subtitleDownloadSelect.innerHTML = "";
  updateSubtitleDownloadButton();
  subtitleRows.innerHTML = "";
  queueEmpty.classList.add("hidden");
  taskRow.classList.remove("hidden");
  showTaskWarning("");
  resumeAction = null;
  setTaskControl("idle");
  taskName.textContent = file.name;
  taskDetail.textContent = text.readPending;
  taskStatus.textContent = "\u5bfc\u5165\u5b8c\u6210";
  progressBar.style.width = "35%";
  taskDetail.textContent = text.readDone;
  setWorkflowView("extract", { skipScroll: true });
}

async function extractAudio(file) {
  if (needsFfmpegSetup()) return;
  const controller = beginTask();
  setWorkflowView("extract", { skipScroll: true });
  nextButton.disabled = true;
  nextButton.textContent = text.extracting;
  taskStatus.textContent = text.extracting;
  taskDetail.textContent = selectedFilePath
    ? "\u6b63\u5728\u8c03\u7528 FFmpeg \u76f4\u63a5\u8bfb\u53d6\u672c\u5730\u89c6\u9891"
    : "\u6b63\u5728\u4e0a\u4f20\u89c6\u9891\u5e76\u8c03\u7528 FFmpeg";
  progressBar.style.width = "62%";
  stepExtract.classList.add("active");

  try {
    if (!selectedFilePath) {
      selectedFilePath = await getLocalFilePath(file);
    }
    if (!selectedFilePath && Number(file?.size || 0) > 512 * 1024 * 1024 && window.subtitleBridge?.chooseVideo) {
      throw new Error("未能取得本地视频路径。大文件不通过网页上传，请用“选择本地视频”按钮重新选择该文件。");
    }
    const response = selectedFilePath
      ? await fetch("/api/extract-audio", {
          method: "POST",
          headers: getTaskHeaders({ "Content-Type": "application/json" }),
          signal: controller.signal,
          body: JSON.stringify({
            filePath: selectedFilePath,
            name: file.name
          })
        })
      : await fetch("/api/extract-audio", {
          method: "POST",
          headers: getTaskHeaders(),
          signal: controller.signal,
          body: createVideoFormData(file)
        });

    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || text.extractFailed);
    }
    if (result.audioWarning) {
      appendTaskLogLine(`⚠ ${result.audioWarning}`);
    }

    taskStatus.textContent = text.extractDone;
    taskDetail.textContent = `${text.recognizeQueued}: ${result.audioFile}`;
    currentJobId = result.jobId;
    currentAudioFile = result.audioFile || null;
    selectedFilePath = "";
    currentStage = "audio-extracted";
    // Web-upload path had no local file path, so duration/resolution were
    // still "--"; now that the server has the file, probe it by jobId.
    if (metaDuration.textContent === "--") {
      fetchMediaInfo({ jobId: currentJobId, size: file?.size || 0, name: file?.name || "" });
    }
    loadRecentJobs();
    stepTranscribe.classList.add("active");
    nextButton.textContent = text.transcribing;
    progressBar.style.width = "78%";
    updateWorkflowChrome();
    endTask(controller);
    await transcribeAudio({ continueLog: true });
  } catch (error) {
    if (isAbortError(error)) {
      taskStatus.textContent = text.cancelled;
      taskDetail.textContent = "\u97f3\u9891\u63d0\u53d6\u5df2\u505c\u6b62";
      nextButton.disabled = false;
      nextButton.textContent = "\u91cd\u8bd5\u97f3\u9891\u63d0\u53d6";
      progressBar.style.width = "0%";
      endTask(controller);
      return;
    }
    taskStatus.textContent = text.extractFailed;
    taskDetail.textContent = error.message;
    nextButton.disabled = false;
    nextButton.textContent = "\u91cd\u8bd5\u97f3\u9891\u63d0\u53d6";
    progressBar.style.width = "45%";
    endTask(controller);
  }
}

function createVideoFormData(file) {
  const formData = new FormData();
  formData.append("video", file, file.name);
  return formData;
}

async function transcribeAudio(options = {}) {
  if (!currentJobId) {
    taskDetail.textContent = "\u8bf7\u5148\u63d0\u53d6\u97f3\u9891";
    return;
  }
  if (options.force && !(await confirmDiscardSubtitleEdits("\u91cd\u65b0\u8bc6\u522b"))) {
    return;
  }

  // FunASR (Chinese) and Cohere Transcribe 2 (CrispASR GGUF) use their own
  // runtimes and models, so neither requires a Whisper model or CUDA.
  const usingFunAsr = activeAsrEngine() === "funasr";
  const usingCohere = isCohereAsrSelectedAndSupported();

  if (!usingFunAsr && !usingCohere && !whisperModelReady()) {
    setWorkflowView("extract", { skipScroll: true });
    taskStatus.textContent = text.transcribeFailed;
    taskDetail.textContent = whisperModelProblem();
    asrModel.focus();
    return;
  }

  if (!usingFunAsr && !usingCohere && !(await validateCudaSelection())) {
    taskStatus.textContent = text.transcribeFailed;
    taskDetail.textContent = "\u5df2\u9009\u62e9 NVIDIA CUDA\uff0c\u4f46\u5f53\u524d\u73af\u5883\u4e0d\u53ef\u7528\u3002\u8bf7\u5207\u6362\u5230 CPU\uff0c\u6216\u5b89\u88c5 CUDA \u540e\u518d\u8bd5\u3002";
    return;
  }

  const gpuProblem = usingCohere && cohereGpuProblem();
  if (gpuProblem) {
    taskStatus.textContent = text.transcribeFailed;
    taskDetail.textContent = gpuProblem;
    return;
  }
  if (!usingFunAsr && !usingCohere && !(await validateDenoiseSelection())) {
    taskStatus.textContent = text.transcribeFailed;
    return;
  }

  const controller = beginTask(currentJobId, { continueLog: Boolean(options.continueLog) });
  // A failed or cancelled attempt does not supersede the previous results.
  resumeAction = (restart) => transcribeAudio({ force: Boolean(restart) });
  nextButton.disabled = true;
  setWorkflowView("transcribe", { skipScroll: true });
  nextButton.textContent = text.transcribing;
  taskStatus.textContent = text.transcribing;
  // The built-in engine is faster-whisper, MLX (Apple Silicon), or Cohere CrispASR.
  taskDetail.textContent = usingCohere
    ? `正在用 Cohere Transcribe 2.0 识别，模型为 ${cohereModelName(getCohereAsrModelInfo())}`
    : usingFunAsr ? "正在准备 FunASR 中文识别模型 Paraformer-zh"
    : `正在用 Whisper ${asrModel.value} 识别，长视频可能需要几分钟`;
  progressBar.style.width = "88%";
  stepTranscribe.classList.add("active");

  try {
    const response = await fetch("/api/transcribe", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      signal: controller.signal,
      body: JSON.stringify({
        jobId: currentJobId,
        // Pass the translation target so the Chinese (FunASR) engine can size
        // cues to the target: short for long languages like English, normal
        // for compact CJK targets.
        asrConfig: recognitionSettings(),
        // Set after the user explicitly chose to continue with the built-in
        // engine despite an inconclusive language detection.
        ...(options.acceptDegraded ? { acceptDegraded: true } : {})
      })
    });

    const result = await response.json();
    if (!response.ok) {
      if (response.status === 409 && result.errorKind === "crisp-asr-missing") {
        endTask(controller);
        const downloaded = await ensureCohereAsrForTranscribe(result);
        if (downloaded) {
          return transcribeAudio(options);
        }
        if (dockDownload) return;
        taskStatus.textContent = text.transcribeFailed;
        taskDetail.textContent = "已取消：Cohere 识别需要先下载引擎和语音模型";
        nextButton.disabled = false;
        nextButton.textContent = "重试语音识别";
        progressBar.style.width = "78%";
        return;
      }
      // Whisper 引擎强绑定 XXL：引擎未安装时服务端返回 409，引导用户下载
      // 并在完成后自动重试识别；用户取消则保持不转录。
      if (response.status === 409 && result.errorKind === "xxl-missing") {
        endTask(controller);
        const downloaded = await ensureXxlEngineForTranscribe();
        if (downloaded) {
          return transcribeAudio(options);
        }
        if (dockDownload) return;
        taskStatus.textContent = text.transcribeFailed;
        taskDetail.textContent = "已取消：Whisper 识别需要先下载 XXL 引擎";
        nextButton.disabled = false;
        nextButton.textContent = "重试语音识别";
        progressBar.style.width = "78%";
        return;
      }
      // 语言检测不确定：句子引擎无法启动。让用户决定是停止（推荐，去指定
      // 源语言）还是明知质量会降级仍用内置引擎继续。Esc/关闭 = 停止（安全）。
      if (response.status === 409 && result.needsLanguageDecision) {
        const probabilityPercent = Math.round((result.languageProbability || 0) * 100);
        const continueAnyway = await showAppConfirm({
          title: "语言检测不确定",
          message:
            `多窗口自动检测置信度过低（${result.detectedLanguage || "未知"} @ ${probabilityPercent}%），` +
            "无法启动句子引擎。若以内置引擎继续，无清晰人声的片段可能出现重复/幻觉字幕，断句与时间轴质量明显下降。",
          detail: "推荐：停止本次识别，在右侧「源语言」中指定语言后重新识别。",
          primaryText: "仍要继续（质量可能差）",
          secondaryText: "停止，去指定语言",
          tone: "danger"
        });
        if (!continueAnyway) {
          taskStatus.textContent = "已停止";
          taskDetail.textContent = "请在右侧「源语言」中指定语言后重新识别。";
          nextButton.disabled = false;
          nextButton.textContent = "重试语音识别";
          progressBar.style.width = "78%";
          asrLanguage?.focus?.();
          return;
        }
        return transcribeAudio({ ...options, acceptDegraded: true });
      }
      throw new Error(result.error || text.transcribeFailed);
    }

    currentStage = "transcribed";
    refreshSpeakerModels();
    currentTranscriptFile = result.transcriptFile;
    editedCorrectedTranscriptFile = null;
    clearTranslationAndExportState();
    taskStatus.textContent = text.transcribeDone;
    taskDetail.textContent = `SRT: ${result.transcriptFile}`;
    // 两种降级文案（XXL CUDA 失败已用 CPU 模式完成 / 已改用内置引擎）都带
    // “重试”入口：清警示后按现有重入逻辑强制重跑当前识别。
    showTaskWarning(result.warning || "", {
      onRetry: result.warning ? () => transcribeAudio({ force: true }) : null
    });
    nextButton.textContent = "\u8fdb\u5165\u667a\u80fd\u7ffb\u8bd1";
    nextButton.disabled = false;
    progressBar.style.width = "100%";
    loadRecentJobs();
    await loadSubtitles(currentTranscriptFile);
    setWorkflowView("translate", { skipScroll: true });
  } catch (error) {
    if (isAbortError(error)) {
      taskStatus.textContent = text.cancelled;
      taskDetail.textContent = "\u8bed\u97f3\u8bc6\u522b\u5df2\u505c\u6b62";
      nextButton.disabled = false;
      nextButton.textContent = "\u91cd\u8bd5\u8bed\u97f3\u8bc6\u522b";
      progressBar.style.width = "78%";
      endTask(controller);
      return;
    }
    taskStatus.textContent = text.transcribeFailed;
    taskDetail.textContent = error.message;
    nextButton.disabled = false;
    nextButton.textContent = "\u91cd\u8bd5\u8bed\u97f3\u8bc6\u522b";
    progressBar.style.width = "78%";
  } finally {
    endTask(controller);
    if (activeAsrEngine() === "funasr") refreshFunRuntime();
  }
}

async function correctTranscriptIfEnabled(controller = activeTaskController, restart = false, modelSettings = correctionSettings(getModelSettings())) {
  if (modelSettings.correctionMode === "off") {
    return;
  }

  if (requiresModelApiKey(modelSettings) && !modelSettings.apiKey && !modelSettings.useSavedApiKey) {
    throw new Error("\u5df2\u542f\u7528 AI \u6821\u6b63\uff0c\u8bf7\u5148\u914d\u7f6e API Key\uff0c\u6216\u5c06\u201c\u8bc6\u522b\u6587\u672c\u6821\u6b63\u201d\u6539\u4e3a\u5173\u95ed");
  }

  const offline = isLocalModelProvider(modelSettings.provider);
  taskStatus.textContent = offline ? "正在离线整理字幕" : "正在 AI 校正";
  taskDetail.textContent = offline ? "核对说话人边界和显示时间，保留识别稿。" : "使用 " + modelSettings.model + " 整理断句并校正原文。";
  try {
    const response = await fetch("/api/correct-transcript", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      signal: controller.signal,
      body: JSON.stringify({
        jobId: currentJobId,
        file: currentTranscriptFile,
        llmConfig: modelSettings,
        mode: modelSettings.correctionMode,
        restart: Boolean(restart)
      })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u6821\u6b63\u5931\u8d25");
    }
    currentTranscriptFile = result.correctedTranscriptFile;
    if (restart) {
      currentStage = "transcribed";
      clearTranslationAndExportState();
      loadRecentJobs();
    }
    await loadSubtitles(currentTranscriptFile);
    taskStatus.textContent = offline ? "离线整理完成" : result.warning ? "断句已整理" : "校正完成";
    taskDetail.textContent = result.warning
      ? `Corrected SRT: ${result.correctedTranscriptFile} / AI \u6821\u6b63\u5df2\u4fdd\u5b58 ${result.correctedCount || 0} \u6761\uff0c\u5269\u4f59 ${result.pendingCount || 0} \u6761\u53ef\u4ece\u4e2d\u65ad\u5904\u7ee7\u7eed`
      : `Corrected SRT: ${result.correctedTranscriptFile}`;
    if (result.warning) {
      const detail = result.canResumeCorrection
        ? `\u5df2\u4fdd\u7559\u5e76\u663e\u793a\u5b8c\u6210\u6821\u6b63\u7684 ${result.correctedCount || 0} \u6761\uff1b\u5269\u4f59 ${result.pendingCount || 0} \u6761\u4e0b\u6b21\u4f1a\u4ece\u4e2d\u65ad\u5904\u7ee7\u7eed\u3002`
        : "";
      const proceed = await showAppConfirm({
        title: "AI \u6821\u6b63\u672a\u5168\u90e8\u5b8c\u6210",
        message: `\u672c\u5730\u65ad\u53e5\u5df2\u6574\u7406\uff0c\u4f46 AI \u6587\u672c\u6821\u6b63\u9047\u5230\u95ee\u9898\uff1a${result.warning}`,
        detail,
        primaryText: "\u4f7f\u7528\u5f53\u524d\u7ed3\u679c\u7ffb\u8bd1",
        secondaryText: "\u6682\u505c\u5728\u6b64\u5904",
        tone: "warning"
      });
      if (!proceed) {
        const cancelError = new Error(result.warning);
        cancelError.correctionCancelledByUser = true;
        throw cancelError;
      }
    }
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    if (error?.correctionCancelledByUser) {
      throw error;
    }
    taskStatus.textContent = text.transcribeDone;
    const message = formatFetchError(error);
    taskDetail.textContent = `SRT: ${currentTranscriptFile} / AI \u6821\u6b63\u5931\u8d25\uff1a${message}`;
    throw new Error(message);
  }
}

async function translateSubtitles(options = {}) {
  if (!currentTranscriptFile) {
    taskDetail.textContent = "\u8bf7\u5148\u5b8c\u6210\u8bed\u97f3\u8bc6\u522b";
    return;
  }
  // Re-translating replaces the translated table (saved or not).
  if (currentStage !== "transcribed" && !(await confirmDiscardSubtitleEdits("\u91cd\u65b0\u7ffb\u8bd1"))) {
    return;
  }
  // First translation: unsaved source edits go into the transcript first.
  if (currentStage === "transcribed" && !(await ensureSubtitleEditsSaved())) {
    return;
  }

  const modelSettings = getModelSettings();
  const configProblem = getModelConfigProblem(modelSettings);
  if (configProblem) {
    setWorkflowView("translate", { skipScroll: true });
    taskStatus.textContent = text.translateFailed;
    taskDetail.textContent = configProblem;
    updateLlmConfigAlert(configProblem);
    if (isLocalModelProvider(modelSettings.provider)) {
      downloadLocalLlmButton?.focus();
    } else {
      (modelSettings.model ? llmApiKey : llmModel).focus();
    }
    return;
  }

  const local = isLocalModelProvider(modelSettings.provider);
  const correction = correctionSettings(modelSettings);
  const independent = correction !== modelSettings && correction.correctionMode !== "off";
  const offerCorrection = options.force && !isLocalModelProvider(correction.provider) && correction.correctionMode !== "off";
  if (independent && !options.skipCorrection && !options.force && !await validateCorrectionProfile(correction)) return;
  const resume = options.resuming === true;
  const confirmed = await showAppConfirm({
    freshTranslation: resume ? undefined : Boolean(options.force || options.restart || ignoreTranslationMemory.checked),
    title: options.force ? "重新翻译" : "开始智能翻译",
    message: independent && !options.skipCorrection ? correctionDisclosure(correction, local, options.force)
      : local ? "本地模型会在本机翻译字幕，字幕内容不会上传。"
      : "字幕文本将发送给当前配置的翻译服务。",
    detail: !options.force ? "" : offerCorrection
      ? "仅重译会保留当前转写原文。重新校正会从识别稿开始，可能覆盖手动修改的校正稿。两种操作都会更新译文。"
      : "本次直接使用已保存的转写原文重译。" + (local ? "本地翻译模型不做 AI 校正。" : "识别文本校正已关闭。"),
    primaryText: options.force ? "仅重译原文" : "开始翻译",
    alternateText: offerCorrection ? "重新校正并翻译" : "",
    alternateValue: "recorrect",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) return;
  const fresh = resume ? options.fresh : confirmFreshTranslation.checked;
  ignoreTranslationMemory.checked = false;
  if (options.force) {
    const recorrect = offerCorrection && confirmed === "recorrect";
    if (recorrect && independent && !await validateCorrectionProfile(correction)) return;
    options = { ...options, skipCorrection: !recorrect, restart: recorrect };
  }

  const controller = beginTask(currentJobId);
  // A resumed translation-only run must still use the selected transcript.
  // Only the original force action or an explicit restart resets progress.
  resumeAction = (restart) => translateSubtitles({ restart: Boolean(restart), skipCorrection: options.skipCorrection, fresh, resuming: !restart });
  if (options.force || options.restart) {
    currentExportFile = null;
    currentStyledSubtitleFile = null;
    renderResultFiles();
  }
  nextButton.disabled = true;
  setWorkflowView("translate", { skipScroll: true });
  nextButton.textContent = text.translating;
  taskStatus.textContent = text.translating;
  lastLlmConfigError = "";
  updateLlmConfigAlert();
  taskDetail.textContent = options.skipCorrection || modelSettings.correctionMode === "off"
    ? "\u6b63\u5728\u5206\u6279\u7ffb\u8bd1\u5b57\u5e55"
    : "\u5148\u8fdb\u884c AI \u6821\u6b63\uff0c\u7136\u540e\u5206\u6279\u7ffb\u8bd1\u5b57\u5e55";
  stepTranscribe.classList.add("active");
  // Start low: real progress arrives via the status poll, which raises the
  // bar monotonically — no more fake jump straight to 100%.
  progressBar.style.width = "10%";

  try {
    const keepHandEditedCorrection = !options.restart &&
      Boolean(editedCorrectedTranscriptFile) && editedCorrectedTranscriptFile === currentTranscriptFile;
    if (keepHandEditedCorrection && !options.skipCorrection) {
      appendTaskLogLine("\u6821\u6b63\u540e\u7684\u539f\u6587\u5df2\u624b\u52a8\u4fee\u6539\uff0c\u672c\u6b21\u8df3\u8fc7 AI \u6821\u6b63\uff0c\u76f4\u63a5\u7ffb\u8bd1\u4fee\u6539\u540e\u7684\u5b57\u5e55");
    }
    if (!options.skipCorrection && !keepHandEditedCorrection) {
      editedCorrectedTranscriptFile = null;
      try {
        await correctTranscriptIfEnabled(controller, options.restart, correction);
        await loadSubtitles(currentTranscriptFile);
        taskStatus.textContent = text.translating;
        taskDetail.textContent = "\u6821\u6b63\u5b8c\u6210\uff0c\u6b63\u5728\u5206\u6279\u7ffb\u8bd1\u5b57\u5e55";
      } catch (error) {
        if (isAbortError(error)) {
          throw error;
        }
        if (error?.correctionCancelledByUser) {
          taskStatus.textContent = "AI \u6821\u6b63\u5df2\u6682\u505c";
          taskDetail.textContent = "\u5df2\u4fdd\u7559\u5b8c\u6210\u6821\u6b63\u7684\u5b57\u5e55\u3002\u70b9\u51fb\u91cd\u8bd5\u65f6\u4f1a\u4ece\u672a\u5b8c\u6210\u5904\u7ee7\u7eed\uff0c\u6216\u5173\u95ed AI \u6821\u6b63\u540e\u76f4\u63a5\u7ffb\u8bd1\u3002";
          nextButton.textContent = "\u91cd\u8bd5\u6821\u6b63\u5e76\u7ffb\u8bd1";
          nextButton.disabled = false;
          return;
        }
        const proceed = await showAppConfirm({
          title: "AI \u6821\u6b63\u5931\u8d25",
          message: `AI \u6821\u6b63\u5931\u8d25\uff1a${formatFetchError(error)}`,
          detail: "\u53ef\u4ee5\u8df3\u8fc7\u6821\u6b63\u76f4\u63a5\u7ffb\u8bd1\uff0c\u4e5f\u53ef\u4ee5\u505c\u7559\u5728\u5f53\u524d\u9875\uff0c\u8c03\u6574\u6a21\u578b\u6216 API \u540e\u91cd\u8bd5\u3002",
          primaryText: "\u8df3\u8fc7\u5e76\u7ffb\u8bd1",
          secondaryText: "\u6682\u505c\u91cd\u8bd5",
          tone: "danger"
        });
        if (!proceed) {
          taskStatus.textContent = "AI \u6821\u6b63\u5931\u8d25";
          taskDetail.textContent = "\u5df2\u6682\u505c\u7ffb\u8bd1\u3002\u8bf7\u68c0\u67e5\u6a21\u578b\u914d\u7f6e\u540e\u70b9\u51fb\u91cd\u8bd5\uff0c\u6216\u5c06\u201c\u8bc6\u522b\u6587\u672c\u6821\u6b63\u201d\u6539\u4e3a\u5173\u95ed\u540e\u76f4\u63a5\u7ffb\u8bd1\u3002";
          nextButton.textContent = "\u91cd\u8bd5\u6821\u6b63\u5e76\u7ffb\u8bd1";
          nextButton.disabled = false;
          return;
        }
        taskStatus.textContent = text.translating;
        taskDetail.textContent = "\u5df2\u8df3\u8fc7 AI \u6821\u6b63\uff0c\u6b63\u5728\u4f7f\u7528\u5f53\u524d\u5b57\u5e55\u76f4\u63a5\u7ffb\u8bd1";
      }
    }

    const response = await fetch("/api/translate", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      signal: controller.signal,
      body: JSON.stringify({
        jobId: currentJobId,
        file: currentTranscriptFile,
        targetLanguage: targetLanguage.value || "zh-CN",
        llmConfig: modelSettings,
        subtitleStyle: getSubtitleStyleSettings(),
        ignoreTranslationMemory: fresh,
        resumeFresh: fresh && resume,
        restart: Boolean(options.restart || options.force)
      })
    });

    const result = await response.json();
    if (!response.ok) {
      const partialNote = result.partialCount ? `\uff08\u5df2\u4fdd\u5b58 ${result.partialCount} \u6761\u7ffb\u8bd1\u8fdb\u5ea6\uff09` : "";
      const requestError = new Error(`${result.error || text.translateFailed}${partialNote}`);
      requestError.errorKind = result.errorKind || "runtime";
      requestError.partialCount = result.partialCount || 0;
      throw requestError;
    }

    currentStage = "translated";
    currentExportFile = null;
    currentTranslatedFile = result.translatedFile;
    currentBilingualFile = result.bilingualFile;
    currentTranslatedAssFile = result.translatedAssFile;
    currentBilingualAssFile = result.bilingualAssFile;
    currentTranslatedVttFile = result.translatedVttFile;
    currentBilingualVttFile = result.bilingualVttFile;
    currentStyledSubtitleFile = getSelectedSubtitleFile();
    taskStatus.textContent = text.translateDone;
    showTaskWarning(result.warning || "");
    taskDetail.textContent = `ASS: ${currentStyledSubtitleFile}`;
    nextButton.textContent = "\u8fdb\u5165\u538b\u5236\u5bfc\u51fa";
    nextButton.disabled = false;
    renderSubtitles(result.segments, result.count);
    renderResultFiles();
    loadRecentJobs();
    setWorkflowView("translate", { skipScroll: true });
  } catch (error) {
    if (isAbortError(error)) {
      taskStatus.textContent = text.cancelled;
      taskDetail.textContent = "\u667a\u80fd\u7ffb\u8bd1\u5df2\u505c\u6b62";
      nextButton.disabled = false;
      nextButton.textContent = "\u91cd\u8bd5\u667a\u80fd\u7ffb\u8bd1";
      endTask(controller);
      return;
    }
    taskStatus.textContent = text.translateFailed;
    const message = formatFetchError(error);
    if (error.errorKind === "config") {
      lastLlmConfigError = message;
      updateLlmConfigAlert();
    } else {
      lastLlmConfigError = "";
      updateLlmConfigAlert();
    }
    taskDetail.textContent = `${message}\u3002\u5df2\u4fdd\u5b58\u5df2\u5b8c\u6210\u8fdb\u5ea6\uff0c\u91cd\u8bd5\u5c06\u4ece\u672a\u5b8c\u6210\u5904\u7ee7\u7eed\u3002`;
    nextButton.disabled = false;
    nextButton.textContent = "\u91cd\u8bd5\u667a\u80fd\u7ffb\u8bd1";
  } finally {
    endTask(controller);
  }
}

async function exportVideo() {
  if (!(await ensureSubtitleEditsSaved())) {
    return;
  }
  if (needsFfmpegSetup()) return;
  if (!currentStyledSubtitleFile && !currentBilingualFile) {
    taskDetail.textContent = "\u8bf7\u5148\u5b8c\u6210\u5b57\u5e55\u7ffb\u8bd1";
    return;
  }

  const preflight = await runExportPreflight();
  if (!preflight.ok) {
    taskStatus.textContent = text.exportFailed;
    taskDetail.textContent = "\u5bfc\u51fa\u6761\u4ef6\u672a\u5c31\u7eea\uff0c\u8bf7\u5148\u5904\u7406\u68c0\u67e5\u6e05\u5355\u91cc\u7684\u95ee\u9898";
    return;
  }

  const controller = beginTask(currentJobId);
  nextButton.disabled = true;
  setWorkflowView("export", { skipScroll: true });
  nextButton.textContent = text.exporting;
  taskStatus.textContent = text.exporting;
  taskDetail.textContent = "\u6b63\u5728\u7528 FFmpeg \u5c06\u5b57\u5e55\u538b\u5236\u5230\u89c6\u9891";
  stepExport.classList.add("active");

  try {
    const response = await fetch("/api/export", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      signal: controller.signal,
      body: JSON.stringify({
        jobId: currentJobId,
        subtitleFile: getSelectedSubtitleFile(),
        crf: Number(exportCrf.value || 23),
        preset: exportPreset.value || "veryfast",
        outputDir: exportOutputDir.value.trim(),
        subtitleStyle: getSubtitleStyleSettings()
      })
    });

    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || text.exportFailed);
    }

    currentStage = "exported";
    currentExportFile = result.outputFile;
    taskStatus.textContent = text.exportDone;
    taskDetail.textContent = `MP4: ${result.outputFile}${result.encoder ? ` / ${result.encoder}` : ""}`;
    nextButton.textContent = "\u91cd\u65b0\u538b\u5236\u5bfc\u51fa";
    nextButton.disabled = false;
    progressBar.style.width = "100%";
    renderResultFiles();
    loadRecentJobs();
    setWorkflowView("export", { skipScroll: true });
    if (cleanupAfterExport.checked) {
      await cleanupCurrentJobTempFiles();
    }
  } catch (error) {
    if (isAbortError(error)) {
      taskStatus.textContent = text.cancelled;
      taskDetail.textContent = "\u538b\u5236\u5bfc\u51fa\u5df2\u505c\u6b62";
      nextButton.disabled = false;
      nextButton.textContent = "\u91cd\u8bd5\u538b\u5236\u5bfc\u51fa";
      endTask(controller);
      return;
    }
    taskStatus.textContent = text.exportFailed;
    taskDetail.textContent = formatFetchError(error);
    nextButton.disabled = false;
    nextButton.textContent = "\u91cd\u8bd5\u538b\u5236\u5bfc\u51fa";
  } finally {
    endTask(controller);
  }
}

function resetSubtitleFilters() {
  subtitleSearchQuery = "";
  subtitleSpeakerFilter = "all";
  if (subtitleSearchInput) {
    subtitleSearchInput.value = "";
  }
  subtitleSearchClear?.classList.add("hidden");
  if (subtitleFilterMeta) subtitleFilterMeta.textContent = "";
}

function clearSubtitleTable() {
  stopStudioPreviewAudio();
  resetSubtitleFilters();
  ++subtitleLoadSequence;
  resetSubtitleVirtualScroll();
  currentSubtitleSegments = [];
  selectedSubtitleIndex = -1;
  subtitleRows.innerHTML = "";
  subtitleCount.textContent = "";
  saveSubtitlesButton.classList.add("hidden");
  setSubtitleEditsDirty(false);
  renderSubtitleSpeakerFilters();
  updateLiveSubtitlePreviews();
}

async function loadSubtitles(transcriptFile, pendingRows = []) {
  const request = ++subtitleLoadSequence;
  const jobId = currentJobId;
  const revision = subtitleEditRevision;
  const isCurrent = () => request === subtitleLoadSequence && revision === subtitleEditRevision &&
    jobId === currentJobId && transcriptFile === currentTranscriptFile;
  let result;
  try {
    const response = await fetch(`/api/subtitles?file=${encodeURIComponent(transcriptFile)}`);
    result = await response.json();
    if (!response.ok || !Array.isArray(result.segments)) {
      throw new Error(result.error || "读取字幕失败");
    }
  } catch (error) {
    if (!isCurrent()) return false;
    throw error;
  }
  if (!isCurrent()) return false;
  subtitleTitle.textContent = "\u8bc6\u522b\u7ed3\u679c";
  subtitleDownloadUserPicked = false;
  renderSubtitles(result.segments, result.count, pendingRows);
  return true;
}

function renderSubtitles(segments, count, pendingRows = []) {
  stopStudioPreviewAudio();
  ++subtitleLoadSequence;
  setSubtitleEditsDirty(false);
  subtitlePanel.classList.toggle("hidden", !["transcribe", "translate"].includes(activeWorkflowStep));
  saveSubtitlesButton.classList.remove("hidden");
  subtitleCount.textContent = `${count} \u6761`;
  subtitleRows.innerHTML = "";
  const pending = new Set(pendingRows);
  currentSubtitleSegments = segments.map((segment, index) => {
    const rawSpeaker = segment.speaker;
    const parsedSpeaker = rawSpeaker !== undefined && rawSpeaker !== null && rawSpeaker !== "" ? Number(rawSpeaker) : NaN;
    return {
      id: segment.id || index + 1,
      start: segment.start || "",
      end: segment.end || "",
      sourceText: segment.sourceText || "",
      translatedText: segment.translatedText || "",
      sourceReview: String(segment.sourceReview || ""),
      translationReview: String(segment.translationReview || ""),
      speaker: Number.isInteger(parsedSpeaker) && parsedSpeaker >= 0 ? parsedSpeaker : null,
      lowConfidence: Boolean(segment.lowConfidence),
      music: Boolean(segment.music),
      originalSourceText: segment.sourceText || "",
      hadTranslation: Boolean((segment.translatedText || "").trim()),
      needsTranslation: pending.has(index + 1)
    };
  });

  const lowConfidenceCount = currentSubtitleSegments.filter((segment) => segment.lowConfidence).length;
  if (lowConfidenceCount > 0) {
    subtitleCount.textContent = `${count} 条 · ${lowConfidenceCount} 条低置信`;
  }

  resetSubtitleFilters();
  selectedSubtitleIndex = currentSubtitleSegments.length ? 0 : -1;
  renderSubtitleSpeakerFilters();
  renderSubtitleTableFromCurrentSegments();
  updateSubtitleDownloadUI();
}

// ---------------------------------------------------------------------------
// Virtualized subtitle rows: past SUBTITLE_VIRTUAL_THRESHOLD segments only
// the visible window (plus overscan) is rendered; spacer rows keep the
// scrollbar height honest. Below the threshold renderSubtitles() renders
// every row directly.
// ---------------------------------------------------------------------------
const SUBTITLE_VIRTUAL_THRESHOLD = 400;
const SUBTITLE_VIRTUAL_OVERSCAN = 50;
const SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT = 37;
const SUBTITLE_VIRTUAL_FALLBACK_VIEWPORT = 800;
// Extra height per wrapped text line: 12px font at line-height 1.35.
const SUBTITLE_VIRTUAL_LINE_HEIGHT = 16;

const subtitleVirtual = {
  indices: null,
  active: false,
  rowHeight: 0,
  start: 0,
  end: 0,
  listening: false,
  scheduled: false,
  spacersStale: false,
  wrapWidth: 0,
  charsPerLine: 0
};

function subtitleViewLength() {
  return subtitleVirtual.indices?.length ?? currentSubtitleSegments.length;
}

function subtitleSourceIndex(index) {
  return subtitleVirtual.indices ? subtitleVirtual.indices[index] : index;
}

function resetSubtitleVirtualScroll() {
  subtitleVirtual.indices = null;
  subtitleVirtual.active = false;
  subtitleVirtual.rowHeight = 0;
  subtitleVirtual.start = 0;
  subtitleVirtual.end = 0;
  subtitleVirtual.spacersStale = false;
}

function subtitleRowHeight() {
  return subtitleVirtual.rowHeight || SUBTITLE_VIRTUAL_FALLBACK_ROW_HEIGHT;
}

// Rows wrap (white-space: pre-wrap) inside the two editable columns, so row
// heights vary with text length. Each segment caches its measured height in
// _h once rendered; unmeasured rows are estimated from text length so spacer
// heights stay close to the real thing (no scroll jumps, bottom reachable).
function subtitleEstimatedCharsPerLine() {
  const wrapWidth = (subtitleTableWrap && subtitleTableWrap.clientWidth) || 0;
  // Columns 1-3 are fixed at 88px; the two text columns split the rest, minus
  // td padding (18px) and editable-cell padding (10px). 12px font, CJK ~1em.
  const cellWidth = wrapWidth > 300 ? (wrapWidth - 3 * 88) / 2 - 28 : 232;
  return Math.max(8, Math.floor(cellWidth / 12));
}

function estimateWrappedLineCount(text, charsPerLine) {
  const value = String(text || "");
  if (!value) {
    return 1;
  }
  let lines = 0;
  for (const part of value.split("\n")) {
    let units = 0;
    for (const char of part) {
      units += char.charCodeAt(0) > 255 ? 1 : 0.55;
    }
    lines += Math.max(1, Math.ceil(units / charsPerLine));
  }
  return lines;
}

function estimateSubtitleRowHeight(segment) {
  const charsPerLine = subtitleVirtual.charsPerLine || subtitleEstimatedCharsPerLine();
  const source = segment.sourceText || "";
  const translated = segment.translatedText || "";
  const key =
    source.length + "x" + translated.length +
    "n" + source.split("\n").length + "," + translated.split("\n").length +
    "@" + charsPerLine;
  if (segment._estKey === key && segment._est > 0) {
    return segment._est;
  }
  const lines = Math.max(
    estimateWrappedLineCount(source, charsPerLine),
    estimateWrappedLineCount(translated, charsPerLine)
  );
  const height = subtitleRowHeight() + (lines - 1) * SUBTITLE_VIRTUAL_LINE_HEIGHT;
  segment._estKey = key;
  segment._est = height;
  return height;
}

function subtitleSegmentHeight(index) {
  const segment = currentSubtitleSegments[subtitleSourceIndex(index)];
  if (!segment) {
    return subtitleRowHeight();
  }
  return segment._h > 0 ? segment._h : estimateSubtitleRowHeight(segment);
}

function subtitleHeightSum(from, to) {
  let total = 0;
  for (let index = from; index < to; index += 1) {
    total += subtitleSegmentHeight(index);
  }
  return total;
}

// Locate the rows covering [scrollOffset, scrollOffset + viewportHeight) by
// accumulating per-row heights (measured where known, estimated otherwise).
function subtitleVisibleRange(scrollOffset, viewportHeight) {
  const total = subtitleViewLength();
  let acc = 0;
  let first = 0;
  while (first < total - 1 && acc + subtitleSegmentHeight(first) <= scrollOffset) {
    acc += subtitleSegmentHeight(first);
    first += 1;
  }
  const bottom = scrollOffset + viewportHeight;
  let last = first;
  while (last < total && acc < bottom) {
    acc += subtitleSegmentHeight(last);
    last += 1;
  }
  return [first, Math.max(last, first + 1)];
}

function initialSubtitleWindowSize() {
  const viewport = (subtitleTableWrap && subtitleTableWrap.clientHeight) || SUBTITLE_VIRTUAL_FALLBACK_VIEWPORT;
  return Math.ceil(viewport / subtitleRowHeight()) + SUBTITLE_VIRTUAL_OVERSCAN;
}

function ensureSubtitleVirtualScrollListener() {
  if (subtitleVirtual.listening || !subtitleTableWrap) {
    return;
  }
  subtitleVirtual.listening = true;
  subtitleTableWrap.addEventListener("scroll", () => {
    if (!subtitleVirtual.active || subtitleVirtual.scheduled) {
      return;
    }
    subtitleVirtual.scheduled = true;
    requestAnimationFrame(() => {
      subtitleVirtual.scheduled = false;
      if (subtitleVirtual.active) {
        syncSubtitleWindow();
      }
    });
  });
  window.addEventListener("resize", () => {
    if (!subtitleVirtual.active) {
      return;
    }
    // A width change re-wraps every row: cached heights and line estimates
    // are stale, so drop them and rebuild the spacers on the next sync.
    const width = subtitleTableWrap ? subtitleTableWrap.clientWidth : 0;
    if (width && width !== subtitleVirtual.wrapWidth) {
      subtitleVirtual.wrapWidth = width;
      for (const segment of currentSubtitleSegments) {
        delete segment._h;
        delete segment._est;
        delete segment._estKey;
      }
      subtitleVirtual.spacersStale = true;
    }
    syncSubtitleWindow();
  });
  // A finished edit releases the rebuild lock taken while the cell had focus.
  // Defer one frame: focus may have moved to another cell in the same table
  // (focusout fires before focusin), and rebuilding rows now would drop it.
  subtitleRows.addEventListener("focusout", () => {
    if (!subtitleVirtual.active) {
      return;
    }
    requestAnimationFrame(() => {
      if (!subtitleVirtual.active) {
        return;
      }
      const activeElement = document.activeElement;
      if (activeElement && activeElement.isContentEditable && subtitleRows.contains(activeElement)) {
        return;
      }
      syncSubtitleWindow();
    });
  });
}

function syncSubtitleWindow() {
  if (!subtitleVirtual.active || !subtitleTableWrap) {
    return;
  }
  const total = subtitleViewLength();
  if (total <= SUBTITLE_VIRTUAL_THRESHOLD) {
    return;
  }
  subtitleVirtual.charsPerLine = subtitleEstimatedCharsPerLine();
  const bodyTop =
    subtitleRows.getBoundingClientRect().top - subtitleTableWrap.getBoundingClientRect().top + subtitleTableWrap.scrollTop;
  const [firstVisible, lastVisible] = subtitleVisibleRange(
    Math.max(0, subtitleTableWrap.scrollTop - bodyTop),
    subtitleTableWrap.clientHeight
  );
  const start = Math.min(Math.max(0, firstVisible - SUBTITLE_VIRTUAL_OVERSCAN), Math.max(0, total - 1));
  const end = Math.min(total, Math.max(lastVisible + SUBTITLE_VIRTUAL_OVERSCAN, start + 1));
  // Rebuilding rows would drop the focused editor mid-keystroke, so defer
  // while a cell is being edited; the focusout listener re-syncs after.
  const activeElement = document.activeElement;
  if (activeElement && activeElement.isContentEditable && subtitleRows.contains(activeElement)) {
    return;
  }
  if (start === subtitleVirtual.start && end === subtitleVirtual.end && !subtitleVirtual.spacersStale) {
    return;
  }
  subtitleVirtual.spacersStale = false;
  renderSubtitleWindow(start, end);
}

function renderSubtitleWindow(start, end) {
  const total = subtitleViewLength();
  subtitleVirtual.start = start;
  subtitleVirtual.end = end;
  subtitleVirtual.charsPerLine = subtitleEstimatedCharsPerLine();
  const width = subtitleTableWrap ? subtitleTableWrap.clientWidth : 0;
  if (width) {
    subtitleVirtual.wrapWidth = width;
  }
  const fragment = document.createDocumentFragment();
  if (start > 0) {
    fragment.append(createSubtitleSpacer(subtitleHeightSum(0, start)));
  }
  for (let index = start; index < end; index += 1) {
    const sourceIndex = subtitleSourceIndex(index);
    fragment.append(buildSubtitleRow(currentSubtitleSegments[sourceIndex], sourceIndex));
  }
  if (end < total) {
    fragment.append(createSubtitleSpacer(subtitleHeightSum(end, total)));
  }
  subtitleRows.innerHTML = "";
  subtitleRows.append(fragment);
  measureSubtitleWindowRows(start);
}

// Write rendered rows' real heights back to the per-segment cache so later
// spacer math uses measured values; the smallest measured height doubles as
// the single-line baseline for estimates. Hidden panel => zero heights => skip.
function measureSubtitleWindowRows(start) {
  const rows = subtitleRows.querySelectorAll("tr:not(.virtual-spacer)");
  rows.forEach((row, offset) => {
    const height = row.offsetHeight;
    if (height <= 0) {
      return;
    }
    const segment = currentSubtitleSegments[subtitleSourceIndex(start + offset)];
    if (segment) {
      segment._h = height;
    }
    if (!subtitleVirtual.rowHeight || height < subtitleVirtual.rowHeight) {
      subtitleVirtual.rowHeight = height;
    }
  });
}

// Editing can grow or shrink a row; refresh its cached height and flag the
// spacers so the next sync rebuilds them even when the window does not move.
function cacheSubtitleRowHeight(index, row) {
  if (!subtitleVirtual.active || !row) {
    return;
  }
  const height = row.offsetHeight;
  const segment = currentSubtitleSegments[index];
  if (segment && height > 0) {
    segment._h = height;
    subtitleVirtual.spacersStale = true;
  }
}

function createSubtitleSpacer(height) {
  const row = document.createElement("tr");
  row.className = "virtual-spacer";
  row.setAttribute("aria-hidden", "true");
  const cell = document.createElement("td");
  cell.colSpan = 5;
  cell.style.height = `${Math.max(0, Math.round(height))}px`;
  row.append(cell);
  return row;
}

function buildSubtitleRow(segment, index) {
  const row = document.createElement("tr");
  row.dataset.cueIndex = String(index);
  if (index === selectedSubtitleIndex) {
    row.classList.add("is-selected");
  }
  const speakerHex = getSpeakerHexColor(segment.speaker);
  if (speakerHex) {
    row.dataset.speakerColor = speakerHex;
    row.style.setProperty("--row-speaker-color", speakerHex);
  }
  if (segment.lowConfidence) {
    row.classList.add("is-low-confidence");
    row.title = "\u8bc6\u522b\u7f6e\u4fe1\u5ea6\u4f4e\uff0c\u5efa\u8bae\u6821\u5bf9";
  }
  if (segment.needsTranslation || ((segment.sourceText || "") !== (segment.originalSourceText || "") && (segment.translatedText || "").trim())) {
    row.classList.add("is-source-edited");
  }
  row.addEventListener("click", () => {
    selectSubtitleCue(index, row);
  });
  const sourceCell = createEditableCell(segment.sourceText || "", "\u539f\u6587", (value) => {
    currentSubtitleSegments[index].sourceText = value;
    if (segment.sourceReview && value) {
      segment.sourceReview = "";
      sourceCell.classList.remove("needs-review");
      sourceCell.title = "";
      renderSubtitleSpeakerFilters();
    }
    cacheSubtitleRowHeight(index, row);
    row.classList.toggle(
      "is-source-edited",
      segment.needsTranslation || (value !== (segment.originalSourceText || "") && Boolean((segment.translatedText || "").trim()))
    );
    if (selectedSubtitleIndex === index) {
      updateLiveSubtitlePreviews();
    }
  });
  if (segment.sourceReview) {
    sourceCell.classList.add("needs-review");
    sourceCell.title = "原文待复核 · " + segment.sourceReview;
  }
  if (segment.music) {
    const badge = document.createElement("span");
    badge.className = "music-badge";
    badge.textContent = "\uD83C\uDFB5";
    badge.title = "\u97f3\u4e50\u7247\u6bb5";
    sourceCell.prepend(badge);
  }
  const translatedCell = createEditableCell(segment.translatedText || "", "\u5f85\u7ffb\u8bd1", (value) => {
    currentSubtitleSegments[index].translatedText = value;
    if (segment.translationReview && value) {
      segment.translationReview = "";
      translatedCell.classList.remove("needs-review");
      translatedCell.title = "";
      renderSubtitleSpeakerFilters();
    }
    cacheSubtitleRowHeight(index, row);
    if (selectedSubtitleIndex === index) {
      updateLiveSubtitlePreviews();
    }
  });
  if (segment.translationReview) {
    translatedCell.classList.add("needs-review");
    translatedCell.title = "待复核 · " + segment.translationReview;
  }
  sourceCell.addEventListener("focusin", () => selectSubtitleCue(index, row));
  translatedCell.addEventListener("focusin", () => selectSubtitleCue(index, row));
  row.append(
    createCell(segment.id || ""),
    createCell(segment.start),
    createCell(segment.end),
    sourceCell,
    translatedCell
  );
  return row;
}

// Re-render what the server actually persisted after a partial save: prefer
// the JSON it just wrote, falling back to the transcript reload when absent.
async function reloadSavedSubtitleSegments(result) {
  const rows = currentSubtitleSegments;
  const revision = subtitleEditRevision;
  const isCurrent = () => rows === currentSubtitleSegments && revision === subtitleEditRevision;
  if (result.jsonFile) {
    try {
      const response = await fetch("/" + String(result.jsonFile).replaceAll("\\", "/"));
      const segments = await response.json();
      if (!isCurrent()) return;
      if (Array.isArray(segments)) {
        renderSubtitles(segments, segments.length);
        return;
      }
    } catch {
      // Fall through to the transcript reload.
    }
  }
  if (isCurrent() && currentTranscriptFile) {
    try {
      await loadSubtitles(currentTranscriptFile);
    } catch {
      // Keep the current view when even the reload fails.
    }
  }
}

// Unsaved subtitle-table edits. Every path that replaces the table or uses
// the saved files first calls ensureSubtitleEditsSaved() (auto-save), and the
// deliberate redo actions (re-recognize, re-translate) confirm before
// discarding. Edits used to vanish silently on burn-in (it uses the saved
// files), batch file switching, opening another job or importing a video.
let subtitleEditsDirty = false;
let subtitleEditRevision = 0;
let subtitleSaveInFlight = null;
// A corrected (.corrected/.semantic) transcript the user edited by hand.
// Re-running correction would start again from the raw recognition and
// overwrite those edits, so the next translation of it skips correction
// (an explicit restart still redoes everything).
let editedCorrectedTranscriptFile = null;

// Writes the table's source text back into the transcript the translation
// step reads. Only valid while the table shows that transcript (nothing
// translated yet). Throws on failure.
async function saveTranscriptEdits() {
  const file = currentTranscriptFile;
  const response = await fetch("/api/save-transcript", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      jobId: currentJobId,
      file: currentTranscriptFile,
      segments: currentSubtitleSegments.map(({ start, end, sourceText }) => ({ start, end, sourceText }))
    })
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || "\u5199\u56de\u8f6c\u5199\u5931\u8d25");
  }
  if (file !== currentTranscriptFile) return result;
  if (result.changed > 0 && result.derived) {
    editedCorrectedTranscriptFile = file;
  }
  if (result.convertedToSentenceMode) {
    appendTaskLogLine("\u539f\u6587\u5df2\u624b\u52a8\u4fee\u6539\uff0c\u8be5\u8f6c\u5199\u6539\u4e3a\u6309\u53e5\u5b50\u5904\u7406\uff08\u4e0d\u518d\u6309\u8bcd\u91cd\u65b0\u65ad\u53e5\uff09");
  }
  return result;
}

function setSubtitleEditsDirty(dirty) {
  if (dirty) ++subtitleEditRevision;
  subtitleEditsDirty = Boolean(dirty);
  saveSubtitlesButton.classList.toggle("is-dirty", subtitleEditsDirty);
  saveSubtitlesButton.title = subtitleEditsDirty ? "\u6709\u672a\u4fdd\u5b58\u7684\u4fee\u6539" : "";
}

async function ensureSubtitleEditsSaved() {
  // More input can arrive during a write. Do not let a file switch, export
  // or translation consume the previous revision or launch a parallel write.
  while (subtitleEditsDirty || subtitleSaveInFlight) {
    if (!currentSubtitleSegments.length) return !subtitleEditsDirty;
    if (!(await saveSubtitleEdits({ auto: true }))) {
      taskDetail.textContent = "字幕修改未能自动保存，已取消本次操作。" + taskDetail.textContent;
      return false;
    }
  }
  return true;
}

async function confirmDiscardSubtitleEdits(actionLabel) {
  if (!subtitleEditsDirty) {
    return true;
  }
  return showAppConfirm({
    title: "\u6709\u672a\u4fdd\u5b58\u7684\u5b57\u5e55\u4fee\u6539",
    message: `${actionLabel}\u4f1a\u7528\u65b0\u7ed3\u679c\u66ff\u6362\u5b57\u5e55\u8868\uff0c\u5f53\u524d\u672a\u4fdd\u5b58\u7684\u4fee\u6539\u5c06\u4e22\u5931\u3002`,
    primaryText: "\u7ee7\u7eed",
    secondaryText: "\u53d6\u6d88",
    tone: "warning"
  });
}

// options.auto: saved on the user's behalf before another action — persist
// and update state, but leave the current view and button text alone.
// Resolves true when the edits are on disk.
async function saveSubtitleEdits(options = {}) {
  if (subtitleSaveInFlight) {
    // A waiting navigation now owns the next view, not the manual save.
    if (options.auto) subtitleSaveInFlight.auto = true;
    return subtitleSaveInFlight.promise;
  }
  const write = { auto: Boolean(options.auto) };
  subtitleSaveInFlight = write;
  try {
    write.promise = persistSubtitleEdits(write);
    return await write.promise;
  } finally {
    subtitleSaveInFlight = null;
  }
}

async function persistSubtitleEdits(options) {
  const revision = subtitleEditRevision;
  const rows = currentSubtitleSegments;
  const jobId = currentJobId;
  const file = currentTranscriptFile;
  const item = batchMode ? batchItems[batchSelectedIndex] : null;
  const sameTable = () => rows === currentSubtitleSegments && jobId === currentJobId &&
    file === currentTranscriptFile && item === (batchMode ? batchItems[batchSelectedIndex] : null);
  const newerEdits = () => {
    if (revision === subtitleEditRevision) return false;
    taskDetail.textContent = "上一版已保存，仍有新的修改尚未保存。";
    return true;
  };
  if (currentSubtitleSegments.length === 0) {
    taskDetail.textContent = "\u6ca1\u6709\u53ef\u4fdd\u5b58\u7684\u5b57\u5e55";
    return false;
  }

  saveSubtitlesButton.disabled = true;
  saveSubtitlesButton.textContent = "\u4fdd\u5b58\u4e2d";
  try {
    if (currentSubtitleSegments.some(segment => !String(segment.sourceText || "").trim())) {
      throw new Error("原文不能为空，请补齐后再保存。");
    }
    // Nothing translated yet: the table IS the transcript, so the edits must
    // land there for translation to use them.
    const tableIsTranscript = Boolean(currentTranscriptFile) &&
      !currentSubtitleSegments.some((segment) => (segment.translatedText || "").trim());
    if (tableIsTranscript) {
      if (currentSubtitleSegments.some(segment => segment.hadTranslation)) {
        throw new Error("译文已全部清空，未覆盖原有字幕。请补充译文或重新载入。");
      }
      const result = await saveTranscriptEdits();
      if (!sameTable()) return false;
      const stale = Boolean(result.pendingTranslationRows?.length);
      if (stale) {
        const pending = new Set(result.pendingTranslationRows);
        currentSubtitleSegments.forEach((segment, i) => { segment.needsTranslation = pending.has(i + 1); });
        if (item) {
          Object.assign(item, {
            pendingTranslationRows: result.pendingTranslationRows,
            translatedFile: "", bilingualFile: "", translatedAssFile: "", bilingualAssFile: "",
            translatedVttFile: "", bilingualVttFile: "", exportFile: "", exported: false, segments: []
          });
          renderBatchList();
        }
        clearTranslationAndExportState();
        if (revision === subtitleEditRevision) renderSubtitleTableFromCurrentSegments();
        updateSubtitleDownloadUI();
        loadRecentJobs();
      }
      if (!currentTranslatedFile && !currentBilingualFile) currentStage = "transcribed";
      if (newerEdits()) return true;
      setSubtitleEditsDirty(false);
      const notice = stale ? "原文已修改，旧译文文件已保留，请重新翻译。" : "原文已保存。";
      if (options.auto) {
        appendTaskLogLine(notice);
      } else if (!batchActive) {
        taskStatus.textContent = "已保存原文";
        taskDetail.textContent = notice;
        setWorkflowView("translate", { skipScroll: true });
      }
      return true;
    }
    if ((currentTranslatedFile || currentBilingualFile) && currentSubtitleSegments.every(row => row.hadTranslation === false)) {
      throw new Error("当前表格只载入了原文。请在翻译校对页编辑已有译文，避免覆盖其他行。");
    }
    const response = await fetch("/api/save-subtitles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jobId: currentJobId,
        targetLanguage: targetLanguage.value || "zh-CN",
        translatedFile: currentTranslatedFile,
        bilingualFile: currentBilingualFile,
        subtitleStyle: getSubtitleStyleSettings(),
        segments: currentSubtitleSegments
      })
    });
    const result = await response.json();
    if (!sameTable()) return false;
    if (!response.ok) {
      throw new Error(result.error || "\u4fdd\u5b58\u5931\u8d25");
    }

    // The persisted subtitles supersede the old video even if the editor
    // has acquired another dirty revision while this save was in flight.
    if (currentExportFile || item?.exportFile || item?.exported || currentStage === "exported") {
      currentExportFile = null;
      if (currentStage === "exported") currentStage = "translated";
      if (item) {
        item.exportFile = "";
        item.exported = false;
        renderBatchList();
      }
      renderResultFiles();
      loadRecentJobs();
    }
    if (newerEdits()) return true;

    // The server silently drops segments it cannot accept (e.g. blank source
    // text) and reports how many landed ("saved", or "count" on older servers).
    // When fewer were accepted than sent, surface that and show what the
    // server actually stored instead of keeping the rejected edits on screen.
    const acceptedCount = Number.isFinite(result.saved) ? result.saved : result.count;
    if (Number.isFinite(acceptedCount) && acceptedCount < currentSubtitleSegments.length) {
      const dropped = currentSubtitleSegments.length - acceptedCount;
      taskDetail.textContent = dropped + " \u6761\u672a\u88ab\u670d\u52a1\u7aef\u63a5\u53d7\uff08\u53ef\u80fd\u539f\u6587\u4e3a\u7a7a\uff09\uff0c\u5df2\u8f7d\u5165\u670d\u52a1\u7aef\u7248\u672c\u3002";
      await reloadSavedSubtitleSegments(result);
      return !subtitleEditsDirty;
    }

    // Only advance to the translated stage when some segment actually has
    // translated text; saving a source-only transcript keeps the transcribed
    // stage (and its translation guidance) instead of jumping to export.
    const hasTranslatedText = currentSubtitleSegments.some((segment) => (segment.translatedText || "").trim());
    for (const row of currentSubtitleSegments) {
      row.hadTranslation = Boolean(row.translatedText?.trim());
      row.needsTranslation = false;
    }
    currentStage = hasTranslatedText ? "translated" : "transcribed";
    currentTranslatedFile = result.translatedFile;
    currentBilingualFile = result.bilingualFile;
    currentTranslatedAssFile = result.translatedAssFile;
    currentBilingualAssFile = result.bilingualAssFile;
    currentTranslatedVttFile = result.translatedVttFile;
    currentBilingualVttFile = result.bilingualVttFile;
    currentStyledSubtitleFile = getSelectedSubtitleFile();
    // Batch proofreading: fold the saved edit back into the selected item so a
    // later re-select (or export) uses the corrected version, not the original.
    // A source-only save (nothing translated yet) must not mark the item as
    // translated, or the batch translate step would skip it.
    if (batchMode && batchItems[batchSelectedIndex] && hasTranslatedText) {
      const target = batchItems[batchSelectedIndex];
      delete target.pendingTranslationRows;
      target.translatedFile = currentTranslatedFile || "";
      target.bilingualFile = currentBilingualFile || "";
      target.translatedAssFile = currentTranslatedAssFile || "";
      target.bilingualAssFile = currentBilingualAssFile || "";
      target.translatedVttFile = currentTranslatedVttFile || "";
      target.bilingualVttFile = currentBilingualVttFile || "";
      target.segments = currentSubtitleSegments.map((segment) => ({ ...segment }));
    }
    setSubtitleEditsDirty(false);
    renderResultFiles();
    if (options.auto) {
      appendTaskLogLine("\u5df2\u81ea\u52a8\u4fdd\u5b58\u5b57\u5e55\u4fee\u6539");
      return true;
    }
    taskStatus.textContent = "\u5df2\u4fdd\u5b58\u5b57\u5e55";
    // A running batch owns the step view and the step button.
    if (batchActive) {
      return true;
    }
    if (hasTranslatedText) {
      taskDetail.textContent = `ASS: ${currentStyledSubtitleFile}`;
      nextButton.textContent = "\u8fdb\u5165\u538b\u5236\u5bfc\u51fa";
    } else {
      taskDetail.textContent = "\u5df2\u4fdd\u5b58\uff08\u5c1a\u65e0\u8bd1\u6587\uff09\uff0c\u53ef\u7ee7\u7eed\u667a\u80fd\u7ffb\u8bd1\u3002";
      nextButton.textContent = "\u8fdb\u5165\u667a\u80fd\u7ffb\u8bd1";
    }
    nextButton.disabled = false;
    setWorkflowView("translate", { skipScroll: true });
    return true;
  } catch (error) {
    if (sameTable()) taskDetail.textContent = formatFetchError(error);
    return false;
  } finally {
    saveSubtitlesButton.disabled = false;
    saveSubtitlesButton.textContent = "\u4fdd\u5b58\u4fee\u6539";
  }
}

async function openOutputFolder(target, options = {}) {
  try {
    const response = await fetch("/api/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target, folder: options.folder || "" })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u6253\u5f00\u76ee\u5f55\u5931\u8d25");
    }
    const label = target === "exports" ? "\u89c6\u9891\u76ee\u5f55" : "\u5b57\u5e55\u76ee\u5f55";
    setExportStatus("\u5df2\u6253\u5f00\u76ee\u5f55");
    taskDetail.textContent = `${label}: ${result.folder}`;
  } catch (error) {
    setExportStatus(formatFetchError(error));
  }
}

function setExportStatus(value) {
  if (exportStatus) {
    exportStatus.textContent = value;
  }
}

async function chooseExportFolder() {
  chooseExportFolderButton.disabled = true;
  try {
    const response = await fetch("/api/select-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current: exportOutputDir.value.trim() })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u9009\u62e9\u76ee\u5f55\u5931\u8d25");
    }
    if (result.folder) {
      exportOutputDir.value = result.folder;
      localStorage.setItem(exportOutputDirKey, result.folder);
      saveExportSettings();
      taskDetail.textContent = `\u5bfc\u51fa\u76ee\u5f55: ${result.folder}`;
      runExportPreflight();
    }
  } catch (error) {
    setExportStatus(formatFetchError(error));
  } finally {
    chooseExportFolderButton.disabled = false;
  }
}

function loadExportOutputDir() {
  const saved = localStorage.getItem(exportOutputDirKey) || "";
  exportOutputDir.value = saved;
}

function loadExportSettings() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem("aiSubtitleExportSettings") || "null");
  } catch {
    saved = null;
  }
  applyExportSettings(saved || {});
}

function applyExportSettings(settings = {}) {
  subtitleMode.value = settings.subtitleMode === "translated" ? "translated" : "bilingual";
  exportCrf.value = clampNumber(settings.crf, 16, 32, 23);
  exportPreset.value = ["veryfast", "fast", "medium"].includes(settings.preset) ? settings.preset : "veryfast";
  exportOutputDir.value = settings.outputDir ?? exportOutputDir.value ?? "";
  cleanupAfterExport.checked = Boolean(settings.cleanupAfterExport);
  if (exportOutputDir.value) {
    localStorage.setItem(exportOutputDirKey, exportOutputDir.value);
  } else {
    localStorage.removeItem(exportOutputDirKey);
  }
}

function saveExportSettings() {
  const settings = getExportSettings();
  localStorage.setItem("aiSubtitleExportSettings", JSON.stringify(settings));
  if (settings.outputDir) {
    localStorage.setItem(exportOutputDirKey, settings.outputDir);
  } else {
    localStorage.removeItem(exportOutputDirKey);
  }
  scheduleAppSettingsSave();
}

function getExportSettings() {
  return {
    subtitleMode: subtitleMode.value === "translated" ? "translated" : "bilingual",
    crf: clampNumber(exportCrf.value, 16, 32, 23),
    preset: ["veryfast", "fast", "medium"].includes(exportPreset.value) ? exportPreset.value : "veryfast",
    outputDir: exportOutputDir.value.trim(),
    cleanupAfterExport: cleanupAfterExport.checked
  };
}

// Never touch the OS vault on startup or normal preference writes. Each
// action is scoped to one provider and the endpoint displayed on confirmation.
function hasSavedCredential(id, baseUrl = "") {
  const saved = savedCredentials.get(id);
  return saved?.kind === "locked" && saved.baseUrl === baseUrl;
}

function credentialTarget(section) {
  const asr = section === "asr";
  const id = asr ? "pyannote" : displayedModelProvider;
  const baseUrl = asr ? "" : llmBaseUrl.value.trim();
  const input = asr ? asrHfToken : llmApiKey;
  const value = input?.value.trim() || "";
  const saved = savedCredentials.get(id);
  const legacy = browserCredentials.get(id);
  const current = saved || legacy;
  const mismatch = current && current.baseUrl !== baseUrl;
  const editing = value && (saved || !legacy || legacy.value !== value);
  const action = !current || editing ? "remember" : current.kind === "locked" ? "saved" : "migrate";
  return { section, id, baseUrl, input, value, saved, legacy, mismatch, action };
}

function renderCredentialActions(section) {
  const row = document.querySelector("#" + section + "CredentialRow");
  if (!row) return;
  const { id, input, value, saved, legacy, action, mismatch } = credentialTarget(section);
  const hidden = section === "model" && (!id || id === "local" || llmApiKey.disabled);
  row.classList.toggle("hidden", hidden);
  if (hidden) return;
  const button = document.querySelector("#" + section + "CredentialAction");
  const forget = document.querySelector("#" + section + "CredentialForget");
  const note = document.querySelector("#" + section + "CredentialNote");
  const ready = action === "saved" && !mismatch;
  const blocked = mismatch && action !== "remember";
  input.placeholder = ready ? "已保存，输入新密钥可替换" : section === "asr" ? "hf_...（只读 token）" : "sk-...";
  button.textContent = ready ? "已记住" : action === "migrate"
    ? "迁移旧密钥" : saved || legacy ? "更新密钥" : "记住密钥";
  button.classList.toggle("credential-saved", ready);
  button.disabled = Boolean(credentialBusy || ready || blocked || (action === "remember" && !value));
  forget.classList.toggle("hidden", !saved && !legacy);
  forget.disabled = Boolean(credentialBusy);
  note.textContent = credentialBusy === id ? "正在处理，请查看系统授权窗口…" :
    blocked ? "服务地址已变更，请恢复原地址后再使用旧密钥。" :
    ready ? (section === "asr" ? "已加密保存，下载模型时自动使用。" : "已加密保存，使用此服务时自动读取。") :
    action === "migrate" ? "检测到旧版明文密钥，可手动迁移到系统安全存储。" :
    saved || legacy ? "新输入仅本次使用，点击更新才会替换旧密钥。" : "点击「记住密钥」后自动使用，否则仅本次有效。";
}

function clearBrowserCredential(section, id) {
  const legacy = browserCredentials.get(id);
  if (!legacy) return;
  const key = section === "asr" ? "aiSubtitleAsrSettings" : "aiSubtitleModelSettings";
  const stored = JSON.parse(localStorage.getItem(key) || "null");
  const profile = section === "asr" || (stored?.provider || "gemini") === id ? stored : stored?.providerProfiles?.[id];
  const field = section === "asr" ? "hfToken" : "apiKey";
  if (profile?.[field] && profile[field] !== legacy.value) return;
  if (profile) {
    delete profile[field];
    localStorage.setItem(key, JSON.stringify(stored));
  }
  browserCredentials.delete(id);
  if (![...browserCredentials.values()].some(entry => entry.section === section)) {
    pendingBrowserMigration.delete(section);
  }
}

async function handleCredentialAction(section, forget = false) {
  if (credentialBusy) return;
  await (section === "asr" ? startupAppSettings : startupModelSettings);
  const target = credentialTarget(section);
  const { id, baseUrl, value, saved, legacy, input } = target;
  const action = forget ? "forget" : target.action;
  if (credentialBusy || !input || input.disabled || id === "local" || (section === "model" && modelLoadFailed)) return;
  if (!forget && (action === "saved" || (action === "remember" ? !value : target.mismatch))) return;
  const label = section === "asr" ? "Hugging Face 令牌" : id + " API 密钥";
  const titles = { remember: saved || legacy ? "更新已保存的密钥" : "记住密钥", migrate: "迁移旧密钥", forget: "忘记密钥" };
  const messages = {
    remember: "将" + label + "加密保存在本机，以后使用此服务时自动读取。" + (saved || legacy ? "验证成功后会替换旧密钥。" : ""),
    migrate: "旧版在本机以明文保存了" + label + "。加密并验证成功后会移除旧凭据，以后使用此服务时自动读取。",
    forget: "删除本机保存的" + label + "，并清空输入框。下次需要重新输入。"
  };
  const confirmed = await showAppConfirm({
    title: titles[action], message: messages[action], eyebrow: "密钥管理",
    detail: forget ? "这不会撤销服务商处的密钥。" : "系统可能请求授权。Mac 上请只在系统钥匙串窗口中输入登录密码。取消或拒绝授权会保留原配置。",
    primaryText: action === "migrate" ? "确认迁移" : titles[action], secondaryText: "取消",
    tone: forget ? "danger" : "warning"
  });
  const unchanged = () => {
    const now = credentialTarget(section);
    return now.id === id && now.baseUrl === baseUrl && now.value === value;
  };
  if (!confirmed || !unchanged() || credentialBusy) return;
  credentialBusy = id;
  renderCredentialActions(section);
  try {
    const browserOnly = !saved && legacy;
    const command = { id, baseUrl, action: browserOnly && action === "migrate" ? "remember" : action };
    if (command.action === "remember") command.value = action === "migrate" ? legacy.value : value;
    // A new provider may not exist on disk yet. Complete any outstanding
    // preference writes before the explicit request, never time out a prompt.
    if (command.action === "remember" || (forget && browserOnly)) {
      if (section === "asr") await saveAppSettings();
      else saveModelSettings();
    }
    const savedPreferences = await (section === "asr" ? appSettingsWrite : modelSettingsWrite);
    if (savedPreferences === false) throw new Error("Preferences unavailable");
    if (!unchanged()) return;
    const response = await fetch(section === "asr" ? "/api/app-settings" : "/api/model-settings", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ credential: command })
    });
    const result = await response.json();
    if (!response.ok || !result.ok || result.id !== id || (forget ? result.credential !== null :
      result.credential?.kind !== "locked" || result.credential.baseUrl !== baseUrl)) {
      throw new Error("Credential operation failed");
    }
    if (forget) savedCredentials.delete(id);
    else savedCredentials.set(id, result.credential);
    // A disk copy and a browser-only copy can differ. Never discard the
    // second credential just because the first one decrypted successfully.
    if (legacy && (forget || action === "remember" || browserOnly)) {
      clearBrowserCredential(section, id);
    }
    if (unchanged()) {
      input.value = "";
      if (section === "asr") {
        hfTokenEdited = true;
        storeBrowserAsrSettings();
      } else {
        modelSettingsRevision++;
        storeBrowserModelSettings();
        lastLlmConfigError = "";
        updateLlmConfigAlert();
      }
    } else if (section === "model") {
      const previous = inactiveModelProfiles.get(id);
      if (previous?.baseUrl === baseUrl && previous.apiKey === value) previous.apiKey = "";
    }
    setCredentialWarning(section + "Action", browserCredentials.has(id)
      ? "浏览器中另有一份旧密钥，仍保留在本机。请核对后再决定是否更新或忘记。" : "");
  } catch {
    setCredentialWarning(section + "Action", "未完成密钥操作，请检查系统授权或本机存储后重试。不会自动重试。");
  } finally {
    credentialBusy = "";
    renderCredentialActions("model");
    renderCredentialActions("asr");
  }
}

function setCredentialWarning(section, message) {
  if (message) credentialWarnings.set(section, message);
  else credentialWarnings.delete(section);
  const note = document.querySelector("#credentialWarning");
  if (note) {
    note.textContent = [...new Set(credentialWarnings.values())].join(" ");
    note.classList.toggle("hidden", !note.textContent);
  }
}

function storeBrowserAsrSettings() {
  if (pendingBrowserMigration.has("asr")) return;
  const { hfToken, ...publicSettings } = getAsrSettings();
  localStorage.setItem("aiSubtitleAsrSettings", JSON.stringify(publicSettings));
}

async function loadPersistedAppSettings() {
  try {
    const response = await fetch("/api/app-settings", { signal: AbortSignal.timeout(10000) });
    const result = await response.json();
    if (!response.ok) return setCredentialWarning("asr", result.error || "未能读取识别设置。");
    setCredentialWarning("asr", result.warning);
    if (result.credentials?.pyannote) savedCredentials.set("pyannote", result.credentials.pyannote);
    if (!hfTokenEdited && result.settings?.asr && (savedCredentials.has("pyannote") || !pendingBrowserMigration.has("asr"))) {
      if (asrHfToken) asrHfToken.value = result.settings.asr.hfToken || "";
    }
    renderCredentialActions("asr");
    if (!result.settings) {
      if (migratedLocalStyle) scheduleAppSettingsSave();
      return;
    }
    const localUpdatedAt = Number(localStorage.getItem("aiSubtitleAppSettingsUpdatedAt") || 0);
    const remoteUpdatedAt = Number(result.settings.updatedAt || 0);
    const hasLocalSettings = Boolean(
      localStorage.getItem("aiSubtitleAsrSettings") ||
      localStorage.getItem("aiSubtitleStyleSettings") ||
      localStorage.getItem("aiSubtitleExportSettings")
    );
    if (localUpdatedAt && (!remoteUpdatedAt || localUpdatedAt > remoteUpdatedAt)) {
      scheduleAppSettingsSave();
      return;
    }
    if (!remoteUpdatedAt && hasLocalSettings) {
      scheduleAppSettingsSave();
      return;
    }
    if (result.settings.asr) {
      const { hfToken, sessionOnlyHfToken, ...preferences } = result.settings.asr;
      applyAsrSettings(preferences);
    }
    if (result.settings.subtitleStyle) {
      applySubtitleStyleSettings(result.settings.subtitleStyle);
    }
    if (result.settings.export) {
      applyExportSettings(result.settings.export);
    }
    storeBrowserAsrSettings();
    localStorage.setItem("aiSubtitleStyleSettings", JSON.stringify(getSubtitleStyleSettings()));
    localStorage.setItem("aiSubtitleExportSettings", JSON.stringify(getExportSettings()));
    if (remoteUpdatedAt) {
      localStorage.setItem("aiSubtitleAppSettingsUpdatedAt", String(remoteUpdatedAt));
    }
    updateAudioStage();
    updateDenoiseUi();
    renderEnvironment();
    runExportPreflight();
  } catch {
    setCredentialWarning("asr", "未能读取识别设置，已保留原有配置。");
  }
}

function scheduleAppSettingsSave() {
  touchAppSettingsLocalTimestamp();
  clearTimeout(appSettingsSaveTimer);
  appSettingsSaveTimer = setTimeout(saveAppSettings, 80);
}

async function saveAppSettings() {
  clearTimeout(appSettingsSaveTimer);
  appSettingsSaveTimer = null;
  const updatedAt = Number(localStorage.getItem("aiSubtitleAppSettingsUpdatedAt") || Date.now());
  const settings = {
    updatedAt,
    asr: getAsrSettings(),
    subtitleStyle: getSubtitleStyleSettings(),
    export: getExportSettings()
  };
  if (!hfTokenEdited) {
    delete settings.asr.hfToken;
    delete settings.asr.sessionOnlyHfToken;
  }
  appSettingsWrite = appSettingsWrite.then(() => persistSettings("asr", "/api/app-settings", settings));
  return appSettingsWrite;
}

function touchAppSettingsLocalTimestamp() {
  localStorage.setItem("aiSubtitleAppSettingsUpdatedAt", String(Date.now()));
}

async function cleanupCurrentJobTempFiles() {
  if (!currentJobId) {
    return;
  }

  try {
    const response = await fetch("/api/cleanup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "job-temp", jobId: currentJobId })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u6e05\u7406\u5931\u8d25");
    }
    taskDetail.textContent = `${taskDetail.textContent} / ${text.cleanupDone}: ${result.deleted.length} files`;
    await loadRecentJobs();
    await runExportPreflight();
  } catch (error) {
    taskDetail.textContent = `${taskDetail.textContent} / ${formatFetchError(error)}`;
  }
}

function renderResultFiles() {
  updateSubtitleDownloadUI();
  const exportFiles = [{ label: "\u538b\u5236\u89c6\u9891 MP4", file: currentExportFile }].filter((item) => item.file);
  const hasSubtitle = Boolean(
    currentTranscriptFile || currentTranslatedFile || currentBilingualFile ||
    currentTranslatedAssFile || currentBilingualAssFile
  );

  if (!hasSubtitle && exportFiles.length === 0) {
    resultList.innerHTML = "";
    setExportStatus("");
    return;
  }

  setExportStatus(currentExportFile ? "\u5df2\u5b8c\u6210" : "\u5b57\u5e55\u5df2\u751f\u6210");
  runExportPreflight();
  resultList.innerHTML = "";

  if (exportFiles.length === 0) {
    resultList.innerHTML = `<div class="queue-empty">\u8fd8\u672a\u538b\u5236\u89c6\u9891\u3002\u68c0\u67e5\u5b57\u5e55\u540e\uff0c\u70b9\u51fb\u5f00\u59cb\u538b\u5236\u5bfc\u51fa\u3002</div>`;
  }

  for (const item of exportFiles) {
    const isLocalPath = isAbsoluteLocalPath(item.file);
    const row = document.createElement(isLocalPath ? "div" : "a");
    row.className = "result-item";
    if (!isLocalPath) {
      row.href = withServerToken(`/${item.file.replaceAll("\\", "/")}`);
      row.target = "_blank";
      row.rel = "noopener";
      row.download = item.file.split(/[\\/]/).pop();
    }
    row.innerHTML = `<span>${escapeHtml(item.label)}</span><strong>${escapeHtml(item.file.split(/[\\/]/).pop())}</strong>`;
    resultList.append(row);
  }
}

// Paths outside the data dir come back absolute (Windows drive/UNC, or POSIX
// "/exports/example.mp4"); data-dir files are relative ("data/exports/...").
function isAbsoluteLocalPath(file) {
  return /^[a-zA-Z]:[\\/]/.test(file) || file.startsWith("\\\\") || file.startsWith("/");
}

// ---------------------------------------------------------------------------
// Subtitle download (single = browser download renamed to the original video;
// batch = copy all files into a chosen folder, each named after its video).
// On the 识别 step only the source (untranslated) subtitle is offered; on the
// 翻译 step every produced format is offered (incl. the source-only original).
// ---------------------------------------------------------------------------
const SUBTITLE_KINDS = [
  { kind: "source-srt", label: "无译文原字幕 SRT", ext: ".srt", field: "transcriptFile" },
  { kind: "translated-srt", label: "纯译文 SRT", ext: ".srt", field: "translatedFile" },
  { kind: "bilingual-srt", label: "双语 SRT", ext: ".srt", field: "bilingualFile" },
  { kind: "translated-ass", label: "纯译文 ASS", ext: ".ass", field: "translatedAssFile" },
  { kind: "bilingual-ass", label: "双语 ASS", ext: ".ass", field: "bilingualAssFile" },
  { kind: "translated-vtt", label: "纯译文 VTT", ext: ".vtt", field: "translatedVttFile" },
  { kind: "bilingual-vtt", label: "双语 VTT", ext: ".vtt", field: "bilingualVttFile" }
];

function kindMeta(kind) {
  return SUBTITLE_KINDS.find((item) => item.kind === kind) || null;
}

function currentDownloadSource() {
  if (batchMode && batchItems[batchSelectedIndex]) {
    return batchItems[batchSelectedIndex];
  }
  return {
    transcriptFile: currentTranscriptFile,
    translatedFile: currentTranslatedFile,
    bilingualFile: currentBilingualFile,
    translatedAssFile: currentTranslatedAssFile,
    bilingualAssFile: currentBilingualAssFile,
    translatedVttFile: currentTranslatedVttFile,
    bilingualVttFile: currentBilingualVttFile
  };
}

function videoBaseNameFor(name) {
  const base = String(name || "").split(/[\\/]/).pop() || "subtitle";
  return base.replace(/\.[^.]+$/, "") || base;
}

function currentVideoBaseName() {
  if (batchMode && batchItems[batchSelectedIndex]) {
    return videoBaseNameFor(batchItems[batchSelectedIndex].name);
  }
  const candidate = selectedFile?.name || fileTitle.textContent || taskName.textContent || "subtitle";
  return videoBaseNameFor(cleanJobDisplayName(candidate));
}

function updateSubtitleDownloadUI() {
  if (activeWorkflowStep !== "transcribe" && activeWorkflowStep !== "translate") {
    subtitleDownloadSection.classList.add("hidden");
    return;
  }
  const source = currentDownloadSource();
  const kindPool = activeWorkflowStep === "transcribe"
    ? SUBTITLE_KINDS.filter((item) => item.kind === "source-srt")
    : SUBTITLE_KINDS;
  const available = kindPool.filter((item) => Boolean(source[item.field]));
  if (!available.length) {
    subtitleDownloadSection.classList.add("hidden");
    return;
  }

  subtitleDownloadSection.classList.remove("hidden");
  const compressionFile = getSelectedSubtitleFile();
  const previous = subtitleDownloadSelect.value;
  subtitleDownloadSelect.innerHTML = "";
  for (const item of available) {
    const option = document.createElement("option");
    option.value = item.kind;
    const isCompression = source[item.field] && source[item.field] === compressionFile;
    option.textContent = `${item.label}${isCompression ? "（当前压制使用）" : ""}`;
    subtitleDownloadSelect.append(option);
  }
  const bilingualAss = available.find((item) => item.kind === "bilingual-ass");
  const previousStillValid = available.some((item) => item.kind === previous);
  if (previousStillValid && (subtitleDownloadUserPicked || !bilingualAss)) {
    subtitleDownloadSelect.value = previous;
  } else {
    // Default to the format used for compression (双语 ASS by default), so the
    // most common download matches what gets burned in. Once translation
    // exists this upgrades the default from raw subs to bilingual ASS.
    const compressionKind = available.find((item) => source[item.field] && source[item.field] === compressionFile);
    subtitleDownloadSelect.value = (compressionKind || bilingualAss || available[0]).kind;
  }

  subtitleDownloadButton.classList.toggle("hidden", batchMode);
  batchDownloadButton.classList.toggle("hidden", !batchMode);
  updateSubtitleDownloadButton();
}

function updateSubtitleDownloadButton() {
  if (batchMode) {
    return;
  }
  const meta = kindMeta(subtitleDownloadSelect.value);
  const source = currentDownloadSource();
  const file = meta ? source[meta.field] : "";
  if (!file) {
    subtitleDownloadButton.classList.add("disabled");
    subtitleDownloadButton.removeAttribute("href");
    subtitleDownloadButton.removeAttribute("download");
    return;
  }
  subtitleDownloadButton.classList.remove("disabled");
  subtitleDownloadButton.href = withServerToken(`/${file.replaceAll("\\", "/")}`);
  subtitleDownloadButton.download = `${currentVideoBaseName()}${meta.ext}`;
}

async function refreshSubtitleBeforeDownload(event) {
  if (batchMode) {
    event.preventDefault();
    return;
  }
  const meta = kindMeta(subtitleDownloadSelect.value);
  const source = currentDownloadSource();
  const file = meta ? source[meta.field] : "";
  if (!file || subtitleDownloadButton.classList.contains("disabled")) {
    event.preventDefault();
    return;
  }
  const downloadName = `${currentVideoBaseName()}${meta.ext}`;
  // The source-only transcript is served as recognized: let the <a> download
  // proceed (href already set), just fix the name.
  if (meta.kind === "source-srt") {
    subtitleDownloadButton.download = downloadName;
    return;
  }

  // Translated deliverables (ASS/SRT/VTT): re-render with the current style
  // and display-timing setting first, then trigger the download.
  event.preventDefault();
  try {
    const response = await fetch("/api/subtitles/refresh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file,
        jobId: currentJobId,
        subtitleStyle: getSubtitleStyleSettings()
      })
    });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || "刷新字幕样式失败");
    }
  } catch (error) {
    appendTaskLogLine(`下载字幕: ${formatFetchError(error)}，将下载现有文件。`);
  }

  const link = document.createElement("a");
  link.href = withServerToken(`/${file.replaceAll("\\", "/")}?t=${Date.now()}`);
  link.download = downloadName;
  document.body.append(link);
  link.click();
  link.remove();
}

// Batch: copy the selected subtitle format for every file into a chosen folder,
// each named after its original video (no prefix/suffix) for player auto-load.
async function downloadBatchSubtitles() {
  const meta = kindMeta(subtitleDownloadSelect.value);
  if (!meta) {
    return;
  }
  const items = batchItems
    .map((item) => ({ file: item[meta.field], baseName: videoBaseNameFor(item.name), jobId: item.jobId || "" }))
    .filter((item) => item.file);
  if (!items.length) {
    taskDetail.textContent = "没有可下载的字幕文件。";
    return;
  }

  let folder = "";
  try {
    const response = await fetch("/api/select-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current: exportOutputDir.value.trim() })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "选择目录失败");
    }
    folder = result.folder || "";
  } catch (error) {
    taskDetail.textContent = formatFetchError(error);
    return;
  }
  if (!folder) {
    return; // cancelled
  }

  batchDownloadButton.disabled = true;
  const prevText = batchDownloadButton.textContent;
  batchDownloadButton.textContent = "下载中…";
  try {
    const response = await fetch("/api/subtitles/save-as", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items, outputDir: folder, subtitleStyle: getSubtitleStyleSettings() })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "保存失败");
    }
    const failedNote = result.failed && result.failed.length ? `，${result.failed.length} 个失败` : "";
    taskDetail.textContent = `已保存 ${result.count} 个字幕到：${result.folder}${failedNote}`;
  } catch (error) {
    taskDetail.textContent = formatFetchError(error);
  } finally {
    batchDownloadButton.disabled = false;
    batchDownloadButton.textContent = prevText;
  }
}

function showExportPanelIfNeeded() {
  if (!currentTranslatedFile && !currentBilingualFile && !currentTranslatedAssFile && !currentBilingualAssFile && !currentExportFile) {
    setExportStatus("\u7b49\u5f85\u5b57\u5e55");
  }
  runExportPreflight();
  if (!resultList.children.length) {
    resultList.innerHTML = `<div class="queue-empty">\u5b8c\u6210\u7ffb\u8bd1\u6216\u538b\u5236\u540e\uff0c\u8fd9\u91cc\u4f1a\u663e\u793a\u53ef\u4e0b\u8f7d\u7684\u7ed3\u679c\u6587\u4ef6\u3002</div>`;
  }
}

async function runExportPreflight() {
  if (batchMode) {
    const translatedCount = batchItems.filter((item) => itemTranslated(item)).length;
    const ready = translatedCount > 0 && ffmpegState === "ready";
    renderExportPreflight([
      {
        label: "字幕文件",
        ok: translatedCount > 0,
        detail: translatedCount ? `已翻译 ${translatedCount}/${batchItems.length} 个文件` : "请先完成批量翻译"
      },
      { label: "FFmpeg", ok: ffmpegState === "ready", detail: runtimeStatus.textContent },
      { label: "输出目录", ok: true, detail: exportOutputDir.value.trim() || "默认 exports 目录" }
    ]);
    setExportStatus(ready ? "可批量压制" : translatedCount ? "请检查 FFmpeg" : "等待翻译");
    return { ok: ready };
  }
  if (!currentJobId) {
    renderExportPreflight([
      { label: "\u89c6\u9891\u7f13\u5b58", ok: false, detail: "\u8bf7\u5148\u5bfc\u5165\u89c6\u9891" },
      { label: "\u5b57\u5e55\u6587\u4ef6", ok: false, detail: "\u8bf7\u5148\u751f\u6210\u5b57\u5e55" },
      { label: "FFmpeg", ok: false, detail: "\u7b49\u5f85\u68c0\u67e5" }
    ]);
    return { ok: false };
  }

  renderExportPreflight([{ label: "\u5bfc\u51fa\u68c0\u67e5", ok: true, detail: "\u6b63\u5728\u68c0\u67e5" }]);
  try {
    const response = await fetch("/api/export-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jobId: currentJobId,
        subtitleFile: getSelectedSubtitleFile(),
        outputDir: exportOutputDir.value.trim()
      })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u5bfc\u51fa\u68c0\u67e5\u5931\u8d25");
    }
    renderExportPreflight(result.checks);
    const ffmpeg = result.checks.find(check => check.label === "FFmpeg");
    if (ffmpeg && !["installing", "checking"].includes(ffmpegState)) {
      setFfmpegUi(ffmpeg.ok ? "ready" : "missing");
    }
    setExportStatus(result.ok ? "\u5bfc\u51fa\u5c31\u7eea" : "\u5bfc\u51fa\u672a\u5c31\u7eea");
    return result;
  } catch (error) {
    renderExportPreflight([{ label: "\u5bfc\u51fa\u68c0\u67e5", ok: false, detail: formatFetchError(error) }]);
    setExportStatus("\u68c0\u67e5\u5931\u8d25");
    return { ok: false };
  }
}

function renderExportPreflight(checks = []) {
  exportPreflight.innerHTML = "";
  for (const check of checks) {
    const item = document.createElement("div");
    item.className = `preflight-item ${check.ok ? "ok" : "error"}`;
    item.innerHTML = `<strong>${escapeHtml(check.label)}</strong><span>${escapeHtml(check.detail || "")}</span>`;
    exportPreflight.append(item);
  }
}

function scrollToPanel(panel, navItem) {
  if (panel === queuePanel) {
    ensureStudioDockOpen();
  }
  setActiveNav(navItem);
}

function setActiveNav(activeItem) {
  for (const item of document.querySelectorAll(".nav-item")) {
    item.classList.toggle("active", item === activeItem);
  }
}

function getSelectedSubtitleFile() {
  if (subtitleMode.value === "translated") {
    return currentTranslatedAssFile || currentTranslatedFile || currentStyledSubtitleFile || currentBilingualFile;
  }

  return currentBilingualAssFile || currentBilingualFile || currentStyledSubtitleFile || currentTranslatedAssFile || currentTranslatedFile;
}

function createCell(value) {
  const cell = document.createElement("td");
  cell.textContent = value;
  return cell;
}

function createEditableCell(value, placeholder, onInput) {
  const cell = document.createElement("td");
  const editor = document.createElement("div");
  editor.className = "editable-cell";
  editor.contentEditable = "true";
  editor.dataset.placeholder = placeholder;
  editor.textContent = value;
  // innerText (not textContent) keeps the line breaks the user typed: Enter
  // creates <div>/<br> nodes that textContent would silently flatten away.
  editor.addEventListener("input", () => {
    setSubtitleEditsDirty(true);
    onInput(editor.innerText.trim());
  });
  // Paste as plain text so rich-text HTML never lands in the subtitle data.
  editor.addEventListener("paste", (event) => {
    event.preventDefault();
    const text = ((event.clipboardData || window.clipboardData).getData("text/plain")) || "";
    document.execCommand("insertText", false, text);
  });
  cell.append(editor);
  return cell;
}

async function checkServer() {
  const probe = ++ffmpegProbe;
  try {
    const response = await fetch("/api/health");
    const result = await response.json();
    if (!response.ok || typeof result.ffmpeg !== "boolean") throw new Error(text.serverOffline);
    if (probe === ffmpegProbe) setFfmpegUi(result.ffmpeg ? "ready" : "missing");
    return result.ffmpeg;
  } catch {
    if (probe === ffmpegProbe) setFfmpegUi("error", text.serverOffline);
    return null;
  }
}

async function refreshFfmpegStatus() {
  const probe = ++ffmpegProbe;
  setFfmpegUi("checking");
  try {
    const response = await fetch("/api/ffmpeg-status");
    const result = await response.json();
    if (!response.ok || typeof result.installed !== "boolean") {
      throw new Error(result.error || "FFmpeg 检测失败");
    }
    if (probe === ffmpegProbe) {
      setFfmpegUi(result.installed ? "ready" : "missing");
      if (!result.installed && result.partialBytes) {
        settingsInstallFfmpegButton.textContent = "继续下载";
        installFfmpegButton.textContent = "继续 FFmpeg";
        settingsFfmpegStatus.textContent = "已下载 " + cudaSize(result.partialBytes) + "，可继续下载。";
      }
      restoreDownloadControls(settingsInstallFfmpegButton, result.installed);
      if (activeWorkflowStep === "export" && !batchMode) runExportPreflight();
    }
    return result;
  } catch (error) {
    if (probe === ffmpegProbe) setFfmpegUi("error", formatFetchError(error));
    return null;
  }
}

// One transfer owns the log dock. Settings and dock actions always refer to
// its task ID, never to a video that happens to be selected.
function bindDownload(button, stopId, start) {
  const stop = document.querySelector("#" + stopId);
  downloadStops.set(button, stop);
  stop.addEventListener("click", () => interruptDownload("stop"));
  button.addEventListener("click", () => {
    if (currentDownload?.buttons.includes(button)) return interruptDownload("pause");
    const saved = interruptedDownloads.get(button);
    if (saved && matchesSelection(saved)) return startDownload(saved);
    if (saved) forgetDownload(button);
    return start();
  });
}

function matchesSelection(item) {
  return !item.picker || item.picker.value === item.modelId;
}

function forgetDownload(button) {
  const saved = interruptedDownloads.get(button);
  if (!saved) return;
  for (const target of saved.buttons) interruptedDownloads.delete(target);
  if (dockDownload === saved) {
    dockDownload = null;
    taskDownloadButton.classList.add("hidden");
  }
}

function downloadPrimaryAction() {
  if (currentDownload) return interruptDownload("pause");
  if (dockDownload) {
    if (matchesSelection(dockDownload)) return startDownload(dockDownload);
    return forgetDownload(dockDownload.buttons[0]);
  }
  return cudaPrimaryAction();
}

function renderDownloadDock(action, canPause, resumable, busy) {
  taskDownloadButton.classList.toggle("hidden", !canPause && !resumable);
  taskDownloadButton.textContent = action;
  taskDownloadButton.disabled = busy;
  taskStopButton.classList.toggle("hidden", !canPause);
  taskStopButton.disabled = busy;
}

function syncDownloadButtons() {
  const busy = installingCuda || Boolean(currentDownload);
  for (const button of [...downloadStops.keys(), installCudaButton, headerInstallCudaButton,
    installDenoiseButton, deleteAsrModelButton, deleteCohereAsrButton, deleteLocalLlmButton, updateYtDlpButton]) {
    if (!button) continue;
    const owns = currentDownload?.buttons.includes(button) ||
      (installingCuda && (button === installCudaButton || button === headerInstallCudaButton));
    button.inert = busy && !owns;
  }
}

// A settings refresh can happen while another transfer owns the dock.
function restoreDownloadControls(button, complete) {
  if (currentDownload?.buttons.includes(button)) {
    if (!currentDownload.settled) renderDownload(currentDownload, false);
    return;
  }
  const saved = interruptedDownloads.get(button);
  if (!saved) return;
  if (complete || !matchesSelection(saved)) return forgetDownload(button);
  renderDownload(saved, false);
}

function renderDownload(item, dock = true) {
  const { bytes, totalBytes, percent = 0, speed, retries, detail, label, phase } = item.progress;
  const locked = phase === "install" || phase === "check";
  const ended = ["paused", "stopped", "failed"].includes(phase);
  const action = phase === "failed" ? "重试" : ended ? "继续" : "暂停";
  const pending = Boolean(item.request);
  const pct = Math.min(100, Math.max(0, Math.floor(percent)));
  const title = phase === "check" ? "校验中" : phase === "install" ? "安装中" :
    phase === "failed" ? "下载失败" : phase === "paused" ? "已暂停" : phase === "stopped" ? "已停止" :
    pending ? item.request === "pause" ? "正在暂停" : "正在停止" : "下载中";
  const size = item.formatSize || cudaSize;
  const amount = totalBytes && Number.isFinite(bytes)
    ? size(bytes) + " / " + size(totalBytes) : bytes ? size(bytes) : "";
  const info = [label || item.title, amount, !ended && speed > 0 ? size(speed) + "/s" : "",
    retries ? "自动续传 " + retries + " 次" : ""].filter(Boolean).join(" · ");
  const note = phase === "failed" ? detail : ended ? "已保留进度，可继续下载" : detail;
  const summary = ended ? [info, note].join(" · ") : locked || !amount ? detail || item.title : info;
  const state = title + (totalBytes && !locked ? " " + pct + "%" : "");
  if (item.status === speakerRuntimeStatus) setState(speakerRuntimeState, title, phase === "failed" ? "error" : "");
  if (item.status === funRuntimeNote) setState(funRuntimeState, state, phase === "failed" ? "error" : "");
  if (item.status === speakerModelStatus) setState(speakerModelState, title, phase === "failed" ? "error" : "");
  for (const button of item.buttons) {
    button.disabled = pending || locked;
    button.textContent = (locked ? title : action) + (button === installFfmpegButton ? " FFmpeg" : "");
    const stop = downloadStops.get(button);
    stop.classList.toggle("hidden", locked || ended);
    stop.disabled = pending;
  }
  setState(item.status, state + " · " + summary, phase === "failed" ? "error" : "");
  if (!dock) return;
  renderDownloadDock(action, !ended && !locked, ended, pending || locked);
  taskName.textContent = item.title;
  taskStatus.textContent = state;
  taskDetail.title = taskDetail.textContent = summary;
  progressBar.style.width = pct + "%";
}

async function interruptDownload(action) {
  const item = currentDownload;
  if (!item || item.request || ["check", "install"].includes(item.progress.phase)) return;
  item.request = action;
  renderDownload(item);
  try {
    const response = await fetch("/api/tasks/cancel", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ taskId: activeTaskId, downloadAction: action })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "控制请求失败，请重试。");
    await item.finished;
  } catch (error) {
    if (currentDownload === item) appendTaskLogLine(formatFetchError(error));
  } finally {
    if (currentDownload === item) {
      item.request = "";
      renderDownload(item);
    }
  }
}

function startDownload(config) {
  if (activeTaskController || batchActive || currentDownload || installingCuda) {
    setState(config.status, "请等当前任务完成或停止后再下载", "error");
    return false;
  }
  const item = { ...config, request: "", progress: { ...config.progress, phase: "prepare", speed: 0,
    detail: config.preparing || "正在准备下载 " + config.title + "…" } };
  forgetDownload(item.buttons[0]);
  currentDownload = item;
  item.setBusy(true);
  syncDownloadButtons();
  const controller = beginUtilityProgress(item.title, item.progress.detail, 0, 0, progress => {
    if (currentDownload !== item || item.settled) return;
    item.progress = progress;
    renderDownload(item);
  });
  renderDownload(item);
  item.finished = runDownload(item, controller);
  return item.finished;
}

async function runDownload(item, controller) {
  let done = false;
  try {
    // Re-read any temporary HF token on retry instead of storing it in the dock.
    const payload = item.makePayload ? item.makePayload() : item.payload;
    const response = await fetch(item.url, {
      method: "POST", signal: controller.signal,
      headers: getTaskHeaders({ "Content-Type": "application/json", ...item.headers }),
      body: payload && JSON.stringify(payload)
    });
    const result = await response.json();
    item.settled = true;
    if (result.phase === "paused" || result.phase === "stopped") {
      item.progress = { ...item.progress, ...result.progress, phase: result.phase };
    } else {
      if (!response.ok || result.ok === false) throw new Error(result.error || "下载失败，请重试。");
      await item.success?.(result);
      done = true;
    }
  } catch (error) {
    item.progress = { ...item.progress, phase: isAbortError(error) ? "stopped" : "failed", detail: formatFetchError(error) };
  } finally {
    item.settled = true;
    if (item.refresh) await item.refresh();
    currentDownload = null;
    item.setBusy(false, done);
    syncDownloadButtons();
    const ownsDock = controller === activeTaskController;
    if (ownsDock) endTask(controller);
    for (const button of item.buttons) downloadStops.get(button).classList.add("hidden");
    if (done) {
      if (ownsDock) {
        taskStatus.textContent = "已完成";
        taskDetail.title = taskDetail.textContent = item.complete || item.title + " 已就绪";
        progressBar.style.width = "100%";
      }
    } else if (matchesSelection(item)) {
      const saved = { ...item, settled: false, finished: null, request: "" };
      for (const button of item.buttons) interruptedDownloads.set(button, saved);
      if (ownsDock) {
        dockDownload = saved;
        renderDownload(saved);
      }
    }
  }
  return done;
}

async function installFfmpeg() {
  const confirmed = await showAppConfirm({
    title: "\u5b89\u88c5 FFmpeg",
    message: "FFmpeg \u662f\u63d0\u53d6\u97f3\u9891\u548c\u538b\u5236\u89c6\u9891\u7684\u5fc5\u8981\u7ec4\u4ef6\u3002",
    detail: isMacClient
      ? "将通过 Homebrew 安装（brew install ffmpeg，含 libass），可能需要等待几分钟。"
      : "下载并校验便携版（含 libass），安装到本程序目录。支持暂停和断点续传。",
    primaryText: "\u5f00\u59cb\u5b89\u88c5",
    secondaryText: "\u53d6\u6d88",
    tone: "warning"
  });
  if (!confirmed) {
    return;
  }

  if (!isMacClient) {
    return startDownload({
      buttons: [settingsInstallFfmpegButton, installFfmpegButton], status: settingsFfmpegStatus,
      title: "FFmpeg", url: "/api/ffmpeg-install", headers: { "X-Download-Mode": "portable" },
      setBusy(busy, done) {
        ++ffmpegProbe;
        setFfmpegUi(busy ? "installing" : done ? "ready" : "missing");
        installFfmpegButton.textContent = settingsInstallFfmpegButton.textContent = done ? "已安装" : "安装 FFmpeg";
      },
      success(result) {
        if (!result.status?.installed) throw new Error("未检测到 FFmpeg，请重试。");
      }
    });
  }

  const controller = beginUtilityProgress("FFmpeg", "\u6b63\u5728\u542f\u52a8 FFmpeg \u5b89\u88c5", 18, 82);
  setFfmpegUi("installing");
  try {
    const response = await fetch("/api/ffmpeg-install", { method: "POST", headers: getTaskHeaders(), signal: controller.signal });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "FFmpeg \u5b89\u88c5\u542f\u52a8\u5931\u8d25");
    }
    const refreshed = await refreshFfmpegStatus();
    const ok = Boolean(result.status?.installed || refreshed?.installed);
    const message = ok ? text.ffmpegReady : "\u5df2\u6267\u884c FFmpeg \u5b89\u88c5\uff0c\u4f46\u5c1a\u672a\u5728\u5f53\u524d\u4f1a\u8bdd\u68c0\u6d4b\u5230\uff0c\u8bf7\u70b9\u51fb\u68c0\u6d4b FFmpeg";
    setFfmpegUi(ok ? "ready" : "missing", message);
    finishUtilityProgress("FFmpeg", message, ok);
  } catch (error) {
    if (isAbortError(error)) {
      setFfmpegUi("missing", "FFmpeg 安装已停止");
      finishUtilityProgress(text.cancelled, "FFmpeg \u5b89\u88c5\u5df2\u505c\u6b62", false);
      return;
    }
    const message = formatFetchError(error);
    setFfmpegUi("missing", message);
    finishUtilityProgress("FFmpeg", message, false);
  }
}

function setFfmpegUi(state, message) {
  ffmpegState = state;
  const labels = {
    checking: "正在检测 FFmpeg",
    installing: "正在安装 FFmpeg",
    ready: text.ffmpegReady,
    missing: "未检测到 FFmpeg",
    error: "FFmpeg 检测失败"
  };
  runtimeStatus.textContent = labels[state];
  settingsFfmpegStatus.textContent = message || labels[state];
  checkFfmpegButton.disabled = settingsCheckFfmpegButton.disabled = state === "checking" || state === "installing";
  installFfmpegButton.disabled = settingsInstallFfmpegButton.disabled = state !== "missing";
  renderEnvironment();
  if (activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe") updateAudioStage();
  if (activeWorkflowStep === "export" && batchMode) runExportPreflight();
}

// --- Faster-Whisper-XXL engine (on-demand download) ------------------------
async function refreshXxlEngineStatus() {
  try {
    const response = await fetch("/api/xxl-engine/status");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "XXL 引擎检测失败");
    }
    latestXxlEngineStatus = result;
    // XXL only exists for Windows; elsewhere Whisper uses the built-in engine.
    const supported = result.supported !== false;
    xxlEngineAction.hidden = !supported || (!result.installed && result.required === false);
    downloadXxlEngineButton.hidden = !supported || result.installed;
    if (!supported) {
      setXxlEngineUi("XXL 引擎仅有 Windows 版，本机 Whisper 识别使用内置引擎", true);
    } else {
      setXxlEngineUi(result.installed ? "XXL 引擎：已安装" : "XXL 引擎：未安装", result.installed);
    }
    return result;
  } catch (error) {
    xxlEngineStatus.textContent = formatFetchError(error);
    return null;
  }
}

function setXxlEngineUi(message, installed) {
  xxlEngineStatus.textContent = message;
  downloadXxlEngineButton.disabled = Boolean(installed) || xxlDownloadInProgress;
  const partial = latestXxlEngineStatus?.partialBytes;
  if (!installed && partial) {
    xxlEngineStatus.textContent = "XXL 引擎已下载 " + cudaSize(partial);
    downloadXxlEngineButton.textContent = "继续下载";
  }
  restoreDownloadControls(downloadXxlEngineButton, installed);
  updateXxlEngineHint();
}

// Whether the Whisper route still needs the XXL download. A status without
// the supported flag comes from a Windows build, where XXL is the default.
function xxlEngineNeedsDownload(status) {
  return Boolean(status) && status.supported !== false && status.required !== false && !status.installed;
}

// Highlight only on the whisper route: FunASR handles Chinese without the
// XXL engine, so nagging there would be wrong.
function updateXxlEngineHint() {
  const missing = xxlEngineNeedsDownload(latestXxlEngineStatus);
  xxlEngineMissingHint.hidden = !(missing && usesWhisper());
  renderEnvironment();
}

async function downloadXxlEngine() {
  const confirmed = await showAppConfirm({
    title: "下载 XXL 引擎",
    message: "Faster-Whisper-XXL 是 Whisper 识别的默认引擎，包含全部 CUDA 依赖。",
    detail: "下载约 1.4GB，可能需要几分钟；下载完成后即可开始识别。",
    primaryText: "开始下载",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return false;
  }

  return startXxlDownload();
}

function startXxlDownload() {
  return startDownload({
    buttons: [downloadXxlEngineButton], status: xxlEngineStatus, title: "XXL 引擎",
    url: "/api/xxl-engine/download", complete: "XXL 引擎下载完成",
    setBusy(busy) {
      xxlDownloadInProgress = busy;
      downloadXxlEngineButton.disabled = busy || Boolean(latestXxlEngineStatus?.installed);
      downloadXxlEngineButton.textContent = "下载 XXL 引擎";
    },
    success: () => refreshXxlEngineStatus()
  });
}

// 409 xxl-missing gate: offer the engine download, then let the caller retry.
async function ensureXxlEngineForTranscribe() {
  const confirmed = await showAppConfirm({
    title: "需要下载 XXL 引擎",
    message: "Whisper 识别需要 XXL 引擎（约 1.4GB），当前尚未安装。",
    detail: "确认后立即下载，完成后会自动继续识别；取消则不进行识别。",
    primaryText: "现在下载",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return false;
  }
  return startXxlDownload();
}

// Show only requirements for the active route. An existing audio job can be
// recognized without extracting again, and subtitle editing needs no FFmpeg.
function batchNeedsExtraction(restart = batchItems.every(itemRecognized)) {
  return batchItems.some(item => !item.jobId && (restart || !itemRecognized(item)));
}

function needsAudioExtraction() {
  return batchMode ? batchNeedsExtraction() : Boolean(selectedFile && !currentJobId);
}

function needsFfmpegSetup() {
  if (ffmpegState !== "missing" && ffmpegState !== "error") return false;
  openModelSettings("runtime");
  return true;
}

function activeAsrEngine() {
  if (isCohereAsrSelectedAndSupported()) return "cohere";
  if (asrChineseEngine.value === "funasr" && ["auto", "zh"].includes(asrLanguage.value || "auto")) return "funasr";
  return "whisper";
}

function usesWhisper() {
  return activeAsrEngine() === "whisper";
}

// Preserve each engine's choices in settings. Hidden Whisper controls must
// not gate a FunASR/Cohere run. Only use a local model for fallback.
function recognitionSettings() {
  const settings = { ...getAsrSettings(), targetLanguage: targetLanguage.value || "zh-CN" };
  if (isCohereAsrSelectedAndSupported()) settings.device = settings.cohereDevice;
  if (settings.diarize && settings.diarizationEngine === "pyannote" && !settings.hfToken && hasSavedCredential("pyannote")) {
    settings.useSavedHfToken = true;
  }
  if (!usesWhisper()) {
    settings.denoiseMode = "off";
    if (!whisperModelReady()) settings.model = whisperModels?.find(item => item.downloaded)?.id || "";
  }
  return settings;
}

function recognitionRequirement() {
  if (activeAsrEngine() === "funasr" && funStatus?.error) {
    return { message: "无法检测 FunASR 环境，请刷新重试。", target: document.querySelector("#refreshFunRuntime") };
  }
  if (activeAsrEngine() === "funasr" && funStatus && !funStatus.ready) {
    return { message: "需准备 FunASR " + (funStatus.target || "1.5.0") + " 环境，首次识别时也会自动安装。", target: installFunRuntime };
  }
  if (isCohereAsrSelectedAndSupported()) {
    if (cohereStatusError) return { message: "无法检测 Cohere 模型，请刷新重试。", target: refreshCohereAsrButton };
    const runtime = latestCohereAsrStatus?.runtime;
    if (runtime?.supported === false) {
      return { message: "本机不支持 Cohere，请切换识别引擎。", target: asrChineseEngine };
    }
    if (runtime && (!runtime.installed || !getCohereAsrModelInfo()?.downloaded)) {
      return { message: "请先下载 Cohere 识别所需的引擎和模型。", target: downloadCohereAsrButton };
    }
    const gpuProblem = cohereGpuProblem();
    if (gpuProblem) return { message: gpuProblem, target: cohereDevice };
    return null;
  }
  if (usesWhisper()) {
    if (asrModelCheckFailed) {
      return { message: "无法检测 Whisper 模型，请刷新模型列表。", target: refreshAsrModelsButton };
    }
    if (whisperModels && !whisperModelReady()) {
      return { message: whisperModelProblem(), target: asrModel };
    }
    if (asrDevice.value === "cuda" && !checkingCuda && !cudaReady()) {
      return { message: "CUDA 不可用，请改用 CPU 或检查运行环境。", target: asrDevice };
    }
    if (xxlEngineNeedsDownload(latestXxlEngineStatus)) {
      return { message: "Whisper 需要下载 XXL 引擎（约 1.4 GB）。", target: downloadXxlEngineButton };
    }
  }
  if (usesWhisper() && asrDenoiseMode.value === "mdx-net" && denoiseInstalled === false) {
    return { message: "请安装 MDX-Net 或关闭音频降噪。", target: asrDenoiseMode };
  }
  return null;
}

function stepRequirement(asrIssue = recognitionRequirement()) {
  const recognize = activeWorkflowStep === "extract" || activeWorkflowStep === "transcribe";
  const extract = recognize && needsAudioExtraction();
  if (extract || activeWorkflowStep === "export") {
    if (ffmpegState === "error") return { message: "无法检测 FFmpeg，请检查本地服务。" };
    if (ffmpegState === "missing") {
      return { message: extract ? "提取音频前需要安装 FFmpeg。" : "压制视频前需要安装 FFmpeg。" };
    }
  }
  return recognize ? asrIssue : null;
}

function openRequirement(issue) {
  if (!issue) return;
  if (!issue.target) {
    openModelSettings("runtime");
    return;
  }
  if (settingsDrawerOpen) setSettingsTab("asr");
  issue.target.scrollIntoView({ block: "center" });
  issue.target.focus({ preventScroll: true });
}

function cudaReady() {
  return latestCudaStatus?.hasNvidiaGpu && latestCudaStatus.cudaInstalled && latestCudaStatus.cudaRuntimeReady;
}

function systemHealth() {
  if (ffmpegState === "error") return ["error", "无法检测 FFmpeg，请检查本地服务并重新检测。"];
  if (ffmpegState === "missing") return ["error", "请安装 FFmpeg 以提取音频和压制视频。"];
  if (ffmpegState === "installing") return ["checking", "正在安装 FFmpeg，请稍候。"];
  if (installingCuda) return ["checking", cudaPhaseText(cudaTransferState.phase) + " · CUDA 运行库"];
  if (ffmpegState === "checking" || checkingCuda) return ["checking", "正在检测运行环境…"];
  if (!latestCudaStatus) return ["warning", "显卡检测失败，请重新检测或使用 CPU。"];
  if (usesWhisper() && asrDevice.value === "cuda" && !cudaReady()) {
    return ["error", "所选 CUDA 设备不可用，请改用 CPU 或检查 CUDA 运行库。"];
  }
  if (usesWhisper() && latestCudaStatus.hasNvidiaGpu && !cudaReady() && asrDevice.value !== "cpu") {
    return ["warning", "可使用 CPU 识别。安装匹配的 CUDA 运行库后可启用显卡加速。"];
  }
  return ["ready", "本地服务与视频处理环境已就绪。"];
}

function renderEnvironment() {
  renderEngineLabels();
  const [tone, summary] = systemHealth();
  const asrIssue = recognitionRequirement();
  const issue = stepRequirement(asrIssue);
  const showAsr = asrIssue && ["import", "extract", "transcribe"].includes(activeWorkflowStep);
  const showStep = issue && !activeTaskController && !batchActive;
  envHealthButton.dataset.tone = tone === "ready" && showAsr ? "warning" : tone;
  envHealthButton.title = showAsr ? summary + " " + asrIssue.message : summary;
  envHealthButton.setAttribute("aria-label", "环境，" + envHealthButton.title);
  for (const state of ["checking", "warning", "error"]) {
    runtimeCard.classList.toggle(state, tone === state);
    footerHealthDot.classList.toggle(state, tone === state);
  }
  if (runtimeSummary.textContent !== summary) runtimeSummary.textContent = summary;
  runtimeAsrHint.classList.toggle("hidden", !asrIssue);
  runtimeAsrMessage.textContent = asrIssue?.message || "";
  stepEnvironment.classList.toggle("hidden", !showStep);
  stepEnvironment.dataset.tone = issue?.target ? "warning" : "error";
  const message = showStep ? issue.message : "";
  if (stepEnvironmentMessage.textContent !== message) {
    stepEnvironmentMessage.textContent = message;
    stepEnvironmentAction.textContent = issue?.target ? "去设置" : "查看环境";
  }
  syncStudioRuntimeFooter();
}

async function loadRecentJobs() {
  try {
    const response = await fetch("/api/jobs");
    const result = await response.json();
    if (!response.ok || !Array.isArray(result.jobs)) {
      return;
    }

    renderRecentJobs(result.jobs);
  } catch {
    recentJobs.classList.add("hidden");
  }
}

function renderRecentJobs(jobs) {
  recentJobs.innerHTML = "";
  const visibleJobs = jobs.filter((job) => !isPlaceholderJob(job));
  if (dockHistoryBadge) {
    dockHistoryBadge.textContent = String(visibleJobs.length);
    dockHistoryBadge.classList.toggle("hidden", visibleJobs.length === 0);
  }
  if (visibleJobs.length === 0) {
    recentJobs.classList.add("hidden");
    return;
  }

  recentJobs.classList.remove("hidden");
  for (const job of visibleJobs) {
    const row = document.createElement("div");
    row.className = "recent-job";
    row.dataset.jobId = job.id;
    if (!batchMode && job.id === currentJobId) {
      row.classList.add("is-active");
    }

    const openButton = document.createElement("button");
    openButton.className = "recent-job-main";
    openButton.type = "button";
    openButton.innerHTML = `<div><strong>${escapeHtml(jobDisplayName(job))}</strong><span>${jobStatusLabel(job.status)} · ${formatLocalTime(job.updatedAt)}</span></div><span class="pill subtle">${nextActionLabel(job)}</span>`;
    openButton.addEventListener("click", () => restoreJob(job));

    const deleteButton = document.createElement("button");
    deleteButton.className = "job-delete-button";
    deleteButton.type = "button";
    deleteButton.textContent = "\u5220\u9664";
    deleteButton.addEventListener("click", () => deleteRecentJob(job.id));

    row.append(openButton, deleteButton);
    recentJobs.append(row);
  }
}

// Highlight the recent-job row matching the current job (no re-fetch).
function highlightRecentJob() {
  for (const row of recentJobs.querySelectorAll(".recent-job")) {
    row.classList.toggle("is-active", !batchMode && row.dataset.jobId === currentJobId);
  }
}

function isPlaceholderJob(job) {
  const values = [job.id, job.sourceName, job.inputFile, job.outputFile].filter(Boolean).map(String);
  return values.some((value) => {
    const base = value.split(/[\\/]/).pop() || value;
    return /(^|[\\/])\.keep$/i.test(value) || base === ".keep" || /\.(correction|translation)-progress(?:\.json)?$/i.test(base);
  });
}

async function deleteRecentJob(jobId) {
  const confirmed = await showAppConfirm({
    title: "\u79fb\u9664\u4efb\u52a1\u8bb0\u5f55",
    message: "\u53ea\u4ece\u4efb\u52a1\u5217\u8868\u79fb\u9664\u8fd9\u6761\u8bb0\u5f55\u3002",
    detail: "\u5df2\u751f\u6210\u7684\u5b57\u5e55\u548c\u89c6\u9891\u6587\u4ef6\u4e0d\u4f1a\u88ab\u5220\u9664\u3002",
    primaryText: "\u79fb\u9664\u8bb0\u5f55",
    secondaryText: "\u53d6\u6d88",
    tone: "danger"
  });
  if (!confirmed) {
    return;
  }

  try {
    const deletingCurrentJob = currentJobId === jobId;
    if (deletingCurrentJob && activeTaskController) {
      await stopCurrentTask();
    }

    const response = await fetch("/api/jobs/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jobId })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u5220\u9664\u5931\u8d25");
    }

    if (deletingCurrentJob) {
      resetCurrentJobAfterDelete();
    }
    renderRecentJobs(result.jobs);
  } catch (error) {
    taskDetail.textContent = formatFetchError(error);
  }
}

function resetCurrentJobAfterDelete() {
  currentJobId = null;
  currentAudioFile = null;
  selectedSubtitleIndex = -1;
  stopStudioPreviewAudio();
  currentStage = "import";
  currentTranscriptFile = null;
  currentTranslatedFile = null;
  currentBilingualFile = null;
  currentTranslatedAssFile = null;
  currentBilingualAssFile = null;
  currentTranslatedVttFile = null;
  currentBilingualVttFile = null;
  currentStyledSubtitleFile = null;
  currentExportFile = null;
  clearSubtitleTable();
  taskRow.classList.add("hidden");
  queueEmpty.classList.remove("hidden");
  subtitlePanel.classList.add("hidden");
  renderResultFiles();
  setWorkflowView("import", { skipScroll: true });
}

async function restoreJob(job) {
  if (!(await confirmStopActiveTask()) || !(await ensureSubtitleEditsSaved())) {
    return;
  }
  // Opening a single job leaves batch mode and drives the single-file flow.
  exitBatchMode();
  // Switching to another job invalidates any pending 继续/重新开始 from a
  // previous stop (it belonged to a different job).
  resumeAction = null;
  setTaskControl("idle");
  showTaskWarning("");
  selectedFile = null;
  selectedFilePath = "";
  clearSubtitleTable();
  const request = subtitleLoadSequence;
  currentJobId = job.id;
  currentAudioFile = job.audioFile || null;
  stopStudioPreviewAudio();
  // Opening a historical job brings a different file set; drop any manually
  // picked download format so the default follows this job's files.
  subtitleDownloadUserPicked = false;
  highlightRecentJob();
  currentTranscriptFile = job.transcriptFile || null;
  if (job.pendingTranslationRows?.length && /\.(corrected|semantic)\.srt$/i.test(currentTranscriptFile)) {
    editedCorrectedTranscriptFile = currentTranscriptFile;
  }
  currentTranslatedFile = job.translatedFile || null;
  currentBilingualFile = job.bilingualFile || null;
  currentTranslatedAssFile = job.translatedAssFile || null;
  currentBilingualAssFile = job.bilingualAssFile || null;
  currentTranslatedVttFile = job.translatedVttFile || null;
  currentBilingualVttFile = job.bilingualVttFile || null;
  // Historical results remain readable even when their engine was retired.
  // In that case keep the user's current recognition settings.
  if (job.asrConfig && (!job.asrConfig.chineseEngine || isCurrentAsrEngine(job.asrConfig.chineseEngine))) {
    restoreWhisperSelection(job.asrConfig.model);
    asrLanguage.value = normalizeAsrLanguage(job.asrConfig.language);
    if (asrChineseEngine) {
      asrChineseEngine.value = normalizeAsrChineseEngine(job.asrConfig.chineseEngine);
    }
    if (cohereRetryWindows) cohereRetryWindows.checked = job.asrConfig.cohereRetryWindows === true;
    if (job.asrConfig.cohereModel) {
      savedCohereAsrModelId = normalizeCohereAsrModel(job.asrConfig.cohereModel);
      if (cohereAsrModel && savedCohereAsrModelId) {
        cohereAsrModel.value = savedCohereAsrModelId;
      }
    }
    const requested = job.asrConfig.requestedDevice || job.asrConfig.device;
    if (isCohereAsrSelectedAndSupported()) {
      cohereDevice.value = normalizeCohereDevice(requested);
    } else {
      asrDevice.value = normalizeAsrDevice(requested);
    }
    asrComputeType.value = normalizeAsrComputeType(job.asrConfig.computeType);
    asrVadFilter.value = normalizeAsrVadFilter(job.asrConfig.vadFilter);
    asrVadThreshold.value = String(normalizeAsrVadThreshold(job.asrConfig.vadThreshold));
    asrVadMethod.value = normalizeAsrVadMethod(job.asrConfig.vadMethod);
    asrVadSilence.value = String(normalizeAsrVadSilence(job.asrConfig.vadSilenceMs));
    asrWordTimestamps.value = normalizeAsrWordTimestamps(job.asrConfig.wordTimestamps);
    asrDenoiseMode.value = normalizeAsrDenoiseMode(job.asrConfig.denoiseMode);
    if (asrDiarize) {
      asrDiarize.checked = job.asrConfig.diarize !== false;
    }
    if (asrMaxSpeakers) {
      asrMaxSpeakers.value = String(normalizeAsrMaxSpeakers(job.asrConfig.maxSpeakers));
    }
    if (asrDiarizationEngine) {
      asrDiarizationEngine.value = normalizeAsrDiarizationEngine(job.asrConfig.diarizationEngine);
    }
    // job.asrConfig never carries hfToken (the server strips secrets before
    // persisting), so the token input is deliberately left untouched here.
    // diarizeDevice gets the same treatment: it is a machine-local
    // acceleration preference, so restoring a job must not override the
    // user's current selection.
    updateAsrEngineUi();
    updateDiarizationEngineUi();
    saveAsrSettings();
  }
  if (job.subtitleStyle) {
    applySubtitleStyleSettings(job.subtitleStyle);
  }
  currentStyledSubtitleFile = getSelectedSubtitleFile();
  currentExportFile = job.exportFile || null;
  currentStage = stageFromJob(job);

  fileTitle.textContent = jobDisplayName(job);
  setState(fileState, jobStatusLabel(job.status), "ok");
  fetchMediaInfo({
    jobId: job.id,
    filePath: job.inputIsExternal ? job.inputDisplayPath || "" : "",
    name: jobDisplayName(job)
  });

  queueEmpty.classList.add("hidden");
  taskRow.classList.remove("hidden");
  taskName.textContent = jobDisplayName(job);
  taskStatus.textContent = jobStatusLabel(job.status);
  taskDetail.textContent = job.pendingTranslationRows?.length ? "原文已修改，旧译文文件已保留，请重新翻译。" : jobDetail(job);
  progressBar.style.width = progressFromStage(currentStage);
  setStepState(currentStage);
  setNextButtonForStage(currentStage);
  renderResultFiles();
  setWorkflowView(workflowStepFromStage(currentStage), { skipScroll: true });

  if (job.jsonFile) {
    try {
      const response = await fetch(`/${job.jsonFile.replaceAll("\\", "/")}`);
      const segments = await response.json();
      if (request !== subtitleLoadSequence) return;
      if (response.ok && Array.isArray(segments)) {
        subtitleTitle.textContent = "\u7ffb\u8bd1\u7ed3\u679c";
        renderSubtitles(segments, segments.length);
        setWorkflowView(workflowStepFromStage(currentStage), { skipScroll: true });
        return;
      }
    } catch {
      // Fall through to SRT loading.
    }
  }

  if (request !== subtitleLoadSequence) return;
  if (currentTranscriptFile) {
    try {
      await loadSubtitles(currentTranscriptFile, job.pendingTranslationRows);
    } catch (error) {
      taskDetail.textContent = formatFetchError(error);
    }
  }
}

function stageFromJob(job) {
  if (job.status === "exported") {
    return "exported";
  }
  if (job.bilingualFile || job.translatedFile || job.status === "translated" || job.status === "edited") {
    return "translated";
  }
  if (job.transcriptFile || String(job.status || "").startsWith("transcribed")) {
    return "transcribed";
  }
  if (job.audioFile || job.status === "audio-extracted") {
    return "audio-extracted";
  }
  return "import";
}

function setNextButtonForStage(stage) {
  updateActionButtons();
}

function setStepState(stage) {
  for (const step of [stepExtract, stepTranscribe, stepExport]) {
    step.classList.remove("active");
  }
  if (["audio-extracted", "transcribed", "translated", "exported"].includes(stage)) {
    stepExtract.classList.add("active");
  }
  if (["transcribed", "translated", "exported"].includes(stage)) {
    stepTranscribe.classList.add("active");
  }
  if (stage === "exported") {
    stepExport.classList.add("active");
  }
}

function progressFromStage(stage) {
  const progress = {
    import: "35%",
    "audio-extracted": "78%",
    transcribed: "100%",
    translated: "100%",
    exported: "100%"
  };
  return progress[stage] || "35%";
}

function jobDetail(job) {
  return job.exportFile || job.bilingualAssFile || job.translatedAssFile || job.bilingualFile || job.transcriptFile || job.audioFile || job.id;
}

function cleanJobDisplayName(name) {
  return String(name || "")
    .split(/[\\/]/)
    .pop()
    // Only strip OUR upload prefix (a 13-digit Date.now() timestamp), never a
    // shorter numeric run that is part of the real filename
    // (e.g. 206739234-1-208.mp4 must stay intact).
    .replace(/^\d{13}-/, "")
    .replace(/\.hard-subtitle(?=\.[^.]+$|$)/i, "")
    .replace(/\.corrected(?=\.[^.]+$|$)/i, "")
    .replace(/\.raw(?=\.[^.]+$|$)/i, "");
}

function jobDisplayName(job) {
  const candidates = [
    job.sourceName,
    job.inputFile,
    job.exportFile,
    job.bilingualAssFile,
    job.translatedAssFile,
    job.transcriptFile,
    job.id
  ];
  const value = candidates.find((candidate) => candidate && !isPlaceholderValue(candidate));
  return cleanJobDisplayName(value || job.id || "\u672a\u547d\u540d\u4efb\u52a1");
}

function isPlaceholderValue(value) {
  const textValue = String(value || "");
  return textValue === ".keep" || /(^|[\\/])\.keep$/i.test(textValue);
}

function jobStatusLabel(status) {
  const labels = {
    "audio-extracted": "\u97f3\u9891\u5df2\u63d0\u53d6",
    transcribed: "\u8bc6\u522b\u5b8c\u6210",
    "transcribed-placeholder": "\u8bc6\u522b\u5b8c\u6210",
    translated: "\u7ffb\u8bd1\u5b8c\u6210",
    edited: "\u5b57\u5e55\u5df2\u4fee\u6539",
    exported: "\u5df2\u5bfc\u51fa",
    cancelled: "\u5df2\u505c\u6b62"
  };
  return labels[status] || "\u5df2\u4fdd\u5b58";
}

function nextActionLabel(job) {
  const stage = stageFromJob(job);
  const labels = {
    "audio-extracted": "\u53ef\u8bc6\u522b",
    transcribed: "\u53ef\u7ffb\u8bd1",
    translated: "\u53ef\u538b\u5236",
    exported: "\u53ef\u4e0b\u8f7d"
  };
  return labels[stage] || "\u53ef\u6062\u590d";
}

function formatLocalTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleString("zh-CN", { hour12: false });
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function loadAsrSettings() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem("aiSubtitleAsrSettings") || "null");
  } catch {
    saved = null;
  }
  applyAsrSettings(saved || {});
  if (saved?.hfToken) {
    pendingBrowserMigration.add("asr");
    browserCredentials.set("pyannote", { section: "asr", value: saved.hfToken, baseUrl: "", kind: "legacy" });
  }
}

function applyAsrSettings(saved = {}) {
  restoreWhisperSelection(saved.model, { preferLocal: true });
  asrLanguage.value = normalizeAsrLanguage(saved.language);
  if (asrChineseEngine) {
    asrChineseEngine.value = normalizeAsrChineseEngine(saved.chineseEngine);
  }
  if (cohereRetryWindows) cohereRetryWindows.checked = saved.cohereRetryWindows === true;
  savedCohereAsrModelId = normalizeCohereAsrModel(saved.cohereModel);
  if (latestCohereAsrStatus) renderCohereAsrOptions({ preferLocal: true });
  asrDevice.value = normalizeAsrDevice(saved.device);
  cohereDevice.value = normalizeCohereDevice(saved.cohereDevice ?? saved.device);
  asrComputeType.value = normalizeAsrComputeType(saved.computeType);
  asrVadFilter.value = normalizeAsrVadFilter(saved.vadFilter);
  asrVadThreshold.value = String(normalizeAsrVadThreshold(saved.vadThreshold));
  asrVadMethod.value = normalizeAsrVadMethod(saved.vadMethod);
  asrVadSilence.value = String(normalizeAsrVadSilence(saved.vadSilenceMs));
  asrWordTimestamps.value = normalizeAsrWordTimestamps(saved.wordTimestamps);
  asrDenoiseMode.value = normalizeAsrDenoiseMode(saved.denoiseMode);
  if (asrDiarize) {
    asrDiarize.checked = saved.diarize !== false;
  }
  if (asrMaxSpeakers) {
    asrMaxSpeakers.value = String(normalizeAsrMaxSpeakers(saved.maxSpeakers));
  }
  if (asrDiarizationEngine) {
    asrDiarizationEngine.value = normalizeAsrDiarizationEngine(saved.diarizationEngine);
  }
  if (asrDiarizeDevice) {
    asrDiarizeDevice.value = normalizeAsrDiarizeDevice(saved.diarizeDevice);
  }
  if (asrHfToken && typeof saved.hfToken === "string") {
    asrHfToken.value = saved.hfToken;
  }
  updateDiarizationEngineUi();
  updateAsrEngineUi();
}

function saveAsrSettings() {
  storeBrowserAsrSettings();
  scheduleAppSettingsSave();
  renderEnvironment();
}

function getAsrSettings() {
  return {
    model: normalizeAsrModel(asrModel.value || preferredWhisperId),
    language: normalizeAsrLanguage(asrLanguage.value),
    chineseEngine: normalizeAsrChineseEngine(asrChineseEngine && asrChineseEngine.value),
    cohereModel: getSelectedCohereAsrModelId(),
    cohereRetryWindows: cohereRetryWindows?.checked === true,
    cohereDevice: normalizeCohereDevice(cohereDevice.value),
    device: normalizeAsrDevice(asrDevice.value),
    computeType: normalizeAsrComputeType(asrComputeType.value),
    vadFilter: normalizeAsrVadFilter(asrVadFilter.value),
    vadThreshold: normalizeAsrVadThreshold(asrVadThreshold.value),
    vadMethod: normalizeAsrVadMethod(asrVadMethod.value),
    vadSilenceMs: normalizeAsrVadSilence(asrVadSilence.value),
    wordTimestamps: normalizeAsrWordTimestamps(asrWordTimestamps.value),
    denoiseMode: normalizeAsrDenoiseMode(asrDenoiseMode.value),
    diarize: asrDiarize ? asrDiarize.checked : true,
    maxSpeakers: normalizeAsrMaxSpeakers(asrMaxSpeakers && asrMaxSpeakers.value),
    diarizationEngine: normalizeAsrDiarizationEngine(asrDiarizationEngine && asrDiarizationEngine.value),
    diarizeDevice: normalizeAsrDiarizeDevice(asrDiarizeDevice && asrDiarizeDevice.value),
    sessionOnlyHfToken: true,
    hfToken: asrHfToken ? asrHfToken.value.trim() : ""
  };
}

function normalizeAsrDiarizationEngine(value) {
  return value === "pyannote" ? "pyannote" : "funasr";
}

function normalizeAsrDiarizeDevice(value) {
  return ["auto", "cpu", "cuda"].includes(value) ? value : "auto";
}

function normalizeAsrMaxSpeakers(value) {
  const number = Math.round(Number(value));
  // Default 0 = fully automatic (the script retries with an oracle count when
  // auto collapses to a single speaker on long audio).
  return number === 0 || (number >= 2 && number <= 12) ? number : 0;
}

function modelDiskState(model) {
  return model?.downloaded ? "已下载" : model?.partialBytes ? "部分下载" : "未下载";
}

function asrModelOptionLabel(model) {
  const label = model.recommended ? `${model.label}（推荐）` : model.label;
  const size = model.size?.replace(/^~/, "约 ");
  return [label, size, modelDiskState(model)].filter(Boolean).join(" · ");
}

function normalizeAsrModel(value) {
  const allowed = new Set(["tiny", "base", "small", "medium", "large-v2", "large-v3"]);
  return allowed.has(value) ? value : "tiny";
}

function normalizeAsrLanguage(value) {
  const allowed = new Set(["auto", "zh", "en", "ja", "ko"]);
  return allowed.has(value) ? value : "auto";
}

function isCurrentAsrEngine(value) {
  return ["whisper", "cohere", "funasr"].includes(value);
}

function normalizeAsrChineseEngine(value) {
  return isCurrentAsrEngine(value) ? value : "whisper";
}

function normalizeCohereAsrModel(value) {
  const allowed = new Set(["cohere-2-q5_k", "cohere-2-q4_k", "cohere-2-nano-q8_0"]);
  return allowed.has(value) ? value : "";
}

function normalizeCohereDevice(value) {
  return ["gpu", "cpu"].includes(value) ? value : "auto";
}

function normalizeAsrDevice(value) {
  const allowed = new Set(["auto", "cpu", "cuda"]);
  return allowed.has(value) ? value : "auto";
}

function normalizeAsrComputeType(value) {
  const allowed = new Set(["auto", "int8", "float16", "float32"]);
  return allowed.has(value) ? value : "auto";
}

function normalizeAsrVadFilter(value) {
  return value === "off" ? "off" : "on";
}

function normalizeAsrVadThreshold(value) {
  const number = Number(value);
  const allowed = [0.3, 0.35, 0.4, 0.45, 0.5];
  return allowed.includes(number) ? number : 0.4;
}

function normalizeAsrVadMethod() {
  return "silero_v4";
}

function normalizeAsrVadSilence(value) {
  const number = Number(value);
  return [500, 700, 1000, 1500].includes(number) ? number : 500;
}

function normalizeAsrWordTimestamps(value) {
  return value === "off" ? "off" : "on";
}

function normalizeAsrDenoiseMode(value) {
  return value === "mdx-net" ? "mdx-net" : "off";
}

function resetDeleteAsrConfirm() {
  if (pendingDeleteAsrModel) asrModelStatus.textContent = "";
  pendingDeleteAsrModel = "";
  if (pendingDeleteAsrTimer) {
    window.clearTimeout(pendingDeleteAsrTimer);
    pendingDeleteAsrTimer = null;
  }
  deleteAsrModelButton.textContent = "删除模型";
}

function selectedWhisperModel() {
  return whisperModels?.find(model => model.id === asrModel.value);
}

function whisperModelReady() {
  return !asrModelCheckFailed && Boolean(selectedWhisperModel()?.downloaded);
}

function whisperModelProblem() {
  if (asrModelCheckFailed) return "无法检测 Whisper 模型，请刷新模型列表。";
  const model = selectedWhisperModel();
  return model ? `请下载 Whisper ${model.label}，或选择已下载的模型。` : "请先选择并下载 Whisper 模型。";
}

// On startup a saved ID can be a legacy default or a removed model. Once
// the picker is in use, keep its exact selection even during a refresh.
function chooseAsrModel(models, preferredId, { preferLocal = false } = {}) {
  const preferred = models.find(model => model.id === preferredId);
  if (preferred && (!preferLocal || preferred.downloaded)) return preferred;
  return models.find(model => model.downloaded) || preferred
    || models.find(model => model.recommended) || models[0];
}

function restoreWhisperSelection(id, options) {
  if (id) preferredWhisperId = normalizeAsrModel(id);
  if (!whisperModels) return;
  const selected = chooseAsrModel(whisperModels, preferredWhisperId, options);
  asrModel.value = selected?.id || "";
  preferredWhisperId = asrModel.value;
  resetDeleteAsrConfirm();
  resetWhisperDownloadStatus();
  updateAsrSelectionStatus();
}

function updateAsrSelectionStatus() {
  const model = selectedWhisperModel();
  const unavailable = whisperModelBusy || !model || asrModelCheckFailed;
  asrModel.disabled = unavailable;
  refreshAsrModelsButton.disabled = whisperModelBusy;
  downloadAsrButton.hidden = Boolean(model?.downloaded);
  downloadAsrButton.disabled = unavailable || downloadAsrButton.hidden;
  deleteAsrModelButton.hidden = !model?.downloaded;
  deleteAsrModelButton.disabled = unavailable || deleteAsrModelButton.hidden;
  if (!unavailable && !model.downloaded && model.partialBytes) {
    downloadAsrButton.textContent = "继续下载";
    setState(whisperDownloadStatus, "已下载 " + cudaSize(model.partialBytes) + "，可继续下载。");
  }
  restoreDownloadControls(downloadAsrButton, model?.downloaded);
  renderEnvironment();
}

async function refreshAsrModels(models) {
  const request = ++whisperListRequest;
  resetDeleteAsrConfirm();
  refreshXxlEngineStatus();
  asrModelStatus.textContent = "正在检查本机模型…";
  try {
    if (!models) {
      const response = await fetch("/api/asr-models");
      const result = await response.json();
      if (!response.ok || result?.ok === false) throw new Error(result?.error || "检查模型失败");
      models = result.models;
    }
    if (request !== whisperListRequest) return;
    if (!Array.isArray(models)) throw new Error("模型列表无效，请重试。");
    const preferLocal = !whisperModels?.length;
    whisperModels = models;
    asrModelCheckFailed = false;
    asrModel.innerHTML = "";
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = asrModelOptionLabel(model);
      asrModel.append(option);
    }
    asrModelStatus.textContent = models.length ? "" : "未找到可用模型，请刷新列表。";
    restoreWhisperSelection(preferredWhisperId, { preferLocal });
  } catch (error) {
    if (request !== whisperListRequest) return;
    asrModelStatus.textContent = formatFetchError(error);
    asrModelCheckFailed = true;
    whisperModels = null;
    asrModel.innerHTML = "";
    asrModel.value = "";
    updateAsrSelectionStatus();
  }
}

async function deleteSelectedAsrModel() {
  resetWhisperDownloadStatus();
  const model = asrModel.value;
  if (!whisperModelReady() || whisperModelBusy) {
    asrModelStatus.textContent = "\u6ca1\u6709\u53ef\u5220\u9664\u7684\u672c\u5730\u6a21\u578b";
    return;
  }

  if (pendingDeleteAsrModel !== model) {
    pendingDeleteAsrModel = model;
    deleteAsrModelButton.textContent = "再次点击确认删除";
    asrModelStatus.textContent = `再次点击删除按钮，将删除本地 Whisper ${model}`;
    deleteAsrModelButton.blur();
    if (pendingDeleteAsrTimer) {
      window.clearTimeout(pendingDeleteAsrTimer);
    }
    pendingDeleteAsrTimer = window.setTimeout(resetDeleteAsrConfirm, 5000);
    return;
  }

  resetDeleteAsrConfirm();
  whisperModelBusy = true;
  updateAsrSelectionStatus();
  const controller = beginUtilityProgress(`Whisper ${model}`, `\u6b63\u5728\u5220\u9664\u672c\u5730\u6a21\u578b ${model}`, 20, 70);
  asrModelStatus.textContent = `\u6b63\u5728\u5220\u9664 ${model}`;

  try {
    const response = await fetch("/api/asr-models/delete", {
      method: "POST",
      headers: getTaskHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ model }),
      signal: controller.signal
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u5220\u9664\u5931\u8d25");
    }

    finishUtilityProgress(`Whisper ${model}`, result.deleted ? "\u672c\u5730\u6a21\u578b\u5df2\u5220\u9664" : "\u672c\u5730\u6a21\u578b\u4e0d\u5b58\u5728", true);
    preferredWhisperId = "";
  } catch (error) {
    if (isAbortError(error)) {
      asrModelStatus.textContent = text.cancelled;
      finishUtilityProgress(text.cancelled, "\u6a21\u578b\u5220\u9664\u5df2\u505c\u6b62", false);
      return;
    }
    const message = formatFetchError(error);
    asrModelStatus.textContent = message;
    finishUtilityProgress(`Whisper ${model}`, message, false);
  } finally {
    await refreshAsrModels();
    whisperModelBusy = false;
    updateAsrSelectionStatus();
    if (whisperModelReady()) saveAsrSettings();
  }
}

function resetWhisperDownloadStatus() {
  downloadAsrButton.textContent = "下载";
  setState(whisperDownloadStatus, "");
}

async function downloadSelectedAsrModel() {
  if (downloadAsrButton.disabled || whisperModelBusy || whisperModelReady()) return;
  const model = asrModel.value;
  const title = "Whisper " + model;
  if (!model || activeTaskController || batchActive) {
    setState(whisperDownloadStatus, !model ? "请先选择要下载的模型" : "请等当前任务完成或停止后再下载", "error");
    return;
  }

  // The same weights work on CPU and CUDA. Check GPU readiness at recognition time.
  preferredWhisperId = model;
  return startDownload({
    buttons: [downloadAsrButton], status: whisperDownloadStatus, title,
    picker: asrModel, modelId: model, preparing: title + " · 正在准备识别环境，首次使用可能需要几分钟。",
    url: "/api/asr-models/download", payload: {
      model, device: normalizeAsrDevice(asrDevice.value), computeType: normalizeAsrComputeType(asrComputeType.value)
    },
    setBusy(busy) {
      whisperModelBusy = busy;
      downloadAsrButton.textContent = "下载";
      updateAsrSelectionStatus();
    },
    async success(result) {
      if (!result.ok) throw new Error("模型服务未返回成功结果");
      await refreshAsrModels(result.models);
      if (asrModel.value !== model || !whisperModelReady()) {
        setState(whisperDownloadStatus, title + " 已下载，请刷新模型列表后选择。");
        return;
      }
      saveAsrSettings();
      const recovery = result.retryCount > 0 ? `，自动重试 ${result.retryCount} 次后校验通过` : "";
      setState(whisperDownloadStatus, title + " 已下载并选为识别模型" + recovery, "ok");
    }
  });
}

async function installDenoiseDependency() {
  const confirmed = await showAppConfirm({
    title: "\u5b89\u88c5 MDX-Net \u964d\u566a",
    message: "MDX-Net \u4f1a\u5b89\u88c5 audio-separator \u53ca\u5176\u4f9d\u8d56\u3002",
    detail: "\u8fd9\u53ef\u80fd\u9700\u8981\u51e0\u5206\u949f\uff0c\u5e76\u5360\u7528\u8f83\u591a\u78c1\u76d8\u7a7a\u95f4\u3002",
    primaryText: "\u5f00\u59cb\u5b89\u88c5",
    secondaryText: "\u53d6\u6d88",
    tone: "warning"
  });
  if (!confirmed) {
    return;
  }

  installDenoiseButton.disabled = true;
  const controller = beginUtilityProgress("MDX-Net", "\u6b63\u5728\u5b89\u88c5 audio-separator\uff0c\u8bf7\u7a0d\u5019", 12, 88);
  denoiseStatus.textContent = "MDX-Net \u72b6\u6001\uff1a\u6b63\u5728\u5b89\u88c5";
  try {
    const response = await fetch("/api/denoise-install", { method: "POST", signal: controller.signal });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "MDX-Net \u5b89\u88c5\u5931\u8d25");
    }
    asrDenoiseMode.value = "mdx-net";
    denoiseInstalled = true;
    denoiseStatus.textContent = "MDX-Net \u72b6\u6001\uff1a\u5df2\u5b89\u88c5";
    finishUtilityProgress("MDX-Net", "audio-separator \u5b89\u88c5\u5b8c\u6210", true);
    saveAsrSettings();
    updateAudioStage();
  } catch (error) {
    if (isAbortError(error)) {
      denoiseStatus.textContent = "MDX-Net \u72b6\u6001\uff1a\u5df2\u505c\u6b62";
      finishUtilityProgress(text.cancelled, "audio-separator \u5b89\u88c5\u5df2\u505c\u6b62", false);
      return;
    }
    const message = formatFetchError(error);
    denoiseStatus.textContent = `MDX-Net 安装失败，${message}`;
    finishUtilityProgress("MDX-Net", message, false);
  } finally {
    installDenoiseButton.disabled = false;
  }
}

function updateDenoiseUi() {
  const enabled = usesWhisper() && asrDenoiseMode.value === "mdx-net";
  denoiseAction.classList.toggle("hidden", !enabled);
}

function clearTranslationAndExportState() {
  currentTranslatedFile = null;
  currentBilingualFile = null;
  currentTranslatedAssFile = null;
  currentBilingualAssFile = null;
  currentTranslatedVttFile = null;
  currentBilingualVttFile = null;
  currentStyledSubtitleFile = null;
  currentExportFile = null;
  resultList.innerHTML = "";
  subtitleDownloadSection.classList.add("hidden");
  subtitleDownloadSelect.innerHTML = "";
  updateSubtitleDownloadButton();
  renderResultFiles();
}

async function refreshDenoiseStatus() {
  updateDenoiseUi();
  if (!denoiseStatus) {
    return;
  }

  denoiseStatus.textContent = "MDX-Net \u72b6\u6001\uff1a\u68c0\u6d4b\u4e2d";
  try {
    const response = await fetch("/api/denoise-status");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "\u68c0\u6d4b\u5931\u8d25");
    }
    denoiseInstalled = Boolean(result.installed);
    denoiseStatus.textContent = denoiseInstalled
      ? "MDX-Net \u72b6\u6001\uff1a\u5df2\u5b89\u88c5"
      : "MDX-Net \u72b6\u6001\uff1a\u672a\u5b89\u88c5";
  } catch (error) {
    denoiseInstalled = false;
    denoiseStatus.textContent = `MDX-Net 状态：${formatFetchError(error)}`;
  }
  renderEnvironment();
}

async function refreshLlmModels() {
  const settings = getModelSettings();
  const revision = modelSettingsRevision;
  const configProblem = getModelConfigProblem(settings, { allowMissingModel: true });
  if (configProblem) {
    lastLlmConfigError = configProblem;
    settingsStatus.textContent = configProblem;
    updateLlmConfigAlert(configProblem);
    return;
  }

  refreshLlmModelsButton.disabled = true;
  refreshLlmModelsButton.textContent = "\u83b7\u53d6\u4e2d";
  settingsStatus.textContent = "\u6b63\u5728\u83b7\u53d6\u670d\u52a1\u5546\u6a21\u578b\u5217\u8868";
  try {
    const response = await fetch("/api/llm-models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ llmConfig: settings })
    });
    const result = await response.json();
    if (revision !== modelSettingsRevision) return;
    if (!response.ok) {
      throw new Error(result.error || "\u83b7\u53d6\u6a21\u578b\u5217\u8868\u5931\u8d25");
    }

    const models = result.models || [];
    renderLlmModelOptions(models);
    const availableModelIds = new Set(models.map((model) => model.id));
    if (models.length && (!llmModel.value || !availableModelIds.has(llmModel.value))) {
      llmModel.value = models[0].id;
    }
    showLlmModelSuggestions();
    saveModelSettings();
    lastLlmConfigError = "";
    settingsStatus.textContent = `\u5df2\u83b7\u53d6 ${models.length} \u4e2a\u6a21\u578b`;
    updateLlmConfigAlert(
      models.length
        ? "\u5df2\u83b7\u53d6\u53ef\u7528\u6a21\u578b\uff0c\u53ef\u76f4\u63a5\u4ece Model \u4e0b\u62c9\u5efa\u8bae\u4e2d\u9009\u62e9\u3002"
        : "\u672a\u83b7\u53d6\u5230\u6a21\u578b\uff0c\u8bf7\u68c0\u67e5 API Key \u548c Base URL\u3002",
      models.length ? "ok" : "error"
    );
  } catch (error) {
    if (revision !== modelSettingsRevision) return;
    lastLlmConfigError = formatFetchError(error);
    settingsStatus.textContent = lastLlmConfigError;
    updateLlmConfigAlert();
  } finally {
    refreshLlmModelsButton.disabled = false;
    refreshLlmModelsButton.textContent = "\u83b7\u53d6\u6a21\u578b";
  }
}

function renderLlmModelOptions(models = []) {
  llmAvailableModels = models
    .filter((model) => model && model.id)
    .map((model) => ({
      id: String(model.id),
      label: String(model.label || model.id)
    }));
  llmModelOptions.innerHTML = "";
  for (const model of llmAvailableModels) {
    const option = document.createElement("option");
    option.value = model.id;
    option.label = model.label || model.id;
    llmModelOptions.append(option);
  }
  renderLlmModelSuggestionList();
}

function clearLlmModelOptions() {
  llmAvailableModels = [];
  if (llmModelOptions) {
    llmModelOptions.innerHTML = "";
  }
  hideLlmModelSuggestions();
}

function showLlmModelSuggestions() {
  renderLlmModelSuggestionList();
  if (!llmModelSuggestions || llmAvailableModels.length === 0) {
    return;
  }
  llmModelSuggestions.classList.remove("hidden");
}

function hideLlmModelSuggestions() {
  llmModelSuggestions?.classList.add("hidden");
}

function renderLlmModelSuggestionList() {
  if (!llmModelSuggestions) {
    return;
  }

  llmModelSuggestions.innerHTML = "";
  if (llmAvailableModels.length === 0) {
    llmModelSuggestions.classList.add("hidden");
    return;
  }

  const keyword = llmModel.value.trim().toLowerCase();
  const models = keyword
    ? llmAvailableModels.filter((model) => `${model.id} ${model.label}`.toLowerCase().includes(keyword))
    : llmAvailableModels;
  const fragment = document.createDocumentFragment();
  for (const model of models) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "model-suggestion";
    option.innerHTML = `<strong>${escapeHtml(model.id)}</strong><span>${escapeHtml(model.label)}</span>`;
    option.addEventListener("click", () => {
      llmModel.value = model.id;
      hideLlmModelSuggestions();
      saveModelSettings();
    });
    fragment.append(option);
  }

  if (models.length === 0) {
    const empty = document.createElement("div");
    empty.className = "model-suggestion-empty";
    empty.textContent = "\u6ca1\u6709\u5339\u914d\u7684\u6a21\u578b";
    fragment.append(empty);
  }
  llmModelSuggestions.append(fragment);
}

async function validateDenoiseSelection() {
  if (asrDenoiseMode.value !== "mdx-net") {
    return true;
  }

  await refreshDenoiseStatus();
  if (denoiseInstalled) {
    return true;
  }

  setWorkflowView("extract", { skipScroll: true });
  taskDetail.textContent = "\u5df2\u9009\u62e9 MDX-Net\uff0c\u4f46\u5f53\u524d\u73af\u5883\u672a\u5b89\u88c5 audio-separator\u3002\u8bf7\u70b9\u51fb\u201c\u5b89\u88c5 MDX-Net\u201d\u540e\u518d\u8bc6\u522b\uff0c\u6216\u5148\u5c06\u97f3\u9891\u964d\u566a\u6539\u4e3a\u5173\u95ed\u3002";
  return false;
}

async function refreshCudaStatus() {
  if (installingCuda) return latestCudaStatus;
  checkingCuda = true;
  renderEnvironment();
  cudaStatus.textContent = "\u6b63\u5728\u68c0\u67e5 CUDA \u548c NVIDIA \u663e\u5361";
  headerGpuStatus.textContent = "\u68c0\u6d4b\u4e2d";
  headerCudaStatus.textContent = "\u68c0\u6d4b\u4e2d";
  checkCudaButton.disabled = true;
  headerCheckCudaButton.disabled = true;
  try {
    const response = await fetch("/api/cuda-status");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "CUDA \u68c0\u67e5\u5931\u8d25");
    }

    latestCudaStatus = result;
    applyCudaSupportUi(result.supported !== false);
    if (result.supported === false) {
      cudaStatus.textContent = result.cudaRuntimeMessage;
      headerGpuStatus.textContent = "\u4e0d\u9002\u7528";
      headerCudaStatus.textContent = "\u4e0d\u9002\u7528";
      return result;
    }
    const parts = [];
    parts.push(result.hasNvidiaGpu ? `NVIDIA: ${result.gpuName || "\u5df2\u68c0\u6d4b\u5230"}` : "\u672a\u68c0\u6d4b\u5230 NVIDIA \u663e\u5361");
    parts.push(result.cudaInstalled ? `CUDA: ${result.cudaVersion || "\u8fd0\u884c\u5e93\u5df2\u5c31\u7eea"}` : "\u672a\u5b89\u88c5 CUDA 12 \u8fd0\u884c\u5e93");
    if (!result.cudaInstalled && result.hasNvidiaGpu) {
      parts.push("\u53ef\u70b9\u51fb\u5b89\u88c5 CUDA \u4ee5\u542f\u7528 GPU \u8bed\u97f3\u8bc6\u522b");
    }
    if (result.cudaInstalled && result.hasNvidiaGpu && !result.cudaRuntimeReady) {
      parts.push(result.cudaRuntimeMessage || "\u7f3a\u5c11 faster-whisper \u9700\u8981\u7684 CUDA 12 \u8fd0\u884c\u5e93");
    }
    cudaStatus.textContent = parts.join(" / ");
    headerGpuStatus.textContent = result.hasNvidiaGpu ? result.gpuName || "\u5df2\u68c0\u6d4b\u5230" : "\u672a\u68c0\u6d4b\u5230";
    headerCudaStatus.textContent = result.cudaInstalled
      ? result.cudaRuntimeReady
        ? result.cudaVersion || "\u5df2\u5b89\u88c5"
        : `\u4e0d\u5339\u914d\uff0c\u9700\u5b89\u88c5 CUDA 12 \u8fd0\u884c\u5e93`
      : "\u672a\u5b89\u88c5";
    installCudaButton.disabled = (result.cudaInstalled && result.cudaRuntimeReady) || !result.hasNvidiaGpu;
    headerInstallCudaButton.disabled = (result.cudaInstalled && result.cudaRuntimeReady) || !result.hasNvidiaGpu;
    installCudaButton.title = result.hasNvidiaGpu ? "\u4e3a\u672c\u7a0b\u5e8f\u7684 Python \u73af\u5883\u5b89\u88c5 CUDA 12 \u8fd0\u884c\u5e93\uff0c\u4e0d\u4fee\u6539\u7cfb\u7edf CUDA" : "\u672a\u68c0\u6d4b\u5230 NVIDIA \u663e\u5361";
    headerInstallCudaButton.title = installCudaButton.title;
    if (result.cudaRuntimeReady) {
      cudaTransferState = { phase: "idle" };
    } else if (["idle", "done", "cached"].includes(cudaTransferState.phase)) {
      cudaTransferState = result.download?.bytes
        ? { ...result.download, phase: result.download.bytes === result.download.totalBytes ? "cached" : "stopped" }
        : { phase: "idle" };
    }
    renderCudaTransfer(false);
    return result;
  } catch (error) {
    latestCudaStatus = null;
    cudaStatus.textContent = formatFetchError(error);
    headerGpuStatus.textContent = "\u68c0\u6d4b\u5931\u8d25";
    headerCudaStatus.textContent = "\u68c0\u6d4b\u5931\u8d25";
    installCudaButton.disabled = true;
    headerInstallCudaButton.disabled = true;
    return null;
  } finally {
    checkingCuda = false;
    renderEnvironment();
    checkCudaButton.disabled = false;
    headerCheckCudaButton.disabled = false;
  }
}

// macOS has no NVIDIA CUDA: drop the CUDA choices and install buttons
// instead of showing them as "missing".
function applyCudaSupportUi(supported) {
  installCudaButton.hidden = !supported;
  headerInstallCudaButton.hidden = !supported;
  for (const select of [asrDevice, asrDiarizeDevice]) {
    const option = select?.querySelector('option[value="cuda"]');
    if (!option) {
      continue;
    }
    option.hidden = option.disabled = !supported;
    if (!supported && select.value === "cuda") {
      select.value = "auto";
      select.dispatchEvent(new Event("change"));
    }
  }
}

function cudaPhaseText(phase) {
  return ({
    cached: "已缓存，待校验", prepare: "准备下载", download: "下载中", retry: "自动续传", verify: "正在校验",
    install: "安装中", check: "检测中", paused: "已暂停", stopped: "已停止",
    failed: "未完成", done: "已就绪"
  })[phase] || "CUDA";
}

function cudaSize(bytes) {
  return bytes >= 1024 ** 3 ? (bytes / 1024 ** 3).toFixed(2) + " GB" : formatBytes(bytes || 0);
}

function renderCudaTransfer(dock = true) {
  const { phase, bytes = 0, totalBytes = 0, speed, label, detail, retries, fileBytes, fileTotalBytes } = cudaTransferState;
  const locked = phase === "install" || phase === "check";
  const canPause = installingCuda && !locked;
  const resumable = ["paused", "stopped", "failed"].includes(phase);
  const title = cudaPhaseText(phase);
  const percent = totalBytes ? Math.min(100, Math.floor(bytes * 100 / totalBytes)) : 0;
  const amount = totalBytes ? `${cudaSize(bytes)} / ${cudaSize(totalBytes)}` : "";
  const rate = phase === "download" && speed > 0 ? cudaSize(speed) + "/s" : "";
  const file = fileTotalBytes && (canPause || resumable)
    ? `${label}（${cudaSize(fileBytes)} / ${cudaSize(fileTotalBytes)}）` : "";
  const action = phase === "failed" ? "重试" : resumable ? "继续" : "暂停";
  const busy = cudaControlPending || locked;
  const available = latestCudaStatus?.hasNvidiaGpu && !cudaReady();
  if (phase !== "idle" && latestCudaStatus?.hasNvidiaGpu) {
    cudaStatus.textContent = latestCudaStatus.gpuName || "已检测到 NVIDIA 显卡";
  }
  installCudaButton.textContent = locked ? title : canPause || resumable ? action : cudaReady() ? "已安装" : phase === "cached" ? "校验并安装" : "安装 CUDA";
  headerInstallCudaButton.textContent = locked ? title : canPause || resumable ? action + " CUDA" : cudaReady() ? "CUDA 已就绪" : "安装 CUDA";
  installCudaButton.disabled = headerInstallCudaButton.disabled = busy || (!canPause && !available);
  if (canPause || resumable) {
    installCudaButton.title = headerInstallCudaButton.title = action + " CUDA 下载，保留已下载的文件";
  }
  for (const stop of [cudaStopButton, headerCudaStopButton]) {
    stop.classList.toggle("hidden", !canPause);
    stop.disabled = cudaControlPending;
  }
  checkCudaButton.disabled = headerCheckCudaButton.disabled = installingCuda;
  syncDownloadButtons();
  cudaTransfer.classList.toggle("hidden", phase === "idle");
  cudaTransfer.dataset.phase = phase;
  cudaTransferTitle.textContent = [title, file].filter(Boolean).join(" · ");
  cudaTransferPercent.textContent = totalBytes ? percent + "%" : "";
  cudaTransferBar.value = percent;
  cudaTransferBar.hidden = !totalBytes;
  cudaTransferInfo.textContent = [amount, rate, retries ? `自动重试 ${retries} 次` : ""].filter(Boolean).join(" · ");
  const note = phase === "cached" ? "已找到三个组件，将先校验本地文件，再离线安装。"
    : phase === "download" ? "连接中断会自动续传，暂停或停止均保留进度。"
    : phase === "paused" || phase === "stopped" ? "已保留进度，点击「继续」从断点下载。"
      : detail || "";
  if (cudaTransferNote.textContent !== note) cudaTransferNote.textContent = note;
  if (!dock) return;

  renderDownloadDock(action, canPause, resumable, busy);
  taskName.textContent = "CUDA 运行库";
  taskStatus.textContent = title + (totalBytes && !locked && phase !== "done" ? " " + percent + "%" : "");
  taskDetail.textContent = phase === "download" || resumable && phase !== "failed"
    ? [label, amount, rate].filter(Boolean).join(" · ") || note : note;
  taskDetail.title = taskDetail.textContent;
  progressBar.style.width = percent + "%";
  renderEnvironment();
}

function cudaPrimaryAction() {
  if (installingCuda) return interruptCuda("pause");
  return installCudaToolkit();
}

async function interruptCuda(action) {
  if (!installingCuda || cudaControlPending || ["install", "check"].includes(cudaTransferState.phase)) return;
  const taskId = activeTaskId;
  const pending = cudaInstallPromise;
  cudaControlPending = true;
  renderCudaTransfer();
  try {
    const response = await fetch("/api/tasks/cancel", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ taskId, cudaAction: action })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "控制请求失败，请重试。");
    // The original POST resolves only after the server has closed the part file.
    await pending;
  } catch (error) {
    if (activeTaskId === taskId) appendTaskLogLine(formatFetchError(error));
  } finally {
    cudaControlPending = false;
    if (activeTaskId === taskId) renderCudaTransfer();
  }
}

async function installCudaToolkit() {
  if (activeTaskController || batchActive) {
    cudaStatus.textContent = "请等当前任务完成或停止后再安装 CUDA。";
    return;
  }
  if (!["paused", "stopped", "failed"].includes(cudaTransferState.phase)) {
    const size = latestCudaStatus?.download?.totalBytes;
    const confirmed = await showAppConfirm({
      title: "安装 CUDA 12 运行库",
      message: cudaTransferState.phase === "cached" ? "已找到 NVRTC、cuBLAS 和 cuDNN。将先校验缓存，缺失或损坏的组件会重新下载。"
        : size ? `下载 NVRTC、cuBLAS 和 cuDNN，共约 ${cudaSize(size)}。校验通过后自动安装。`
        : "将为本程序的 Python 环境安装 CUDA 12 运行库。",
      detail: "只安装到应用环境，保留系统原有 CUDA。下载时可暂停或停止，进度会保留。离线安装开始后请等待完成。",
      primaryText: "开始安装", secondaryText: "取消", tone: "warning"
    });
    if (!confirmed || activeTaskController || batchActive) return;
  }
  installingCuda = true;
  const { bytes = 0, totalBytes = latestCudaStatus?.download?.totalBytes } = cudaTransferState;
  cudaTransferState = { phase: "prepare", bytes, totalBytes, detail: "正在检查已下载的组件…" };
  const controller = beginUtilityProgress("CUDA 运行库", cudaTransferState.detail, 0, 0, progress => {
    if (progress.source !== "cuda" || progress.terminal) return;
    cudaTransferState = progress;
    renderCudaTransfer();
  });
  renderCudaTransfer();
  cudaInstallPromise = runCudaInstall(controller);
  return cudaInstallPromise;
}

async function runCudaInstall(controller) {
  let result;
  try {
    const response = await fetch("/api/cuda-install", { method: "POST", headers: getTaskHeaders(), signal: controller.signal });
    result = await response.json();
    if (result.phase === "paused" || result.phase === "stopped") {
      cudaTransferState = { ...cudaTransferState, ...result.progress, phase: result.phase };
      return;
    }
    if (!response.ok || !result.status?.cudaRuntimeReady) throw new Error(result.error || "CUDA 运行库未通过检测。");
    latestCudaStatus = result.status;
    cudaTransferState = { phase: "done", bytes: cudaTransferState.totalBytes, totalBytes: cudaTransferState.totalBytes,
      retries: cudaTransferState.retries, detail: "CUDA 12 运行库已就绪。" };
    cudaStatus.textContent = result.status.gpuName || "NVIDIA CUDA 可用";
    headerCudaStatus.textContent = result.status.cudaVersion || "已就绪";
  } catch (error) {
    cudaTransferState = { ...cudaTransferState, ...result?.progress, phase: "failed", detail: formatFetchError(error) };
  } finally {
    installingCuda = false;
    cudaControlPending = false;
    cudaInstallPromise = null;
    const ownsDock = activeTaskController === controller;
    if (ownsDock) endTask(controller);
    renderCudaTransfer(ownsDock);
    renderEnvironment();
  }
}

async function validateCudaSelection() {
  if (asrDevice.value !== "cuda") {
    return true;
  }

  const status = latestCudaStatus || (await refreshCudaStatus());
  if (status?.hasNvidiaGpu && status?.cudaInstalled && status?.cudaRuntimeReady) {
    return true;
  }

  const reason = status?.hasNvidiaGpu
    ? status?.cudaInstalled
      ? (status.cudaRuntimeMessage || "\u5df2\u5b89\u88c5 CUDA\uff0c\u4f46\u7f3a\u5c11 faster-whisper \u9700\u8981\u7684 CUDA 12 \u8fd0\u884c\u5e93")
      : "\u5df2\u68c0\u6d4b\u5230 NVIDIA \u663e\u5361\uff0c\u4f46\u672a\u5b89\u88c5 CUDA 12 \u8fd0\u884c\u5e93"
    : "\u672a\u68c0\u6d4b\u5230 NVIDIA \u663e\u5361";
  cudaStatus.textContent = `${reason}\uff0c\u4e0d\u80fd\u4f7f\u7528 NVIDIA CUDA`;
  return false;
}

function loadModelSettings() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem("aiSubtitleModelSettings") || "null");
  } catch {
    saved = null;
  }
  if (saved) {
    const profiles = { ...saved.providerProfiles, [saved.provider || "gemini"]: saved };
    for (const [id, profile] of Object.entries(profiles)) {
      if (profile?.apiKey && Object.hasOwn(providerDefaults, id)) {
        pendingBrowserMigration.add("model");
        browserCredentials.set(id, { section: "model", value: profile.apiKey, kind: "legacy",
          baseUrl: profile.baseUrl || providerDefaults[id].baseUrl });
        profile.sessionOnlyApiKey = true;
      }
    }
  }
  applyModelSettings(saved);
}

async function loadPersistedModelSettings() {
  const revision = modelSettingsRevision;
  try {
    const response = await fetch("/api/model-settings", { signal: AbortSignal.timeout(5000) });
    const result = await response.json();
    if (!response.ok) throw new Error("Settings not available");
    setCredentialWarning("model", result.warning);
    for (const [id, info] of Object.entries(result.credentials || {})) savedCredentials.set(id, info);
    renderCredentialActions("model");
    if (!result.settings) return;
    if (revision !== modelSettingsRevision) {
      // A provider switch is not an edit to the departing profile. Hydrate
      // untouched connections, but leave the user's current selection alone.
      const { provider, apiKey, noApiKey, sessionOnlyApiKey, baseUrl, model, batchSize } = result.settings;
      const disk = { ...result.settings.providerProfiles,
        [provider]: { provider, apiKey, noApiKey, sessionOnlyApiKey, baseUrl, model, batchSize }
      };
      for (const [name, profile] of Object.entries(disk)) {
        if (!Object.hasOwn(providerDefaults, name) || startupProfileEdits.has(name)) continue;
        if (name === displayedModelProvider) applyProviderFields(name, profile);
        else inactiveModelProfiles.set(name, profile);
      }
      updateLlmConfigAlert();
      renderEnvironment();
      return;
    }
    // The two old single-provider stores may have last saved different
    // providers. Prefer the server on conflicts but keep browser-only entries.
    const profiles = Object.fromEntries(inactiveModelProfiles);
    if (localStorage.getItem("aiSubtitleModelSettings")) {
      profiles[displayedModelProvider] = readProviderFields(displayedModelProvider);
    }
    applyModelSettings({
      ...result.settings,
      providerProfiles: { ...profiles, ...result.settings.providerProfiles }
    });
    storeBrowserModelSettings();
  } catch {
    modelLoadFailed = true;
    setCredentialWarning("model", "未能读取翻译设置，已暂停写入以保护原配置。请检查本机配置文件并重新打开应用。");
  } finally {
    startupProfileEdits = null;
    if (saveAfterModelLoad) {
      saveAfterModelLoad = false;
      writeCurrentModelSettings();
    }
  }
}

function applyProviderFields(provider, profile = {}) {
  const defaults = providerDefaults[provider];
  const noApiKey = isModelNoApiKeyEnabled({ provider, noApiKey: profile.noApiKey ?? defaults.noApiKey });
  displayedModelProvider = provider;
  inactiveModelProfiles.delete(provider);
  llmProvider.value = provider;
  if (llmNoApiKey) llmNoApiKey.checked = noApiKey;
  llmApiKey.value = noApiKey ? "" : profile.apiKey || "";
  llmBaseUrl.value = profile.baseUrl || defaults.baseUrl;
  llmModel.value = provider === "gemini" && isLegacyGeminiModelId(profile.model)
    ? defaults.model : profile.model || defaults.model;
  translationBatchSize.value = profile.batchSize || defaults.batchSize || 10;
  if (isLocalModelProvider(provider)) {
    savedLocalLlmModelId = profile.model || "";
    renderLocalLlmOptions(savedLocalLlmModelId);
  }
  updateModelAuthFields();
  updateLlmProviderFields();
  renderCredentialActions("model");
}

function applyModelSettings(saved) {
  const settings = saved || {};
  const provider = Object.hasOwn(providerDefaults, settings.provider) ? settings.provider : "gemini";
  inactiveModelProfiles.clear();
  for (const [name, profile] of Object.entries(settings.providerProfiles || {})) {
    if (Object.hasOwn(providerDefaults, name) && profile && typeof profile === "object") {
      inactiveModelProfiles.set(name, profile);
    }
  }
  applyProviderFields(provider, settings);
  targetLanguage.value = normalizeTargetLanguage(settings.targetLanguage);
  asrCorrectionMode.value = normalizeCorrectionMode(settings.correctionMode);
  correctionProvider.value = Object.hasOwn(providerDefaults, settings.correctionProvider) && settings.correctionProvider !== "local"
    ? settings.correctionProvider : "";
  updateCorrectionFields();
  translationGlossary.value = settings.glossary || "";
  if (llmSkipMusicTranslation) llmSkipMusicTranslation.checked = settings.skipMusicTranslation === true;
  updateLlmConfigAlert();
  renderEnvironment();
}

// Inactive connections are part of the settings store only. Translation,
// correction and connection tests must receive just the active provider.
function modelSettingsSnapshot() {
  const { useSavedApiKey, ...settings } = getModelSettings();
  return { ...settings, correctionProvider: correctionProvider.value || "", providerProfiles: Object.fromEntries(inactiveModelProfiles) };
}

function saveModelSettings() {
  clearTimeout(modelSettingsSaveTimer);
  modelSettingsRevision++;
  writeCurrentModelSettings();
}

function storeBrowserModelSettings() {
  if (pendingBrowserMigration.has("model") || modelLoadFailed) return;
  localStorage.setItem("aiSubtitleModelSettings", JSON.stringify(toLocalModelSettings(modelSettingsSnapshot())));
}

function writeCurrentModelSettings() {
  if (modelLoadFailed) return;
  const settings = modelSettingsSnapshot();
  storeBrowserModelSettings();
  // Avoid having an earlier cloud save finish after a later provider switch.
  if (startupProfileEdits) {
    saveAfterModelLoad = true;
  } else {
    modelSettingsWrite = modelSettingsWrite.then(() => persistSettings("model", "/api/model-settings", settings));
  }
  renderEnvironment();
}

function toLocalModelSettings(settings) {
  const forDisk = (profile) => ({ ...profile, apiKey: "" });
  const stored = { ...forDisk(settings), providerProfiles: {} };
  for (const [provider, profile] of Object.entries(settings.providerProfiles || {})) {
    stored.providerProfiles[provider] = forDisk(profile);
  }
  return stored;
}

function scheduleModelSettingsSave() {
  startupProfileEdits?.add(displayedModelProvider);
  // A delayed write is not another edit. A request started after this
  // keystroke should still complete if the debounce timer fires first.
  modelSettingsRevision++;
  settingsStatus.textContent = "";
  clearTimeout(modelSettingsSaveTimer);
  modelSettingsSaveTimer = setTimeout(writeCurrentModelSettings, 180);
}

async function persistSettings(section, url, settings) {
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ settings }),
      signal: AbortSignal.timeout(15000)
    });
    const result = await response.json();
    setCredentialWarning(section, response.ok ? result.warning : result.error || "无法保存配置。");
    return response.ok && result.ok !== false;
  } catch {
    setCredentialWarning(section, "无法连接本机服务，配置尚未保存。");
    return false;
  }
}

function readProviderFields(provider) {
  const noApiKey = isModelNoApiKeyEnabled({ provider, noApiKey: llmNoApiKey?.checked });
  return {
    provider,
    apiKey: noApiKey ? "" : llmApiKey.value.trim(),
    noApiKey,
    sessionOnlyApiKey: true,
    baseUrl: isLocalModelProvider(provider) ? "" : llmBaseUrl.value.trim(),
    model: isLocalModelProvider(provider) ? getSelectedLocalLlmModelId() : llmModel.value.trim(),
    batchSize: Number(translationBatchSize.value || 10)
  };
}

function getModelSettings() {
  const profile = readProviderFields(llmProvider.value);
  if (!profile.noApiKey && !profile.apiKey && hasSavedCredential(profile.provider, profile.baseUrl)) {
    profile.useSavedApiKey = true;
  }
  return {
    ...profile,
    targetLanguage: normalizeTargetLanguage(targetLanguage.value),
    correctionMode: normalizeCorrectionMode(asrCorrectionMode.value),
    glossary: translationGlossary.value.trim(),
    skipMusicTranslation: Boolean(llmSkipMusicTranslation && llmSkipMusicTranslation.checked)
  };
}

// Snapshot the chosen connection before confirmation. Never send translation
// credentials or the entire inactive profile collection to the corrector.
function correctionSettings(translation) {
  const provider = correctionProvider?.value;
  if (!provider || !Object.hasOwn(providerDefaults, provider) || provider === "local" ||
      provider === translation.provider || translation.correctionMode === "off") return translation;
  const saved = inactiveModelProfiles.get(provider) || {};
  const defaults = providerDefaults[provider];
  const baseUrl = saved.baseUrl || defaults.baseUrl;
  const noApiKey = isModelNoApiKeyEnabled({ provider, noApiKey: saved.noApiKey });
  const apiKey = noApiKey ? "" : saved.apiKey || "";
  return {
    provider, baseUrl, noApiKey, apiKey, model: saved.model || defaults.model,
    useSavedApiKey: !noApiKey && !apiKey && hasSavedCredential(provider, baseUrl),
    targetLanguage: translation.targetLanguage, glossary: translation.glossary,
    batchSize: saved.batchSize || 10, correctionMode: translation.correctionMode
  };
}

function updateCorrectionFields() {
  const source = correctionProvider?.value || llmProvider.value;
  const offline = source === "local";
  asrCorrectionMode.disabled = offline;
  asrCorrectionMode.closest("label")?.classList.toggle("hidden", offline);
  asrCorrectionMode.title = offline ? "离线整理不需要 AI 校正" : "";
  if (!correctionHint) return;
  const model = source === llmProvider.value ? llmModel.value : inactiveModelProfiles.get(source)?.model;
  correctionHint.textContent = offline ? "离线整理保留在本机。要使用其他模型校正，请先在供应商处配置，再选为原文校正模型。"
    : asrCorrectionMode.value === "off" ? "已关闭 AI 校正，保留识别分段。"
    : "校正将发送原文给 " + source + "（" + (model || providerDefaults[source]?.model || "请先配置模型") + "）。使用该供应商已保存的连接。";
}

function correctionDisclosure(profile, local, optional = false) {
  return (optional ? "选择重新校正时，" : "") + "字幕原文将发送给 " + profile.provider +
    "（" + profile.model + "）校正。" + (local ? "翻译在本机完成。" : "译文由所选翻译服务生成。");
}

async function validateCorrectionProfile(profile) {
  const problem = getModelConfigProblem(profile);
  if (!problem) return true;
  await showAppConfirm({title:"校正模型配置不完整", message:profile.provider + " · " + problem,
    detail:"请在翻译设置中切换到该供应商完成配置，再切回翻译模型。也可以改用跟随翻译。",
    primaryText:"知道了",secondaryText:"取消"});
  return false;
}

async function confirmBatchCorrection(profile) {
  if (!await validateCorrectionProfile(profile)) return false;
  return showAppConfirm({title:"确认批量校正",message:correctionDisclosure(profile, isLocalModelProvider(llmProvider.value)),
    primaryText:"继续",secondaryText:"取消"});
}

function isLocalModelProvider(provider) {
  return provider === "local";
}

// ---- Local models (llama.cpp + Hy-MT2, downloaded on demand) ----
function cohereAsrDownloadState(model, runtimeInstalled) {
  if (model && !model.downloaded) {
    return { needed: true, label: model.partialBytes > 0 ? "继续下载" : "下载模型" };
  }
  if (model && !runtimeInstalled) {
    return { needed: true, label: "安装引擎" };
  }
  return { needed: false, label: "下载模型" };
}

function getCohereAsrModels() {
  return Array.isArray(latestCohereAsrStatus?.models) ? latestCohereAsrStatus.models : [];
}

function getSelectedCohereAsrModelId() {
  return cohereAsrModel?.value || savedCohereAsrModelId || latestCohereAsrStatus?.defaultModelId || "";
}

function getCohereAsrModelInfo(modelId = getSelectedCohereAsrModelId()) {
  const models = getCohereAsrModels();
  return models.find((model) => model.id === modelId) || models.find((model) => model.recommended) || models[0] || null;
}

function isCohereAsrSelectedAndSupported() {
  return (
    Boolean(asrChineseEngine && asrChineseEngine.value === "cohere") &&
    COHERE_SUPPORTED_LANGUAGES.has(asrLanguage?.value || "auto")
  );
}

function cohereModelName(model) {
  return model?.label?.split("（")[0].replace(/^Cohere Transcribe 2\.0\s*/, "") || "Transcribe 2.0";
}

function renderCohereAsrOptions({ preferLocal = false } = {}) {
  const models = getCohereAsrModels();
  if (!models.length) return;
  const selected = chooseAsrModel(models, savedCohereAsrModelId, { preferLocal });
  cohereAsrModel.innerHTML = models.map(model => {
    const state = modelDiskState(model);
    const label = [cohereModelName(model), formatLocalLlmSize(model.bytes), model.recommended ? "推荐" : "", state]
      .filter(Boolean).join(" · ");
    return `<option value="${escapeHtml(model.id)}">${escapeHtml(label)}</option>`;
  }).join("");
  cohereAsrModel.value = selected.id;
  savedCohereAsrModelId = cohereAsrModel.value;
}

function cohereGpu() {
  const runtime = latestCohereAsrStatus?.runtime;
  if (!runtime?.installed || runtime.supported === false) return null;
  return runtime.devices?.find(device => device.backend === "vulkan"
    ? runtime.preferredBackend === "vulkan:" + device.index
    : device.backend === "metal" && runtime.preferredBackend === "metal") || null;
}

function cohereGpuProblem() {
  return cohereDevice.value === "gpu" && latestCohereAsrStatus?.runtime?.installed && !cohereGpu()
    ? "未检测到可用的 GPU，请刷新设备或改用自动、CPU。" : "";
}

function renderCohereDevice() {
  const runtime = latestCohereAsrStatus?.runtime;
  const gpu = cohereGpu();
  const option = cohereDevice.querySelector('option[value="gpu"]');
  option.disabled = !gpu;
  option.title = cohereDeviceStatus.title = gpu?.name || "";
  if (gpu) {
    const backend = gpu.backend === "metal" ? "Metal" : "Vulkan";
    const name = gpu.name.replace(/^NVIDIA (?:GeForce )?/i, "")
      .replace(/\s+\((?:NVIDIA|Intel Corporation|AMD)\)$/i, "")
      .replace(/\s+(?:Laptop GPU|Metal GPU)$/i, "").replace(/\((R|TM)\)/gi, "");
    const label = name ? backend + " · " + name : backend;
    option.textContent = "GPU（" + label + "）";
    if (cohereDevice.value !== "cpu") {
      if (gpu.backend === "metal") {
        return setState(cohereDeviceStatus, cohereDevice.value === "gpu"
          ? "识别时检查 Metal，仅使用 GPU，无法加速时停止。"
          : "识别时优先尝试 Metal，无法加速时自动切换到 CPU。");
      }
      const detail = cohereDevice.value === "gpu" ? "仅使用 GPU，失败时停止" : label + "，失败时自动切换到 CPU";
      return setState(cohereDeviceStatus, "GPU 加速已就绪 · " + detail, "ok");
    }
  } else {
    option.textContent = !runtime ? "GPU（检测中）" : "GPU（不可用）";
  }
  if (cohereDevice.value === "cpu") return setState(cohereDeviceStatus, "已选择 CPU，关闭 GPU 加速。");
  if (!runtime) return setState(cohereDeviceStatus, "正在检测 GPU…");
  if (!runtime.installed) return setState(cohereDeviceStatus, "安装 CrispASR 引擎后可检测 GPU。");
  const problem = cohereGpuProblem();
  setState(cohereDeviceStatus, problem || "未检测到可用的 GPU，将使用 CPU。", problem ? "error" : "");
}

function renderCohereAsrStatus() {
  renderCohereDevice();
  renderEnvironment();
  const model = getCohereAsrModelInfo();
  const runtime = latestCohereAsrStatus?.runtime;
  const unsupported = runtime?.supported === false;
  const busy = cohereAsrDownloadInProgress;
  cohereAsrModel.disabled = busy || unsupported || !model;
  refreshCohereAsrButton.disabled = busy;
  if (unsupported || !model) {
    setState(cohereAsrStatus, cohereStatusError || (!latestCohereAsrStatus ? "正在检查本机模型…" :
      unsupported ? "当前平台暂不支持 Cohere。" : "未找到可用模型，请刷新列表。"), cohereStatusError ? "error" : "");
    if (cohereStatusError) setState(cohereDeviceStatus, "GPU 检测失败，请刷新重试。", "error");
    downloadCohereAsrButton.disabled = deleteCohereAsrButton.disabled = true;
    downloadCohereAsrButton.hidden = deleteCohereAsrButton.hidden = true;
    return;
  }
  const download = cohereAsrDownloadState(model, runtime?.installed);
  downloadCohereAsrButton.hidden = !download.needed;
  downloadCohereAsrButton.disabled = busy || !download.needed;
  downloadCohereAsrButton.textContent = busy ? (model.downloaded ? "安装中…" : "下载中…") : download.label;
  deleteCohereAsrButton.hidden = !model.downloaded && !model.partialBytes;
  deleteCohereAsrButton.disabled = busy || deleteCohereAsrButton.hidden;
  deleteCohereAsrButton.textContent = model.downloaded ? "删除模型" : "删除残留文件";
  if (busy) {
    restoreDownloadControls(downloadCohereAsrButton);
    return;
  }
  const hint = {
    "cohere-2-q5_k": "适合独立显卡或 Apple Silicon，优先考虑识别精度。",
    "cohere-2-q4_k": "显存占用较低，适合集成显卡。",
    "cohere-2-nano-q8_0": "轻量版本，适合在 CPU 上识别。"
  }[model.id] || model.description;
  const state = model.downloaded
    ? runtime?.installed ? "模型与引擎已就绪。" : "还需安装 CrispASR 引擎。"
    : model.partialBytes ? `已下载 ${formatLocalLlmSize(model.partialBytes)}，可继续下载。`
      : runtime?.installed ? "" : "下载模型时会一并安装 CrispASR 引擎。";
  cohereAsrStatus.classList.remove("error");
  cohereAsrStatus.textContent = state + (hint || "");
  restoreDownloadControls(downloadCohereAsrButton, !download.needed);
}

async function refreshCohereAsrStatus() {
  const request = ++cohereStatusRequest;
  try {
    const response = await fetch("/api/crisp-asr/status");
    const result = await response.json();
    if (request !== cohereStatusRequest) return null;
    if (!response.ok || result?.ok === false || !result?.runtime || !Array.isArray(result.models)) {
      throw new Error(result?.error || "Cohere 引擎检测失败");
    }
    const preferLocal = !getCohereAsrModels().length;
    cohereStatusError = "";
    latestCohereAsrStatus = result;
    if (!result.models.length) cohereAsrModel.innerHTML = "";
    renderCohereAsrOptions({ preferLocal });
    renderCohereAsrStatus();
    return result;
  } catch (error) {
    if (request !== cohereStatusRequest) return null;
    cohereStatusError = formatFetchError(error);
    latestCohereAsrStatus = null;
    cohereAsrModel.innerHTML = "";
    cohereAsrModel.value = "";
    renderCohereAsrStatus();
    return null;
  }
}

async function downloadCohereAsr(targetModelId = "") {
  if (activeTaskController || batchActive) {
    setState(cohereAsrStatus, "请等当前任务完成或停止后再下载", "error");
    return false;
  }
  if (!latestCohereAsrStatus) {
    await refreshCohereAsrStatus();
  }
  const model = targetModelId
    ? getCohereAsrModels().find(item => item.id === targetModelId)
    : getCohereAsrModelInfo();
  if (!model || cohereAsrDownloadInProgress) {
    return false;
  }
  const engineBytes = latestCohereAsrStatus?.runtime?.allVariantsInstalled
    ? 0
    : latestCohereAsrStatus?.runtime?.missingDownloadBytes || latestCohereAsrStatus?.runtime?.downloadBytes || 0;
  const engine = engineBytes ? `，另含 CrispASR 引擎 ${formatLocalLlmSize(engineBytes)}` : "";
  const confirmed = await showAppConfirm({
    title: model.downloaded ? "安装 CrispASR 引擎" : "下载 Cohere 语音模型",
    message: `${model.label}：${model.description}`,
    detail: model.downloaded
      ? `语音模型已在本机，只需下载 CrispASR 推理引擎（约 ${formatLocalLlmSize(engineBytes)}）。`
      : `下载约 ${formatLocalLlmSize(model.bytes)}${engine}。中断后可断点续传；识别完全在本机运行，无需 Python。`,
    primaryText: "开始下载",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return false;
  }
  return startDownload({
    buttons: [downloadCohereAsrButton], status: cohereAsrStatus, title: "Cohere 识别",
    picker: cohereAsrModel, modelId: model.id,
    url: "/api/crisp-asr/download", payload: { modelId: model.id },
    setBusy(busy) {
      cohereAsrDownloadInProgress = busy;
      renderCohereAsrStatus();
    },
    refresh: refreshCohereAsrStatus,
    complete: model.downloaded ? "CrispASR 引擎安装完成" : model.label + " 下载完成"
  });
}

async function deleteCohereAsr() {
  const model = getCohereAsrModelInfo();
  if (!model) {
    return;
  }
  const confirmed = await showAppConfirm({
    title: "删除 Cohere 语音模型",
    message: `删除 ${model.label}？`,
    detail: `会释放约 ${formatLocalLlmSize(model.downloaded ? model.bytes : model.partialBytes)} 磁盘空间，以后需要时可以重新下载。`,
    primaryText: "删除",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return;
  }
  try {
    const response = await fetch("/api/crisp-asr/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelId: model.id })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "删除失败");
    }
  } catch (error) {
    if (cohereAsrStatus) {
      cohereAsrStatus.textContent = formatFetchError(error);
    }
  }
  forgetDownload(downloadCohereAsrButton);
  await refreshCohereAsrStatus();
}

async function ensureCohereAsrForTranscribe(missingInfo = {}) {
  await refreshCohereAsrStatus();
  const modelId = missingInfo.modelId || getSelectedCohereAsrModelId();
  return downloadCohereAsr(modelId);
}

function formatLocalLlmSize(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

// What the download button does: download the model (the engine comes
// with it), continue a partial download, or install only the engine when
// the model is already on disk (copied in by hand, or the engine removed).
function localLlmDownloadState(model, runtimeInstalled) {
  if (model && !model.downloaded) {
    return { needed: true, label: model.partialBytes > 0 ? "继续下载" : "下载模型" };
  }
  if (model && !runtimeInstalled) {
    return { needed: true, label: "安装引擎" };
  }
  return { needed: false, label: "下载模型" };
}

function getLocalLlmModels() {
  return Array.isArray(latestLocalLlmStatus?.models) ? latestLocalLlmStatus.models : [];
}

function getSelectedLocalLlmModelId() {
  return localLlmModel?.value || savedLocalLlmModelId || "";
}

function getLocalLlmModelInfo(modelId = getSelectedLocalLlmModelId()) {
  const models = getLocalLlmModels();
  return models.find((model) => model.id === modelId) || models.find((model) => model.recommended) || null;
}

// The cloud fields (key, base URL, model name) mean nothing for the local
// provider; its model list and download buttons take their place.
function updateLlmProviderFields() {
  const local = isLocalModelProvider(llmProvider.value);
  for (const field of [llmApiKey?.closest("label"), llmBaseUrl?.closest("label"), llmModel?.closest("label")]) {
    field?.classList.toggle("hidden", local);
  }
  if (local) {
    llmNoApiKeyOption?.classList.add("hidden");
  }
  for (const field of document.querySelectorAll(".local-llm-field")) {
    field.classList.toggle("hidden", !local);
  }
  updateCorrectionFields();
  if (local) {
    renderLocalLlmStatus();
  }
}

function renderLocalLlmOptions(wanted = getSelectedLocalLlmModelId()) {
  if (!localLlmModel) {
    return;
  }
  const models = getLocalLlmModels();
  if (!models.length) {
    return;
  }
  localLlmModel.innerHTML = models
    .map((model) => {
      const tags = [formatLocalLlmSize(model.bytes), model.recommended ? "推荐本机" : "", model.downloaded ? "已下载" : ""].filter(Boolean).join("，");
      return `<option value="${escapeHtml(model.id)}">${escapeHtml(model.label)}（${escapeHtml(tags)}）</option>`;
    })
    .join("");
  const fallback = models.find((model) => model.recommended) || models[0];
  localLlmModel.value = models.some((model) => model.id === wanted) ? wanted : fallback.id;
  savedLocalLlmModelId = localLlmModel.value;
}

function renderLocalLlmStatus() {
  if (!localLlmStatus) {
    return;
  }
  const model = getLocalLlmModelInfo();
  if (latestLocalLlmStatus?.runtime?.supported === false || !model) {
    localLlmStatus.textContent = latestLocalLlmStatus ? "本地模型：本机平台暂不支持" : "本地模型：正在检查";
    downloadLocalLlmButton && (downloadLocalLlmButton.disabled = true);
    deleteLocalLlmButton && (deleteLocalLlmButton.disabled = true);
    return;
  }
  const runtimeInstalled = Boolean(latestLocalLlmStatus?.runtime?.installed);
  const download = localLlmDownloadState(model, runtimeInstalled);
  if (!localLlmDownloadInProgress) {
    const partial = model.partialBytes > 0 && !model.downloaded ? `，已下载 ${formatLocalLlmSize(model.partialBytes)}，可继续` : "";
    localLlmStatus.textContent = !model.downloaded
      ? `${model.label}：未下载（${formatLocalLlmSize(model.bytes)}${partial}）。${model.description}${model.memoryHint || ""}。`
      : runtimeInstalled
        ? `${model.label}：已下载。${model.description}`
        : `${model.label}：已下载，推理引擎还没有安装（约 ${formatLocalLlmSize(latestLocalLlmStatus?.runtime?.downloadBytes || 0)}）。`;
  }
  if (downloadLocalLlmButton) {
    downloadLocalLlmButton.disabled = localLlmDownloadInProgress || !download.needed;
    downloadLocalLlmButton.textContent = download.label;
  }
  if (deleteLocalLlmButton) {
    deleteLocalLlmButton.hidden = !model.downloaded && !model.partialBytes;
    deleteLocalLlmButton.disabled = localLlmDownloadInProgress || deleteLocalLlmButton.hidden;
    deleteLocalLlmButton.textContent = model.downloaded ? "删除模型" : "删除残留文件";
  }
  restoreDownloadControls(downloadLocalLlmButton, !download.needed);
}

function getLocalLlmConfigProblem(modelId) {
  if (!latestLocalLlmStatus) {
    return "";
  }
  const model = getLocalLlmModelInfo(modelId);
  if (latestLocalLlmStatus?.runtime?.supported === false || !model) {
    return "本机平台暂不支持本地模型，请选择云端供应商。";
  }
  if (!model.downloaded) {
    return `本地模型「${model.label}」还没有下载，请点下方的「下载模型」（${formatLocalLlmSize(model.bytes)}）。`;
  }
  if (!latestLocalLlmStatus.runtime?.installed) {
    return `本地模型的推理引擎还没有安装，请点下方的「安装引擎」（约 ${formatLocalLlmSize(latestLocalLlmStatus.runtime?.downloadBytes || 0)}）。`;
  }
  return "";
}

async function refreshLocalLlmStatus() {
  try {
    const response = await fetch("/api/local-llm/status");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "本地模型检测失败");
    }
    latestLocalLlmStatus = result;
    renderLocalLlmOptions();
    renderLocalLlmStatus();
    updateLlmConfigAlert();
    return result;
  } catch (error) {
    if (localLlmStatus) {
      localLlmStatus.textContent = formatFetchError(error);
    }
    return null;
  }
}

async function downloadLocalLlm() {
  const model = getLocalLlmModelInfo();
  if (!model || localLlmDownloadInProgress) {
    return false;
  }
  const engineBytes = latestLocalLlmStatus?.runtime?.installed ? 0 : latestLocalLlmStatus?.runtime?.downloadBytes || 0;
  const engine = engineBytes ? `，另含推理引擎 ${formatLocalLlmSize(engineBytes)}` : "";
  const confirmed = await showAppConfirm({
    title: model.downloaded ? "安装推理引擎" : "下载本地模型",
    message: `${model.label}：${model.description}`,
    detail: model.downloaded
      ? `模型已在本机，只需下载推理引擎（约 ${formatLocalLlmSize(engineBytes)}）。`
      : `下载约 ${formatLocalLlmSize(model.bytes)}${engine}。中断后可以继续下载；下载完成后翻译完全在本机进行。`,
    primaryText: "开始下载",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return false;
  }
  return startDownload({
    buttons: [downloadLocalLlmButton], status: localLlmStatus, title: "本地翻译模型",
    picker: localLlmModel, modelId: model.id,
    url: "/api/local-llm/download", payload: { modelId: model.id },
    setBusy(busy) {
      localLlmDownloadInProgress = busy;
      localLlmModel.disabled = busy;
      renderLocalLlmStatus();
    },
    refresh: refreshLocalLlmStatus,
    complete: model.downloaded ? "推理引擎安装完成" : model.label + " 下载完成"
  });
}

async function deleteLocalLlm() {
  const model = getLocalLlmModelInfo();
  if (!model) {
    return;
  }
  const confirmed = await showAppConfirm({
    title: "删除本地模型",
    message: `删除 ${model.label}？`,
    detail: `会释放约 ${formatLocalLlmSize(model.downloaded ? model.bytes : model.partialBytes)} 磁盘空间，以后需要时可以重新下载。`,
    primaryText: "删除",
    secondaryText: "取消",
    tone: "warning"
  });
  if (!confirmed) {
    return;
  }
  try {
    const response = await fetch("/api/local-llm/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelId: model.id })
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "删除失败");
    }
  } catch (error) {
    if (localLlmStatus) {
      localLlmStatus.textContent = formatFetchError(error);
    }
  }
  forgetDownload(downloadLocalLlmButton);
  await refreshLocalLlmStatus();
}

function supportsNoApiKeyProvider(provider) {
  return isLocalModelProvider(provider) || provider === "custom" || provider === "openai-compatible";
}

function isModelNoApiKeyEnabled(settingsOrProvider) {
  const provider =
    typeof settingsOrProvider === "string" ? settingsOrProvider : settingsOrProvider?.provider || llmProvider.value;
  if (isLocalModelProvider(provider)) {
    return true;
  }
  return supportsNoApiKeyProvider(provider) && Boolean(
    typeof settingsOrProvider === "string" ? false : settingsOrProvider?.noApiKey
  );
}

function isLegacyGeminiModelId(model = "") {
  return /^gemini-(?:1\.|2\.0)/i.test(String(model).trim());
}

function requiresModelApiKey(settingsOrProvider) {
  const provider =
    typeof settingsOrProvider === "string" ? settingsOrProvider : settingsOrProvider?.provider || llmProvider.value;
  return !isModelNoApiKeyEnabled(
    typeof settingsOrProvider === "string" ? provider : { provider, noApiKey: settingsOrProvider?.noApiKey }
  );
}

function updateModelAuthFields() {
  const provider = llmProvider.value;
  const supportsNoKey = supportsNoApiKeyProvider(provider) && !isLocalModelProvider(provider);
  llmNoApiKeyOption?.classList.toggle("hidden", !supportsNoKey);
  if (llmNoApiKey && !supportsNoApiKeyProvider(provider)) {
    llmNoApiKey.checked = false;
  }
  const noApiKey = isModelNoApiKeyEnabled({
    provider,
    noApiKey: llmNoApiKey?.checked
  });
  llmApiKey.disabled = noApiKey;
  llmApiKey.placeholder = noApiKey ? "\u5f53\u524d\u914d\u7f6e\u65e0\u9700 API Key" : "sk-...";
  if (noApiKey) {
    llmApiKey.value = "";
  }
}

function getModelConfigProblem(settings = getModelSettings(), options = {}) {
  if (!settings.provider) {
    return "\u8bf7\u9009\u62e9\u5927\u6a21\u578b\u4f9b\u5e94\u5546\u3002";
  }
  if (isLocalModelProvider(settings.provider)) {
    return getLocalLlmConfigProblem(settings.model);
  }
  if (!settings.baseUrl) {
    return "\u8bf7\u586b\u5199 Base URL\u3002";
  }
  if (!options.allowMissingModel && !settings.model) {
    return "\u8bf7\u586b\u5199 Model\u3002";
  }
  if (requiresModelApiKey(settings) && !settings.apiKey && !settings.useSavedApiKey) {
    const saved = savedCredentials.get(settings.provider);
    if (saved && saved.baseUrl !== settings.baseUrl) return "服务地址已变更，请恢复原地址或输入新密钥。";
    if (saved?.kind === "legacy") return "请在翻译设置中迁移当前供应商的旧密钥。";
    return "\u5f53\u524d\u4f9b\u5e94\u5546\u9700\u8981 API Key\uff0c\u8bf7\u5148\u586b\u5199\u5e76\u70b9\u51fb\u201c\u6d4b\u8bd5\u914d\u7f6e\u201d\u3002";
  }
  if (lastLlmConfigError) {
    return `\u5927\u6a21\u578b\u914d\u7f6e\u53ef\u80fd\u6709\u8bef\uff1a${lastLlmConfigError}`;
  }
  return "";
}

function updateLlmConfigAlert(message = "", tone = "error") {
  if (!llmConfigAlert) {
    return;
  }
  const problem = message || getModelConfigProblem();
  llmConfigAlert.classList.toggle("hidden", !problem);
  llmConfigAlert.classList.toggle("ok", tone === "ok");
  llmConfigAlert.innerHTML = problem
    ? `<strong>${tone === "ok" ? "\u914d\u7f6e\u53ef\u7528" : "\u9700\u8981\u68c0\u67e5\u5927\u6a21\u578b\u914d\u7f6e"}</strong><span>${escapeHtml(problem)}</span>`
    : "";
}

function normalizeCorrectionMode(value) {
  const allowed = new Set(["off", "conservative", "standard"]);
  return allowed.has(value) ? value : "standard";
}

function loadSubtitleStyleSettings() {
  const storedStyleRaw = localStorage.getItem("aiSubtitleStyleSettings");
  let settings = {};
  try {
    settings = JSON.parse(storedStyleRaw || "null") || {};
  } catch {
    settings = {};
  }
  const normalized = normalizeSubtitleStyleDefaults(settings);
  const migrated = JSON.stringify(normalized) !== JSON.stringify(settings) || !localStorage.getItem("aiSubtitleStyleDefaultsUnifiedMigrated");
  if (migrated) {
    // Initial defaults are not a user edit. Advancing the timestamp before
    // loading disk preferences would discard saved ASR and export settings.
    if (storedStyleRaw) localStorage.setItem("aiSubtitleStyleSettings", JSON.stringify(normalized));
    localStorage.setItem("aiSubtitleStyleDefaultsUnifiedMigrated", "1");
    localStorage.setItem("aiSubtitleStyleDefaultMain42Secondary30Migrated", "1");
  }
  applySubtitleStyleSettings(normalized);
  return migrated;
}

function applySubtitleStyleSettings(settings = {}) {
  const normalized = normalizeSubtitleStyleDefaults(settings);
  const migratedSubtitleStyle = JSON.stringify(normalized) !== JSON.stringify(settings);
  subtitleFont.value = normalized.fontName || defaultSubtitleFont;
  if (subtitleFont.selectedIndex < 0) {
    // A font this platform's list does not offer (e.g. saved on Windows).
    subtitleFont.value = defaultSubtitleFont;
  }
  subtitleFontSize.value = normalized.fontSize || 42;
  subtitleSecondaryFontSize.value = normalized.secondaryFontSize || 30;
  subtitleOutline.value = settings.outline ?? 2;
  subtitleShadow.value = settings.shadow ?? 0;
  subtitleMarginV.value = normalized.marginV ?? 15;
  subtitleSourceColor.value = subtitleStyleColorToHex(normalized.sourceColor, normalized.primaryColor, "#ffffff");
  subtitleTranslatedColor.value = subtitleStyleColorToHex(normalized.translatedColor, normalized.secondaryColor, "#ffff00");
  if (subtitleDisplayTiming) {
    subtitleDisplayTiming.checked = normalized.displayTiming !== false;
  }
  if (subtitleSpeakerColors) {
    subtitleSpeakerColors.value = normalizeSpeakerColors(normalized.speakerColors);
  }
  updateLiveSubtitlePreviews();
  if (migratedSubtitleStyle) {
    setTimeout(() => {
      localStorage.setItem("aiSubtitleStyleSettings", JSON.stringify(getSubtitleStyleSettings()));
      touchAppSettingsLocalTimestamp();
      scheduleAppSettingsSave();
    }, 0);
  }
}

// A job's stored style is the server-normalized form, whose colors are ASS
// values (&H0000FFFF) instead of #rrggbb. Accept both, so restoring a job from
// history no longer resets the color pickers — and the saved preference — to
// the default white/yellow.
function subtitleStyleColorToHex(hexValue, assValue, fallback) {
  const hex = String(hexValue || "").trim();
  if (/^#[0-9a-f]{6}$/i.test(hex)) {
    return hex.toLowerCase();
  }
  const ass = String(assValue || "").trim().match(/^&H[0-9a-f]{2}([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i);
  return ass ? `#${ass[3]}${ass[2]}${ass[1]}`.toLowerCase() : fallback;
}

function normalizeSubtitleStyleDefaults(settings = {}) {
  const normalized = { ...settings };
  const alreadyMigratedToMain42 = Boolean(
    localStorage.getItem("aiSubtitleStyleDefaultMain42Secondary30Migrated")
  );
  const shouldUpgradeLegacyMainSize =
    !hasExplicitSubtitleStyleValue(normalized, "fontSize") ||
    (!alreadyMigratedToMain42 && [40, 48, 60].includes(Number(normalized.fontSize)));

  if (shouldUpgradeLegacyMainSize) {
    normalized.fontSize = 42;
  }
  if (!hasExplicitSubtitleStyleValue(normalized, "secondaryFontSize")) {
    normalized.secondaryFontSize = 30;
  }
  if (!hasExplicitSubtitleStyleValue(normalized, "marginV")) {
    normalized.marginV = 15;
  }
  return normalized;
}

function hasExplicitSubtitleStyleValue(settings, key) {
  if (!settings || !Object.prototype.hasOwnProperty.call(settings, key)) {
    return false;
  }
  const value = settings[key];
  return value !== undefined && value !== null && String(value).trim() !== "";
}

function saveSubtitleStyleSettings() {
  localStorage.setItem("aiSubtitleStyleSettings", JSON.stringify(getSubtitleStyleSettings()));
  scheduleAppSettingsSave();
  updateLiveSubtitlePreviews();
}

function getSubtitleStyleSettings() {
  return {
    fontName: subtitleFont.value.trim() || defaultSubtitleFont,
    fontSize: clampNumber(subtitleFontSize.value, 20, 96, 42),
    secondaryFontSize: clampNumber(subtitleSecondaryFontSize.value, 16, 96, 30),
    outline: clampNumber(subtitleOutline.value, 0, 8, 2),
    shadow: clampNumber(subtitleShadow.value, 0, 6, 0),
    marginV: clampNumber(subtitleMarginV.value, 0, 200, 15),
    sourceColor: normalizeHexColor(subtitleSourceColor.value, "#ffffff"),
    translatedColor: normalizeHexColor(subtitleTranslatedColor.value, "#ffff00"),
    displayTiming: subtitleDisplayTiming ? subtitleDisplayTiming.checked : true,
    speakerColors: normalizeSpeakerColors(subtitleSpeakerColors?.value)
  };
}

// 说话人颜色: "both" (default) | "translated" | "off" — same values as server.js.
function normalizeSpeakerColors(value) {
  return value === "translated" || value === "off" ? value : "both";
}

function normalizeHexColor(value, fallback) {
  const color = String(value || "").trim();
  return /^#[0-9a-f]{6}$/i.test(color) ? color.toLowerCase() : fallback;
}

function clampNumber(value, min, max, fallback) {
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return fallback;
  }
  return Math.min(Math.max(number, min), max);
}

function normalizeTargetLanguage(value) {
  const language = String(value || "").trim().toLowerCase();
  if (language === "zh" || language === "zh-cn" || language.includes("\u4e2d")) {
    return "zh-CN";
  }
  if (language === "en" || language === "en-us" || language === "english" || language.includes("\u82f1")) {
    return "en";
  }
  if (language === "ja" || language === "jp" || language === "japanese" || language.includes("\u65e5")) {
    return "ja";
  }
  return "zh-CN";
}

function formatFetchError(error) {
  if (error && error.message === "Failed to fetch") {
    return "\u672c\u5730\u670d\u52a1\u672a\u8fd0\u884c\u6216\u5df2\u9000\u51fa\uff0c\u8bf7\u91cd\u542f\u670d\u52a1\u540e\u518d\u8bd5";
  }

  return error?.message || "\u672a\u77e5\u9519\u8bef";
}

function setState(element, value, kind) {
  element.textContent = value;
  element.classList.remove("ok", "error");
  if (kind) {
    element.classList.add(kind);
  }
}

function formatBytes(bytes) {
  if (bytes === 0) {
    return "0 B";
  }

  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** index;
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) {
    return "--";
  }

  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  if (hours > 0) {
    return `${hours}:${pad(minutes)}:${pad(secs)}`;
  }

  return `${minutes}:${pad(secs)}`;
}

function pad(value) {
  return String(value).padStart(2, "0");
}

function getExtension(fileName) {
  const dotIndex = fileName.lastIndexOf(".");
  return dotIndex === -1 ? text.unknown : fileName.slice(dotIndex + 1);
}

// ===========================================================================
// Pro Studio Shell Interactions (Theme, Resizable Console Dock, Live 16:9
// Cinema Preview + WAV Audition, Subtitle Search & Speaker Filters, Drawer)
// ===========================================================================

function initStudioShellUi() {
  const savedTheme = localStorage.getItem(STUDIO_THEME_KEY) === "light" ? "light" : "dark";
  applyStudioTheme(savedTheme, { persist: false });

  const savedDockHeight = Number(localStorage.getItem(STUDIO_DOCK_HEIGHT_KEY));
  if (Number.isFinite(savedDockHeight) && savedDockHeight >= 110 && savedDockHeight <= 420) {
    studioDockLastOpenHeight = Math.round(savedDockHeight);
  }
  setStudioDockHeight(studioDockLastOpenHeight, { persist: false });
  setStudioDockTab("log");

  themeToggleButton?.addEventListener("click", () => {
    const nextTheme = document.documentElement?.dataset?.theme === "light" ? "dark" : "light";
    applyStudioTheme(nextTheme);
  });

  topbarEngineChip?.addEventListener("click", () => {
    openModelSettings(activeWorkflowStep === "translate" ? "llm" : "asr");
  });

  envHealthButton.addEventListener("click", () => openModelSettings("runtime"));
  runtimeAsrAction.addEventListener("click", () => openRequirement(recognitionRequirement()));
  stepEnvironmentAction.addEventListener("click", () => openRequirement(stepRequirement()));

  for (const tabBtn of dockTabs || []) {
    tabBtn.addEventListener("click", () => {
      ensureStudioDockOpen();
      setStudioDockTab(tabBtn.dataset.dockTab || "log");
    });
  }

  for (const sizeBtn of dockSizeButtons || []) {
    sizeBtn.addEventListener("click", () => {
      setStudioDockHeight(Number(sizeBtn.dataset.dockSize || 0));
    });
  }

  const toggleDock = () => {
    const collapsed = bottomLogDock?.classList.contains("is-collapsed");
    setStudioDockHeight(collapsed ? studioDockLastOpenHeight : 0);
  };
  railLogToggle?.addEventListener("click", toggleDock);
  footerLogToggle?.addEventListener("click", toggleDock);

  copyLogButton?.addEventListener("click", async () => {
    const content = taskLog?.textContent || "";
    if (!content.trim()) {
      return;
    }
    try {
      await navigator.clipboard?.writeText?.(content);
      const original = copyLogButton.textContent;
      copyLogButton.textContent = "\u5df2\u590d\u5236";
      setTimeout(() => {
        copyLogButton.textContent = original;
      }, 1400);
    } catch {
      // Clipboard API unavailable in non-secure/headless context.
    }
  });

  // Drag resize handle for the full-width bottom console dock.
  if (logResizeHandle && bottomLogDock) {
    let dragging = false;
    let startY = 0;
    let startHeight = studioDockLastOpenHeight;
    const finishResize = () => {
      dragging = false;
      logResizeHandle.classList.remove("dragging");
    };
    logResizeHandle.addEventListener("mousedown", (event) => {
      if (event.button !== 0) return;
      dragging = true;
      startY = event.clientY;
      startHeight = bottomLogDock.getBoundingClientRect?.().height || studioDockLastOpenHeight;
      logResizeHandle.classList.add("dragging");
      event.preventDefault();
    });
    window.addEventListener("mousemove", (event) => {
      if (!dragging) {
        return;
      }
      if (event.buttons === 0) return finishResize();
      const nextHeight = startHeight + (startY - event.clientY);
      setStudioDockHeight(Math.max(110, Math.min(420, Math.round(nextHeight))));
    });
    window.addEventListener("mouseup", finishResize);
    window.addEventListener("blur", finishResize);
    logResizeHandle.addEventListener("keydown", event => {
      if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
      event.preventDefault();
      setStudioDockHeight(studioDockLastOpenHeight + (event.key === "ArrowUp" ? 20 : -20));
    });
  }

  // Global Cmd/Ctrl + J toggles the bottom console dock.
  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && String(event.key || "").toLowerCase() === "j") {
      event.preventDefault();
      toggleDock();
    }
  });

  // Subtitle search bar & clear button.
  subtitleSearchInput?.addEventListener("input", () => {
    subtitleSearchQuery = subtitleSearchInput.value || "";
    subtitleSearchClear?.classList.toggle("hidden", !subtitleSearchQuery);
    renderSubtitleTableFromCurrentSegments();
  });
  subtitleSearchClear?.addEventListener("click", () => {
    subtitleSearchQuery = "";
    if (subtitleSearchInput) {
      subtitleSearchInput.value = "";
      subtitleSearchInput.focus();
    }
    subtitleSearchClear.classList.add("hidden");
    renderSubtitleTableFromCurrentSegments();
  });

  // 16:9 Cinema Preview WAV audio audition.
  studioPreviewPlayBtn?.addEventListener("click", toggleStudioPreviewAudio);
  studioPreviewAudio?.addEventListener("timeupdate", () => {
    if (!studioPreviewAudio || studioPreviewStopSec === null) {
      return;
    }
    const current = Number(studioPreviewAudio.currentTime || 0);
    const duration = Number(studioPreviewAudio.duration || 0);
    if (studioPreviewStopSec !== null && current >= studioPreviewStopSec) {
      studioPreviewAudio.pause();
      studioPreviewStopSec = null;
      syncStudioPreviewPlayIcon(false);
    }
    if (studioPreviewProgress && duration > 0) {
      studioPreviewProgress.style.width = `${Math.min(100, Math.max(0, (current / duration) * 100))}%`;
    }
    if (studioPreviewTime) {
      studioPreviewTime.textContent = formatDuration(current);
    }
  });
  studioPreviewAudio?.addEventListener("error", stopStudioPreviewAudio);
  studioPreviewAudio?.addEventListener("ended", () => {
    studioPreviewStopSec = null;
    syncStudioPreviewPlayIcon(false);
  });
  studioPreviewAudio?.addEventListener("pause", () => {
    syncStudioPreviewPlayIcon(false);
  });
}

function applyStudioTheme(theme, { persist = true } = {}) {
  const normalized = theme === "light" ? "light" : "dark";
  if (document.documentElement?.dataset) {
    document.documentElement.dataset.theme = normalized;
  }
  if (themeToggleLabel) {
    themeToggleLabel.textContent = normalized === "light" ? "\u6668\u5149" : "\u6697\u623f";
  }
  if (persist) {
    localStorage.setItem(STUDIO_THEME_KEY, normalized);
  }
}

function setStudioDockHeight(px, { persist = true } = {}) {
  const collapsed = Number(px) <= 0;
  const clamped = collapsed ? 0 : Math.max(110, Math.min(420, Math.round(Number(px) || 200)));
  if (!collapsed) {
    studioDockLastOpenHeight = clamped;
    logResizeHandle?.setAttribute("aria-valuenow", String(clamped));
    if (persist) {
      localStorage.setItem(STUDIO_DOCK_HEIGHT_KEY, String(clamped));
    }
  }
  if (bottomLogDock) {
    bottomLogDock.classList.toggle("is-collapsed", collapsed);
    if (!collapsed) {
      bottomLogDock.style.setProperty("--dock-height", `${clamped}px`);
    }
  }
  railLogToggle?.classList.toggle("active", !collapsed);
  if (footerLogLabel) {
    footerLogLabel.textContent = collapsed ? "\u5c55\u5f00\u65e5\u5fd7\u9762\u677f" : "\u6536\u8d77\u65e5\u5fd7\u9762\u677f";
  }
  for (const btn of dockSizeButtons || []) {
    const val = Number(btn.dataset.dockSize || 0);
    const active =
      (val === 0 && collapsed) ||
      (val === 200 && !collapsed && clamped < 270) ||
      (val === 340 && !collapsed && clamped >= 270);
    btn.classList.toggle("active", active);
  }
}

function ensureStudioDockOpen() {
  if (bottomLogDock?.classList.contains("is-collapsed")) {
    setStudioDockHeight(studioDockLastOpenHeight);
  }
}

function setStudioDockTab(tab) {
  const normalized = tab === "batch" || tab === "history" ? tab : "log";
  if (bottomLogDock?.dataset) {
    bottomLogDock.dataset.dockTab = normalized;
  }
  for (const btn of dockTabs || []) {
    btn.classList.toggle("active", btn.dataset.dockTab === normalized);
  }
}

function mountSettingsBlocksInDrawer() {
  const asrPage = document.querySelector('[data-settings-page="asr"]');
  const llmPage = document.querySelector('[data-settings-page="llm"]');
  const stylePage = document.querySelector('[data-settings-page="style"]');
  if (asrSettingsBlock && asrPage) {
    asrSettingsBlock.classList.remove("hidden");
    if (!asrPage.contains(asrSettingsBlock)) {
      asrPage.append(asrSettingsBlock);
    }
  }
  if (llmSettingsBlock && llmPage) {
    llmSettingsBlock.classList.remove("hidden");
    if (!llmPage.contains(llmSettingsBlock)) {
      llmPage.append(llmSettingsBlock);
    }
  }
  if (styleSettingsBlock && stylePage) {
    styleSettingsBlock.classList.remove("hidden");
    if (!stylePage.contains(styleSettingsBlock)) {
      stylePage.append(styleSettingsBlock);
    }
  }
}

function restoreSettingsBlocksFromDrawer() {
  const exportControls = exportPanel?.querySelector(".export-controls");
  if (styleSettingsBlock && exportPanel && exportControls && !exportPanel.contains(styleSettingsBlock)) {
    styleSettingsBlock.classList.remove("hidden");
    exportPanel.insertBefore(styleSettingsBlock, exportControls.nextSibling);
  }
  updateSideSettingsPanel();
}

function getSpeakerHexColor(speaker) {
  const num = Number(speaker);
  if (speaker === null || speaker === undefined || speaker === "" || !Number.isInteger(num) || num < 0) {
    return "";
  }
  return STUDIO_SPEAKER_HEX_PALETTE[num % STUDIO_SPEAKER_HEX_PALETTE.length];
}

function renderSubtitleSpeakerFilters() {
  if (!subtitleSpeakerFilters) {
    return;
  }
  const counts = new Map();
  for (const seg of currentSubtitleSegments) {
    if (seg.speaker !== null && seg.speaker !== undefined) {
      counts.set(seg.speaker, (counts.get(seg.speaker) || 0) + 1);
    }
  }
  subtitleSpeakerFilters.innerHTML = "";
  const needsReview = currentSubtitleSegments.filter(seg => seg.sourceReview || seg.translationReview).length;
  if (counts.size < 2 && !needsReview && subtitleSpeakerFilter !== "review") {
    return;
  }
  const makeChip = (value, label, colorHex = "") => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `spk-filter-chip${subtitleSpeakerFilter === value ? " active" : ""}`;
    if (colorHex) {
      const dot = document.createElement("span");
      dot.className = "spk-dot";
      dot.style.background = colorHex;
      btn.append(dot);
    }
    btn.append(document.createTextNode(label));
    btn.addEventListener("click", () => {
      subtitleSpeakerFilter = value;
      renderSubtitleSpeakerFilters();
      renderSubtitleTableFromCurrentSegments();
    });
    return btn;
  };
  subtitleSpeakerFilters.append(makeChip("all", `\u5168\u90e8 ${currentSubtitleSegments.length}`));
  if (needsReview || subtitleSpeakerFilter === "review") {
    subtitleSpeakerFilters.append(makeChip("review", "待复核 " + needsReview, "#e9ad38"));
  }
  if (counts.size < 2) return;
  const topSpeakers = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  for (const [spk, cnt] of topSpeakers) {
    subtitleSpeakerFilters.append(makeChip(String(spk), `\u8bf4\u8bdd\u4eba ${spk} (${cnt})`, getSpeakerHexColor(spk)));
  }
}

function renderSubtitleTableFromCurrentSegments() {
  const query = subtitleSearchQuery.trim().toLowerCase();
  const speakerFilter = subtitleSpeakerFilter;
  subtitleRows.innerHTML = "";
  resetSubtitleVirtualScroll();

  // The view stores indices only. Edits, selection and cached heights always
  // belong to the original cue, including when two filters are combined.
  if (query || speakerFilter !== "all") {
    const indices = [];
    currentSubtitleSegments.forEach((segment, index) => {
      if (speakerFilter === "review" ? !segment.translationReview && !segment.sourceReview :
          speakerFilter !== "all" && String(segment.speaker) !== speakerFilter) return;
      if (query) {
        const hay = `${segment.id || ""} ${segment.sourceText || ""} ${segment.translatedText || ""}`;
        if (!hay.toLowerCase().includes(query)) return;
      }
      indices.push(index);
    });
    subtitleVirtual.indices = indices;
  }

  const total = subtitleViewLength();
  if (subtitleFilterMeta) {
    subtitleFilterMeta.textContent = subtitleVirtual.indices ? `匹配 ${total} / ${currentSubtitleSegments.length} 条` : "";
  }
  ensureVisibleSubtitleSelection(subtitleVirtual.indices);
  const selected = subtitleVirtual.indices ? subtitleVirtual.indices.indexOf(selectedSubtitleIndex) : selectedSubtitleIndex;
  if (total > SUBTITLE_VIRTUAL_THRESHOLD) {
    subtitleVirtual.active = true;
    ensureSubtitleVirtualScrollListener();
    const start = Math.max(0, selected - SUBTITLE_VIRTUAL_OVERSCAN);
    renderSubtitleWindow(start, Math.min(total, selected + initialSubtitleWindowSize()));
    subtitleTableWrap.scrollTop = subtitleHeightSum(0, Math.max(0, selected - 1));
    requestAnimationFrame(() => {
      if (subtitleVirtual.active) syncSubtitleWindow();
    });
  } else {
    const fragment = document.createDocumentFragment();
    let selectedRow = null;
    for (let index = 0; index < total; index++) {
      const sourceIndex = subtitleSourceIndex(index);
      const row = buildSubtitleRow(currentSubtitleSegments[sourceIndex], sourceIndex);
      if (index === selected) selectedRow = row;
      fragment.append(row);
    }
    subtitleRows.append(fragment);
    subtitleTableWrap.scrollTop = 0;
    if (selected > 0) selectedRow?.scrollIntoView?.({ block: "nearest" });
  }
}

function ensureVisibleSubtitleSelection(indices) {
  const visible = indices ? indices.includes(selectedSubtitleIndex) : Boolean(currentSubtitleSegments[selectedSubtitleIndex]);
  if (!visible) {
    stopStudioPreviewAudio();
    selectedSubtitleIndex = indices ? (indices[0] ?? -1) : (currentSubtitleSegments.length ? 0 : -1);
  }
  updateLiveSubtitlePreviews();
}

function selectSubtitleCue(index, rowElement = null) {
  if (index < 0 || index >= currentSubtitleSegments.length) {
    return;
  }
  if (selectedSubtitleIndex !== index) stopStudioPreviewAudio();
  selectedSubtitleIndex = index;
  if (subtitleRows) {
    for (const prev of subtitleRows.querySelectorAll("tr.is-selected")) {
      prev.classList.remove("is-selected");
    }
  }
  if (rowElement) {
    rowElement.classList.add("is-selected");
  }
  updateLiveSubtitlePreviews();
}

function parseSrtTimeToSeconds(raw) {
  const match = String(raw || "").trim().match(/^(\d+):(\d+):(\d+)[,.](\d+)$/);
  if (!match) {
    return null;
  }
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  const seconds = Number(match[3]);
  const millis = Number(match[4].padEnd(3, "0").slice(0, 3));
  return hours * 3600 + minutes * 60 + seconds + millis / 1000;
}

function syncStudioPreviewPlayIcon(playing) {
  if (!studioPreviewPlayBtn) {
    return;
  }
  studioPreviewPlayBtn.querySelector(".icon-play")?.classList.toggle("hidden", playing);
  studioPreviewPlayBtn.querySelector(".icon-pause")?.classList.toggle("hidden", !playing);
}

function getPreviewBounds(cue) {
  const start = parseSrtTimeToSeconds(cue?.start);
  const end = parseSrtTimeToSeconds(cue?.end);
  return start !== null && end !== null && end > start ? { start, end } : null;
}

function stopStudioPreviewAudio() {
  ++studioPreviewGeneration;
  if (studioPreviewPending) {
    studioPreviewAudio?.removeEventListener("loadedmetadata", studioPreviewPending);
    studioPreviewPending = null;
  }
  studioPreviewStopSec = null;
  if (studioPreviewAudio && typeof studioPreviewAudio.pause === "function") {
    try {
      studioPreviewAudio.pause();
    } catch {
      // Ignore audio pause errors in stub/headless environments.
    }
  }
  if (studioPreviewProgress) studioPreviewProgress.style.width = "0%";
  syncStudioPreviewPlayIcon(false);
}

function toggleStudioPreviewAudio() {
  if (!studioPreviewAudio || !currentAudioFile) return;
  if (studioPreviewPending || !studioPreviewAudio.paused) {
    stopStudioPreviewAudio();
    return;
  }
  const cue = currentSubtitleSegments[selectedSubtitleIndex];
  const bounds = getPreviewBounds(cue);
  if (!bounds) return;
  const generation = ++studioPreviewGeneration;
  const file = currentAudioFile;
  const targetUrl = withServerToken(`/${String(file).replaceAll("\\", "/")}`);
  const srcChanged = studioPreviewAudio.dataset?.loadedSrc !== targetUrl;
  if (srcChanged) {
    studioPreviewAudio.src = targetUrl;
    studioPreviewAudio.dataset.loadedSrc = targetUrl;
  }
  const seekAndPlay = () => {
    if (studioPreviewGeneration !== generation || file !== currentAudioFile ||
        cue !== currentSubtitleSegments[selectedSubtitleIndex]) return;
    studioPreviewPending = null;
    studioPreviewAudio.currentTime = bounds.start;
    studioPreviewStopSec = bounds.end;
    syncStudioPreviewPlayIcon(true);
    studioPreviewAudio.play?.()?.catch?.(() => {
      if (generation === studioPreviewGeneration) stopStudioPreviewAudio();
    });
  };
  // Immediately after a source change readyState can still describe the previous WAV.
  if (!srcChanged && Number(studioPreviewAudio.readyState || 0) >= 1) {
    seekAndPlay();
  } else {
    studioPreviewPending = seekAndPlay;
    syncStudioPreviewPlayIcon(true);
    studioPreviewAudio.addEventListener("loadedmetadata", seekAndPlay, { once: true });
    studioPreviewAudio.load?.();
  }
}

function updateLiveSubtitlePreviews() {
  const style = getSubtitleStyleSettings();
  const mode = subtitleMode?.value === "translated" ? "translated" : "bilingual";
  const cue = currentSubtitleSegments[selectedSubtitleIndex];
  const noMatches = !cue && currentSubtitleSegments.length > 0;
  const hasCue = Boolean(cue);
  const spkColor = hasCue ? getSpeakerHexColor(cue.speaker) : "";
  const translatedColor =
    spkColor && style.speakerColors !== "off" ? spkColor : style.translatedColor;
  const sourceColor =
    spkColor && style.speakerColors === "both" ? spkColor : style.sourceColor;

  const outlinePx = Number(style.outline || 0);
  const shadowPx = Number(style.shadow || 0);
  const shadows = [];
  if (outlinePx > 0) {
    const blur = Math.max(1, Math.round(outlinePx * 1.4));
    shadows.push(`0 0 ${blur}px #000`, `0 1px ${blur + 1}px rgba(0,0,0,0.95)`);
  }
  if (shadowPx > 0) {
    shadows.push(`${shadowPx}px ${shadowPx + 1}px ${shadowPx * 2}px rgba(0,0,0,0.85)`);
  }
  const textShadow = shadows.length ? shadows.join(", ") : "none";

  const zhText = hasCue
    ? (cue.translatedText || cue.sourceText || "")
    : noMatches ? "没有匹配的字幕" : "\u5bfc\u5165\u89c6\u9891\u6216\u5b57\u5e55\u540e\uff0c\u70b9\u51fb\u4efb\u610f\u5b57\u5e55\u884c\u53ef\u5b9e\u65f6\u9884\u89c8\u6837\u5f0f";
  const srcText = hasCue
    ? (cue.translatedText ? cue.sourceText || "" : "")
    : noMatches ? "" : "Live bilingual subtitle preview & cue audition";
  const showSource = mode !== "translated" && Boolean(srcText);

  const applyStage = (stageEl, zhEl, srcEl, spkBadge, spkDot, spkLabel, scale) => {
    if (!stageEl || !zhEl || !srcEl) {
      return;
    }
    const fontFamily = `"${style.fontName}", var(--st-font-sans)`;
    stageEl.style.paddingBottom = `${Math.max(8, Math.round(Number(style.marginV || 15) * scale * 1.4))}px`;
    zhEl.textContent = zhText;
    zhEl.style.fontFamily = fontFamily;
    zhEl.style.fontSize = `${Math.max(11, Math.round(style.fontSize * scale))}px`;
    zhEl.style.color = translatedColor;
    zhEl.style.textShadow = textShadow;
    srcEl.textContent = srcText;
    srcEl.style.display = showSource ? "block" : "none";
    srcEl.style.fontFamily = fontFamily;
    srcEl.style.fontSize = `${Math.max(10, Math.round(style.secondaryFontSize * scale))}px`;
    srcEl.style.color = sourceColor;
    srcEl.style.textShadow = textShadow;
    if (spkBadge && spkDot && spkLabel) {
      const showSpk = Boolean(spkColor);
      spkBadge.classList.toggle("hidden", !showSpk);
      if (showSpk) {
        spkDot.style.background = spkColor;
        spkLabel.textContent = `\u8bf4\u8bdd\u4eba ${cue.speaker}`;
      }
    }
  };

  applyStage(
    studioPreviewStage,
    studioPreviewTranslated,
    studioPreviewSource,
    studioPreviewSpeaker,
    studioPreviewSpeakerDot,
    studioPreviewSpeakerLabel,
    0.34
  );
  applyStage(
    exportPreviewStage,
    exportPreviewTranslated,
    exportPreviewSource,
    exportPreviewSpeaker,
    exportPreviewSpeakerDot,
    exportPreviewSpeakerLabel,
    0.52
  );

  if (studioPreviewMeta) {
    if (hasCue) {
      const startShort = String(cue.start || "").replace(",", ".").slice(0, 11);
      studioPreviewMeta.textContent = `#${cue.id || selectedSubtitleIndex + 1} · ${startShort}`;
    } else {
      studioPreviewMeta.textContent = noMatches ? "无匹配" : "\u7b49\u5f85\u5b57\u5e55";
    }
  }
  if (exportPreviewTime) {
    exportPreviewTime.textContent = hasCue ? String(cue.start || "00:00:00.00").replace(",", ".").slice(0, 11) : "00:00:00.00";
  }
  if (exportPreviewStyleBadge) {
    exportPreviewStyleBadge.textContent = `${style.fontSize}px / ${style.secondaryFontSize}px · \u63cf\u8fb9 ${style.outline}`;
  }
  if (studioPreviewTime) {
    const startSec = hasCue ? parseSrtTimeToSeconds(cue.start) : null;
    studioPreviewTime.textContent = startSec !== null ? formatDuration(startSec) : "--:--";
  }
  if (studioPreviewPlayBtn) {
    const canPlay = Boolean(currentAudioFile && getPreviewBounds(cue));
    studioPreviewPlayBtn.disabled = !canPlay;
    studioPreviewPlayBtn.title = canPlay ? "试听当前字幕片段"
      : !hasCue ? "请先选择一条字幕" : !currentAudioFile ? "提取音频后可试听当前字幕" : "字幕时间范围无效";
  }
}

function recognitionSummary() {
  const engine = activeAsrEngine();
  if (engine === "funasr") return "Paraformer-zh · " + funRuntimeSummary();
  if (engine === "cohere") {
    if (cohereStatusError) return "Cohere 检测失败";
    if (!latestCohereAsrStatus) return "Cohere 检测中";
    const { runtime } = latestCohereAsrStatus;
    if (runtime?.supported === false) return "Cohere 不支持";
    const model = getCohereAsrModelInfo();
    if (!model) return "Cohere 无可用模型";
    const state = cohereAsrDownloadInProgress ? (model.downloaded ? "安装中" : "下载中")
      : model.downloaded && !runtime?.installed ? "待装引擎" : modelDiskState(model);
    return "Cohere " + cohereModelName(model) + " " + state;
  }
  if (asrModelCheckFailed) return "Whisper 检测失败";
  if (!whisperModels) return "Whisper 检测中";
  const model = selectedWhisperModel();
  const state = whisperModelBusy ? (currentDownload?.buttons.includes(downloadAsrButton) ? "下载中" : "删除中")
    : modelDiskState(model);
  return ["Whisper", model?.id, state].filter(Boolean).join(" ");
}

function renderEngineLabels() {
  const asrLabel = recognitionSummary();
  const providerVal = llmProvider?.value || "gemini";
  const providerLabels = {
    local: "\u672c\u5730\u7ffb\u8bd1",
    gemini: "Gemini",
    openai: "OpenAI",
    claude: "Claude",
    openrouter: "OpenRouter",
    "openai-compatible": "OpenAI \u517c\u5bb9",
    custom: "\u81ea\u5b9a\u4e49"
  };
  const llmLabel = providerLabels[providerVal] || providerVal;
  const combined = `${asrLabel} · ${llmLabel}`;
  for (const label of [topbarEngineLabel, footerEngineSummary]) {
    if (label && label.textContent !== combined) label.title = label.textContent = combined;
  }
}

function syncStudioRuntimeFooter() {
  footerRuntimeSummary.textContent = runtimeStatus.textContent;
}

