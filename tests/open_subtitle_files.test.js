// Subtitle files opened with the app reach the page: macOS open-file events,
// Windows/dev command-line arguments (also from a second launch), and files
// dropped on the window. The page imports each one and opens the first.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const REPO = path.join(__dirname, "..");
const { isOpenableSubtitlePath, subtitlePathsFromArgv } = require("../electron/open-files.js");
const MAIN_SOURCE = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");
const PRELOAD_SOURCE = fs.readFileSync(path.join(REPO, "electron", "preload.js"), "utf8");
const APP_SOURCE = fs.readFileSync(path.join(REPO, "app.js"), "utf8");

function extractFunction(name) {
  const match = APP_SOURCE.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\r?\\n}\\r?\\n`));
  assert.ok(match, `${name} not found in app.js`);
  return match[0];
}

test("command-line arguments yield only existing subtitle files", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "open-subtitle-argv-"));
  for (const name of ["a.srt", "B.ASS", "c.ssa", "movie.mp4", "notes.txt"]) {
    fs.writeFileSync(path.join(dir, name), "x");
  }
  fs.mkdirSync(path.join(dir, "folder.srt"));
  const argv = [
    "/Applications/AI字幕工坊.app/Contents/MacOS/AI字幕工坊",
    ".",
    "--allow-file-access-from-files",
    "a.srt",
    path.join(dir, "B.ASS"),
    "c.ssa",
    "movie.mp4",
    "notes.txt",
    "missing.srt",
    "folder.srt"
  ];
  assert.deepEqual(subtitlePathsFromArgv(argv, dir), [path.join(dir, "a.srt"), path.join(dir, "B.ASS"), path.join(dir, "c.ssa")]);
  // argv[0] is the executable, never a file to open.
  assert.deepEqual(subtitlePathsFromArgv([path.join(dir, "a.srt")], dir), []);
  assert.deepEqual(subtitlePathsFromArgv(undefined, dir), []);
  assert.equal(isOpenableSubtitlePath(path.join(dir, "movie.mp4")), false);
});

test("main process: open-file before ready, argv on launch and second launch, queue until the page asks", () => {
  const openFile = MAIN_SOURCE.indexOf('app.on("open-file"');
  const ready = MAIN_SOURCE.indexOf("app.whenReady()");
  assert.ok(openFile > 0 && openFile < ready, "open-file must be registered before whenReady");
  assert.match(MAIN_SOURCE, /app\.on\("open-file", \(event, filePath\) => \{\s*event\.preventDefault\(\);\s*deliverSubtitlePaths\(\[filePath\]\);/);
  assert.match(MAIN_SOURCE, /app\.on\("second-instance", \(event, argv, workingDirectory\) => \{[\s\S]*?deliverSubtitlePaths\(subtitlePathsFromArgv\(argv, workingDirectory\)\);/);
  assert.match(MAIN_SOURCE, /deliverSubtitlePaths\(subtitlePathsFromArgv\(process\.argv\)\);/);
  assert.match(MAIN_SOURCE, /ipcMain\.handle\("take-pending-subtitle-files", \(\) => \{\s*subtitleReceiverReady = true;\s*return pendingSubtitlePaths\.splice\(0\);/);
  assert.match(MAIN_SOURCE, /webContents\.send\("open-subtitle-files", accepted\)/);
  assert.match(MAIN_SOURCE, /"did-start-loading", \(\) => \{\s*subtitleReceiverReady = false;/);
  assert.match(PRELOAD_SOURCE, /onOpenSubtitleFiles: \(callback\) => \{\s*ipcRenderer\.on\("open-subtitle-files"/);
  assert.match(PRELOAD_SOURCE, /takePendingSubtitleFiles: \(\) => ipcRenderer\.invoke\("take-pending-subtitle-files"\)/);
});

test("page: listener registered before the early files are taken", () => {
  const listen = APP_SOURCE.indexOf("window.subtitleBridge.onOpenSubtitleFiles(openSubtitleFiles)");
  const take = APP_SOURCE.indexOf("window.subtitleBridge.takePendingSubtitleFiles?.()");
  assert.ok(listen > 0 && take > listen);
});

function loadOpenHelpers(env) {
  const source = ["openSubtitleFiles", "importSubtitleFiles", "importedSubtitleSummary", "subtitleImportRequest", "arrayBufferToBase64"].map(extractFunction).join("\n");
  const factory = new Function(
    "env",
    `let subtitleOpenQueue = Promise.resolve();
    let currentJobId = null;
    const startupSettingsReady = Promise.resolve();
    const { fetch, loadRecentJobs, showAppConfirm, getSubtitleStyleSettings, formatFetchError, targetLanguage, taskDetail } = env;
    const confirmStopActiveTask = env.confirmStopActiveTask || (async () => true);
    const ensureSubtitleEditsSaved = env.ensureSubtitleEditsSaved || (async () => true);
    const restoreJob = async (job) => { env.restored.push(job.id); currentJobId = job.id; };
    ${source}
    return { openSubtitleFiles, subtitleImportRequest };`
  );
  return factory(env);
}

test("page: each file is imported, the first is opened with a summary, failures are reported", async () => {
  const requests = [];
  const env = {
    restored: [],
    dialogs: [],
    targetLanguage: { value: "zh-CN" },
    taskDetail: { textContent: "" },
    getSubtitleStyleSettings: () => ({ fontSize: 60 }),
    formatFetchError: (error) => error.message,
    loadRecentJobs: async () => {},
    showAppConfirm: async (options) => {
      env.dialogs.push(options);
      return true;
    },
    fetch: async (url, options) => {
      const body = JSON.parse(options.body);
      requests.push({ url, body });
      if (body.filePath.endsWith("bad.srt")) {
        return { ok: false, json: async () => ({ error: "文件里没有可用的字幕条目。" }) };
      }
      const id = path.basename(body.filePath);
      return {
        ok: true,
        json: async () => ({ ok: true, job: { id }, cueCount: 12, skippedCount: 0, bilingual: id === "b.ass", video: id === "a.srt" ? "/videos/a.mp4" : "" })
      };
    }
  };
  const { openSubtitleFiles } = loadOpenHelpers(env);
  await openSubtitleFiles(["/subs/a.srt", "/subs/bad.srt", "/subs/b.ass", "", null]);
  assert.deepEqual(requests.map((request) => request.url), ["/api/import-subtitle", "/api/import-subtitle", "/api/import-subtitle"]);
  assert.deepEqual(requests[0].body, { filePath: "/subs/a.srt", targetLanguage: "zh-CN", subtitleStyle: { fontSize: 60 } });
  assert.deepEqual(env.restored, ["a.srt"]);
  assert.match(env.taskDetail.textContent, /共 12 条/);
  assert.match(env.taskDetail.textContent, /已关联同名视频 a\.mp4/);
  assert.equal(env.dialogs.length, 1);
  assert.match(env.dialogs[0].message, /bad\.srt：文件里没有可用的字幕条目。/);

  // A later open (e.g. a second Finder double-click) queues behind the first.
  await openSubtitleFiles(["/subs/b.ass"]);
  assert.deepEqual(env.restored, ["a.srt", "b.ass"]);
  assert.match(env.taskDetail.textContent, /双语字幕/);
  assert.match(env.taskDetail.textContent, /没有找到同名视频/);
});

test("page: a subtitle dropped on the window opens like Open With", () => {
  // The handler itself is covered by the multi-file drop test below.
  const isSubtitleFileName = new Function(`${extractFunction("isSubtitleFileName")}; return isSubtitleFileName;`)();
  assert.equal(isSubtitleFileName("未命名.ASS"), true);
  assert.equal(isSubtitleFileName("movie.srt"), true);
  assert.equal(isSubtitleFileName("movie.mp4"), false);
});

test("packaging associates every openable subtitle type with the app", () => {
  const { OPENABLE_SUBTITLE_EXTENSIONS } = require("../electron/open-files.js");
  const wanted = Array.from(OPENABLE_SUBTITLE_EXTENSIONS).map((extension) => extension.slice(1)).sort();
  const pkg = JSON.parse(fs.readFileSync(path.join(REPO, "package.json"), "utf8"));
  const slim = JSON.parse(fs.readFileSync(path.join(REPO, "electron-builder.slim.json"), "utf8"));
  for (const config of [pkg.build, slim]) {
    const extensions = config.fileAssociations.flatMap((association) => association.ext).sort();
    assert.deepEqual(extensions, wanted);
  }
  assert.ok(pkg.build.files.includes("electron/**"), "electron/open-files.js ships with the app");
});

test("page: a running task or unsaved edits are settled before anything is imported", async () => {
  const requests = [];
  const env = {
    restored: [],
    targetLanguage: { value: "zh-CN" },
    taskDetail: { textContent: "" },
    getSubtitleStyleSettings: () => ({}),
    formatFetchError: (error) => error.message,
    loadRecentJobs: async () => {},
    showAppConfirm: async () => true,
    fetch: async (url) => {
      requests.push(url);
      return { ok: true, json: async () => ({ ok: true, job: { id: "x" }, cueCount: 1 }) };
    }
  };
  // The user keeps the running task: no job is created on the server.
  const declined = loadOpenHelpers({ ...env, confirmStopActiveTask: async () => false });
  await declined.openSubtitleFiles(["/subs/a.srt"]);
  // Unsaved edits that fail to save: same.
  const unsaved = loadOpenHelpers({ ...env, ensureSubtitleEditsSaved: async () => false });
  await unsaved.openSubtitleFiles(["/subs/a.srt"]);
  assert.deepEqual(requests, []);
  assert.deepEqual(env.restored, []);
});

// 首页「导入字幕文件」: the desktop app picks files with a native dialog
// (paths); browser mode reads the chosen files and uploads their content.
test("home page: an import-subtitles button next to the video buttons", () => {
  const html = fs.readFileSync(path.join(REPO, "index.html"), "utf8").replace(/&#(\d+);/g, (match, code) => String.fromCharCode(Number(code)));
  assert.match(html, /<input id="subtitleInput" type="file" accept="\.srt,\.ass,\.ssa" multiple hidden \/>/);
  assert.match(html, /<button class="secondary-button" type="button" id="subtitleImportButton">导入字幕文件<\/button>/);
  assert.match(html, /<h2>拖拽视频或字幕到这里<\/h2>/);
  assert.match(APP_SOURCE, /subtitleImportButton\?\.addEventListener\("click", chooseSubtitleFiles\)/);
  const chooser = extractFunction("chooseSubtitleFiles");
  assert.match(chooser, /window\.subtitleBridge\?\.chooseSubtitles[\s\S]*openSubtitleFiles\(await window\.subtitleBridge\.chooseSubtitles\(\)\)[\s\S]*subtitleInput\.click\(\)/);
  assert.match(MAIN_SOURCE, /ipcMain\.handle\("choose-subtitles", async \(\) => \{[\s\S]*?multiSelections[\s\S]*?extensions: \["srt", "ass", "ssa"\][\s\S]*?filter\(isOpenableSubtitlePath\)/);
  assert.match(PRELOAD_SOURCE, /chooseSubtitles: \(\) => ipcRenderer\.invoke\("choose-subtitles"\)/);
});

test("page: chosen files without a local path are uploaded as base64", async () => {
  const requests = [];
  const env = {
    restored: [],
    targetLanguage: { value: "zh-CN" },
    taskDetail: { textContent: "" },
    getSubtitleStyleSettings: () => ({}),
    formatFetchError: (error) => error.message,
    loadRecentJobs: async () => {},
    showAppConfirm: async () => true,
    fetch: async (url, options) => {
      requests.push(JSON.parse(options.body));
      return { ok: true, json: async () => ({ ok: true, job: { id: "up" }, cueCount: 2, uploaded: true }) };
    }
  };
  const { openSubtitleFiles } = loadOpenHelpers(env);
  const bytes = Buffer.from("1\n00:00:01,000 --> 00:00:02,000\n你好\n", "utf8");
  const file = { name: "上传.srt", arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) };
  await openSubtitleFiles([file, "/subs/local.ass"]);
  assert.equal(requests[0].fileName, "上传.srt");
  assert.equal(Buffer.from(requests[0].contentBase64, "base64").toString("utf8"), bytes.toString("utf8"));
  assert.equal(requests[0].filePath, undefined);
  assert.equal(requests[1].filePath, "/subs/local.ass");
  assert.deepEqual(env.restored, ["up"]);
  assert.match(env.taskDetail.textContent, /浏览器上传/);
});

test("page: dropping subtitles imports every dropped subtitle file", () => {
  const dropHandler = APP_SOURCE.match(/dropZone\.addEventListener\("drop", async \(event\) => \{[\s\S]*?\n\}\);/)[0];
  assert.match(dropHandler, /const subtitleFiles = files\.filter\(\(entry\) => isSubtitleFileName\(entry\.name\)\);/);
  assert.match(dropHandler, /openSubtitleFiles\(await Promise\.all\(subtitleFiles\.map\(async \(entry\) => \(await getLocalFilePath\(entry\)\) \|\| entry\)\)\);/);
});

test("Windows second instance (e.g. double-clicking a subtitle) never starts createWindow or server, and MIME map covers .mkv/.m4v", () => {
  assert.match(
    MAIN_SOURCE,
    /if \(hasSingleInstanceLock\) \{\s*app\.whenReady\(\)\.then\(/,
    "a secondary instance without the single-instance lock must not call createWindow() or trigger port-in-use dialogs"
  );
  const mimeFn = MAIN_SOURCE.match(/function mimeFromExt\([\s\S]*?\r?\n}/)[0];
  const mimeFromExt = new Function("path", `${mimeFn}; return mimeFromExt;`)(path);
  assert.equal(mimeFromExt("movie.mkv"), "video/x-matroska");
  assert.equal(mimeFromExt("movie.m4v"), "video/mp4");
});

test("both desktop video pickers offer WMV and report its MIME type", async () => {
  const handlers = {};
  const dialogs = [];
  const start = MAIN_SOURCE.search(/const videoFileFilters =|ipcMain.handle\("choose-video"/);
  const setup = MAIN_SOURCE.slice(start, MAIN_SOURCE.indexOf("function apiHeaders("));
  const mime = new Function("ipcMain", "path", "dialog", "mainWindow", setup + "\nreturn mimeFromExt;")(
    { handle: (name, fn) => { handlers[name] = fn; } }, path,
    { showOpenDialog: (_, options) => { dialogs.push(options); return { canceled: true }; } }, null
  );
  await handlers["choose-video"]();
  await handlers["choose-videos"]();
  assert.equal(dialogs.length, 2);
  for (const dialog of dialogs) assert.ok(dialog.filters[0].extensions.includes("wmv"));
  assert.equal(mime("movie.WMV"), "video/x-ms-wmv");
});
