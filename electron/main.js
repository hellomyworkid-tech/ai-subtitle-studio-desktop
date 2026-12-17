const { app, BrowserWindow, Menu, Notification, Tray, dialog, ipcMain, nativeImage, screen } = require("electron");
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { isOpenableSubtitlePath, subtitlePathsFromArgv } = require("./open-files");

const appRoot = app.isPackaged
  ? path.join(process.resourcesPath, "app")
  : path.join(__dirname, "..");
const port = Number(process.env.PORT || 5177);
const appUrl = `http://127.0.0.1:${port}`;
const appIconPath = path.join(appRoot, "assets", process.platform === "win32" ? "app-icon.ico" : "app-icon.png");
const serverPath = path.join(appRoot, "server.js");

// setName must precede EVERY app.getPath("userData") call: the path is
// derived from the app name and frozen on first access. Calling getPath
// earlier (e.g. for windowStatePath) pins userData to the package.json
// name (ai-subtitle-studio) instead of AI字幕工坊.
app.setName("AI字幕工坊");
app.setAppUserModelId("com.subtitle.studio");

// Packaged builds keep the window state inside APP_DATA_DIR so it travels
// with the portable folder; legacyWindowStatePath keeps upgrades readable.
const legacyWindowStatePath = path.join(app.getPath("userData"), "window-state.json");
let windowStatePath = legacyWindowStatePath;

process.env.APP_ROOT = appRoot;
process.env.APP_SETTINGS_DIR = app.getPath("userData");
// S6: packaged builds must not write data into a temp-extracted app image.
// Portable-first: keep ALL user data (jobs, models, logs, settings) next to
// the exe so copying the app folder carries everything to another machine.
// Fall back to userData only when the exe directory is not writable
// (e.g. installed under Program Files with restricted rights).
if (app.isPackaged) {
  const exeDataDir = process.env.PORTABLE_EXECUTABLE_DIR
    ? path.join(process.env.PORTABLE_EXECUTABLE_DIR, "data")
    : path.join(path.dirname(process.execPath), "data");
  const fallbackDataDir = path.join(app.getPath("userData"), "data");
  // macOS: the executable sits inside the .app bundle; writing there breaks
  // its code signature and is lost on update, so data always goes to
  // ~/Library/Application Support/AI字幕工坊.
  process.env.APP_DATA_DIR = process.platform === "darwin" || !isWritableLocation(exeDataDir)
    ? fallbackDataDir
    : exeDataDir;
  process.env.APP_SETTINGS_DIR = process.env.APP_DATA_DIR === exeDataDir ? exeDataDir : app.getPath("userData");
  // NSIS can replace the installation directory during an upgrade. Keep the
  // temporary CUDA wheels across upgrades, but leave portable builds self-contained.
  if (process.platform === "win32" && !process.env.PORTABLE_EXECUTABLE_DIR && process.env.LOCALAPPDATA) {
    process.env.APP_CUDA_CACHE_DIR = path.join(process.env.LOCALAPPDATA, "ai-subtitle-studio", "cuda-wheels");
  }
  windowStatePath = path.join(process.env.APP_DATA_DIR, "window-state.json");
}
process.env.OPEN_BROWSER = "0";
if (app.isPackaged) process.env.PYTHONDONTWRITEBYTECODE = "1";
// Tells server.js it runs inside this process: a startup failure (port in
// use) is reported through getServerStartupError instead of process.exit.
process.env.SUBTITLE_DESKTOP_SHELL = "1";

// Probe writability (create+delete a temp file) before committing to a data
// directory — exe-adjacent dirs are not writable in restricted locations.
function isWritableLocation(dir) {
  try {
    fs.mkdirSync(dir, { recursive: true });
    const probe = path.join(dir, ".write-probe");
    fs.writeFileSync(probe, "");
    fs.unlinkSync(probe);
    return true;
  } catch {
    // Don't leave an empty directory behind when the probe fails (e.g. mkdir
    // succeeded but the write did not); rmdir only removes EMPTY dirs, so
    // real user data is never at risk.
    try {
      fs.rmdirSync(dir);
    } catch {
      // Directory missing or not empty — nothing to clean up.
    }
    return false;
  }
}
process.env.ASR_ENGINE ||= "faster-whisper";
process.env.WHISPER_MODEL ||= "tiny";
process.env.ASR_DEVICE ||= "auto";
process.env.ASR_COMPUTE_TYPE ||= "auto";
process.env.HF_HUB_DISABLE_SYMLINKS_WARNING ||= "1";
if (app.isPackaged) {
  // Portable mode: model caches (whisper / pyannote) live inside the data dir
  // so copying the app folder carries them to another machine. PYANNOTE_CACHE
  // points at the hub subdir: pyannote expects the HF refs+snapshots layout.
  const hfCacheDir = path.join(process.env.APP_DATA_DIR, ".hf-cache");
  process.env.HF_HOME = hfCacheDir;
  process.env.HF_HUB_CACHE = path.join(hfCacheDir, "hub");
  process.env.PYANNOTE_CACHE = path.join(hfCacheDir, "hub");
} else {
  process.env.HF_HOME ||= path.join(app.getPath("home"), ".cache", "huggingface");
  process.env.HF_HUB_CACHE ||= path.join(process.env.HF_HOME, "hub");
}

let mainWindow = null;
let tray = null;
let isQuitting = false;
let activeTaskCount = 0;
let taskPollTimer = null;

// Subtitle files opened with the app wait here until the page asks for them
// (take-pending-subtitle-files); after that they are sent straight to it.
const pendingSubtitlePaths = [];
let subtitleReceiverReady = false;

function deliverSubtitlePaths(paths) {
  const accepted = paths.filter(isOpenableSubtitlePath);
  if (accepted.length === 0) {
    return;
  }
  if (subtitleReceiverReady && mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("open-subtitle-files", accepted);
  } else {
    pendingSubtitlePaths.push(...accepted);
  }
  showMainWindow();
}

// macOS: Finder "Open With" / double-click. Registered before "ready": when
// a file launches the app, the event fires during startup.
app.on("open-file", (event, filePath) => {
  event.preventDefault();
  deliverSubtitlePaths([filePath]);
});

ipcMain.handle("choose-subtitles", async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ["openFile", "multiSelections"],
    filters: [{ name: "Subtitles", extensions: ["srt", "ass", "ssa"] }]
  });
  if (result.canceled || !result.filePaths.length) {
    return [];
  }
  return result.filePaths.filter(isOpenableSubtitlePath);
});

ipcMain.handle("take-pending-subtitle-files", () => {
  subtitleReceiverReady = true;
  return pendingSubtitlePaths.splice(0);
});

// M31: only one app instance may run; a second launch focuses the first and
// hands over any subtitle files from its command line.
const hasSingleInstanceLock = app.requestSingleInstanceLock();
if (!hasSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", (event, argv, workingDirectory) => {
    showMainWindow();
    deliverSubtitlePaths(subtitlePathsFromArgv(argv, workingDirectory));
  });
  // Windows (and dev): the file is a command-line argument of this launch.
  deliverSubtitlePaths(subtitlePathsFromArgv(process.argv));
}

const videoFileFilters = [
  { name: "Videos", extensions: ["mp4", "mkv", "mov", "avi", "webm", "m4v", "wmv"] },
  { name: "All files", extensions: ["*"] }
];

ipcMain.handle("choose-video", async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ["openFile"],
    filters: videoFileFilters
  });
  if (result.canceled || !result.filePaths.length) {
    return null;
  }

  const filePath = result.filePaths[0];
  const stat = fs.statSync(filePath);
  return {
    path: filePath,
    name: path.basename(filePath),
    size: stat.size,
    type: mimeFromExt(filePath),
    url: pathToFileURL(filePath).href
  };
});

ipcMain.handle("choose-videos", async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ["openFile", "multiSelections"],
    filters: videoFileFilters
  });
  if (result.canceled || !result.filePaths.length) {
    return [];
  }
  return result.filePaths.map((filePath) => {
    // A file may vanish between the dialog and this stat — don't fail the
    // whole selection over one entry.
    let size = 0;
    try {
      size = fs.statSync(filePath).size;
    } catch {
      size = 0;
    }
    return {
      path: filePath,
      name: path.basename(filePath),
      size,
      type: mimeFromExt(filePath),
      url: pathToFileURL(filePath).href
    };
  });
});

function mimeFromExt(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const types = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
    ".wmv": "video/x-ms-wmv"
  };
  return types[ext] || "video/*";
}

function apiHeaders() {
  const token = process.env.SUBTITLE_API_TOKEN;
  return token ? { "x-subtitle-token": token } : {};
}

function waitForServer(timeoutMs = 15000) {
  const startedAt = Date.now();

  return new Promise((resolve, reject) => {
    const retryOrFail = () => {
      if (Date.now() - startedAt > timeoutMs) {
        reject(new Error("后端服务启动超时。"));
        return;
      }
      setTimeout(tick, 300);
    };

    const tick = () => {
      // Port taken: no point polling (another server may even answer).
      const startupError = require(serverPath).getServerStartupError?.();
      if (startupError) {
        reject(startupError);
        return;
      }
      const req = http.get(`${appUrl}/api/health`, { headers: apiHeaders() }, (res) => {
        res.resume();
        // M31: a port answer is not enough — only HTTP 200 means ready.
        if (res.statusCode === 200) {
          resolve();
          return;
        }
        retryOrFail();
      });

      req.on("error", retryOrFail);
    };

    tick();
  });
}

// Poll the backend task counter. Resolves to a number, or null on any
// transient failure so callers can decide to retry later.
function fetchActiveTasks() {
  return new Promise((resolve) => {
    const token = process.env.SUBTITLE_API_TOKEN;
    const query = token ? `?token=${encodeURIComponent(token)}` : "";
    const req = http.get(`${appUrl}/api/tasks/active${query}`, { headers: apiHeaders() }, (res) => {
      let body = "";
      res.on("data", (chunk) => {
        body += chunk;
      });
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve(null);
          return;
        }
        try {
          const parsed = JSON.parse(body);
          resolve(Number.isFinite(parsed.active) ? parsed.active : null);
        } catch {
          resolve(null);
        }
      });
    });
    req.on("error", () => resolve(null));
    req.setTimeout(5000, () => {
      req.destroy();
      resolve(null);
    });
  });
}

function startTaskPolling() {
  stopTaskPolling();
  // Only meaningful while the window is hidden to the tray; the tick is a
  // cheap no-op whenever the window is visible.
  taskPollTimer = setInterval(async () => {
    if (isQuitting || !mainWindow || mainWindow.isVisible()) {
      return;
    }
    const active = await fetchActiveTasks();
    if (active === null) {
      return;
    }
    const hadActiveTasks = activeTaskCount > 0;
    activeTaskCount = active;
    if (hadActiveTasks && active === 0) {
      stopTaskPolling();
      new Notification({ title: "AI字幕工坊", body: "任务已完成", icon: appIconPath }).show();
    }
  }, 10000);
  taskPollTimer.unref();
}

function stopTaskPolling() {
  if (taskPollTimer) {
    clearInterval(taskPollTimer);
    taskPollTimer = null;
  }
}

function showMainWindow() {
  if (!mainWindow) {
    return;
  }
  if (mainWindow.isMinimized()) {
    mainWindow.restore();
  }
  mainWindow.show();
  mainWindow.focus();
}

function forceQuit() {
  isQuitting = true;
  stopTaskPolling();
  // The tray quit path bypasses the close handler that normally persists the
  // window state, so save it here as well.
  if (mainWindow && !mainWindow.isDestroyed()) {
    saveWindowState(mainWindow);
  }
  app.quit();
}

function createTray() {
  if (tray) {
    return;
  }
  const icon16 = path.join(appRoot, "assets", "app-icon-16.png");
  const icon32 = path.join(appRoot, "assets", "app-icon-32.png");
  const icon = nativeImage.createFromPath(fs.existsSync(icon16) ? icon16 : icon32);
  if (icon.isEmpty()) {
    return;
  }
  tray = new Tray(icon);
  tray.setToolTip("AI字幕工坊");
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: "显示", click: () => showMainWindow() },
      { type: "separator" },
      { label: "退出", click: () => forceQuit() }
    ])
  );
  tray.on("click", () => showMainWindow());
}

function readWindowStateFile(filePath) {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

function loadWindowState() {
  // New location first, then the legacy userData path for upgrades.
  let state = readWindowStateFile(windowStatePath);
  if (!state && windowStatePath !== legacyWindowStatePath) {
    state = readWindowStateFile(legacyWindowStatePath);
  }
  if (!state || !Number.isFinite(state.width) || !Number.isFinite(state.height)) {
    return null;
  }
  const result = {
    width: Math.round(state.width),
    height: Math.round(state.height)
  };
  // Restore the position only if the title bar would still land on a real
  // display (a monitor may have been unplugged since the state was saved).
  if (Number.isFinite(state.x) && Number.isFinite(state.y)) {
    const isOnScreen = screen.getAllDisplays().some((display) => {
      const area = display.workArea;
      return (
        state.x >= area.x - result.width + 100 &&
        state.x <= area.x + area.width - 100 &&
        state.y >= area.y &&
        state.y <= area.y + area.height - 100
      );
    });
    if (isOnScreen) {
      result.x = Math.round(state.x);
      result.y = Math.round(state.y);
    }
  }
  if (state.isMaximized === true) {
    result.isMaximized = true;
  }
  return result;
}

function saveWindowState(win) {
  try {
    const isMaximized = win.isMaximized();
    const bounds = isMaximized ? win.getNormalBounds() : win.getBounds();
    // Packaged builds keep this in APP_DATA_DIR, which may not exist yet.
    fs.mkdirSync(path.dirname(windowStatePath), { recursive: true });
    fs.writeFileSync(windowStatePath, JSON.stringify({ ...bounds, isMaximized }));
  } catch {
    // State persistence is best-effort.
  }
}

async function createWindow() {
  require(serverPath);
  await waitForServer();

  const windowState = loadWindowState();
  mainWindow = new BrowserWindow({
    width: windowState ? windowState.width : 1440,
    height: windowState ? windowState.height : 900,
    x: windowState ? windowState.x : undefined,
    y: windowState ? windowState.y : undefined,
    minWidth: 1360,
    minHeight: 760,
    title: "AI字幕工坊",
    icon: appIconPath,
    backgroundColor: "#131519",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  });

  if (windowState && windowState.isMaximized) {
    mainWindow.maximize();
  }

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  // A reloading page has not registered its listener yet: queue until it asks.
  mainWindow.webContents.on("did-start-loading", () => {
    subtitleReceiverReady = false;
  });

  mainWindow.on("show", () => stopTaskPolling());
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
  // Closing with tasks running minimizes to the tray instead of exiting; the
  // tray menu "退出" entry (or a close with no active tasks) really quits.
  mainWindow.on("close", (event) => {
    if (isQuitting) {
      return;
    }
    event.preventDefault();
    const win = mainWindow;
    saveWindowState(win);
    void (async () => {
      let active = await fetchActiveTasks();
      // The tray "退出" entry may have torn the window down mid-check.
      if (isQuitting || win.isDestroyed()) {
        return;
      }
      if (active === null) {
        // A transient failure (server busy or restarting) must not quit the
        // app over possibly-running tasks — confirm once before deciding.
        await new Promise((resolve) => setTimeout(resolve, 1500));
        if (isQuitting || win.isDestroyed()) {
          return;
        }
        active = await fetchActiveTasks();
      }
      if (isQuitting || win.isDestroyed()) {
        return;
      }
      if (active === null) {
        // Still unreachable: hide to the tray instead of exiting so any
        // running task survives; the poll keeps watching in the background.
        win.hide();
        startTaskPolling();
        return;
      }
      if (active > 0) {
        activeTaskCount = active;
        win.hide();
        startTaskPolling();
        return;
      }
      isQuitting = true;
      stopTaskPolling();
      win.destroy();
    })();
  });

  createTray();

  const token = process.env.SUBTITLE_API_TOKEN;
  await mainWindow.loadURL(token ? `${appUrl}/?token=${encodeURIComponent(token)}` : appUrl);
}

if (hasSingleInstanceLock) {
  app.whenReady().then(() => {
    // Local builds have no release feed. Do not contact an unverified
    // update repository or send the local version to a placeholder URL.
    createWindow()
      .catch((error) => {
        dialog.showErrorBox("AI字幕工坊启动失败", error.message || String(error));
        app.quit();
      });
  });
}

// M32: never leave spawned ffmpeg/python children behind on exit.
app.on("before-quit", () => {
  isQuitting = true;
  stopTaskPolling();
  try {
    const resolved = require.resolve(serverPath);
    if (require.cache[resolved]) {
      require(resolved).killAllTrackedProcesses?.();
    }
  } catch {
    // Server module not loaded or cleanup unavailable — nothing more to do.
  }
});

// macOS: clicking the Dock icon brings back a window hidden to the tray
// (closing with tasks running hides it instead of quitting).
app.on("activate", () => {
  showMainWindow();
});

app.on("window-all-closed", () => {
  app.quit();
});
