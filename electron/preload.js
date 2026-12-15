const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("subtitleBridge", {
  chooseVideo: () => ipcRenderer.invoke("choose-video"),
  chooseVideos: () => ipcRenderer.invoke("choose-videos"),
  // Subtitle files opened with the app: register the listener first, then
  // take the ones that arrived before the page was ready.
  onOpenSubtitleFiles: (callback) => {
    ipcRenderer.on("open-subtitle-files", (_event, paths) => callback(Array.isArray(paths) ? paths : []));
  },
  takePendingSubtitleFiles: () => ipcRenderer.invoke("take-pending-subtitle-files"),
  // 首页「导入字幕文件」: native picker, returns local paths.
  chooseSubtitles: () => ipcRenderer.invoke("choose-subtitles"),
  getFilePath: (file) => {
    try {
      return webUtils.getPathForFile(file) || "";
    } catch {
      return "";
    }
  }
});
