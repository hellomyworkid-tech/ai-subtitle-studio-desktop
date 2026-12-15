// Regression checks for the Pro Studio UI redesign:
// - Fixed 100vh desktop layout so switching workflow stages never grows window height
// - Darkroom default + Daylight theme toggle tokens
// - Full-width resizable bottom console dock with 3-step presets and Cmd/Ctrl+J toggle
// - Live 16:9 Cinema Subtitle Preview & WAV audition controls
// - Frontend speaker color palette matches server.js ASS_SPEAKER_COLOR_PALETTE 1-to-1
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const REPO = path.join(__dirname, "..");
const HTML = fs.readFileSync(path.join(REPO, "index.html"), "utf8");
const CSS = fs.readFileSync(path.join(REPO, "styles.css"), "utf8");
const APP = fs.readFileSync(path.join(REPO, "app.js"), "utf8");
const SERVER = fs.readFileSync(path.join(REPO, "server.js"), "utf8");
const MAIN = fs.readFileSync(path.join(REPO, "electron", "main.js"), "utf8");

test("layout locks viewport to 100vh so workbench height never stretches the window", () => {
  assert.match(CSS, /\.app-shell\s*\{[\s\S]*?height:\s*100vh;[\s\S]*?overflow:\s*hidden;/);
  assert.match(CSS, /\.subtitle-table-wrap\s*\{[\s\S]*?flex:\s*1;[\s\S]*?min-height:\s*0;[\s\S]*?overflow-y:\s*auto;/);
  assert.match(CSS, /\.queue-panel\.is-collapsed\s*\{\s*display:\s*none;\s*\}/);
});

test("Darkroom and Daylight theme tokens are defined and Electron starts dark", () => {
  assert.match(HTML, /<html lang="zh-CN" data-theme="dark">/);
  assert.match(HTML, /id="themeToggleButton"/);
  assert.match(CSS, /html\[data-theme="dark"\]\s*\{/);
  assert.match(CSS, /html\[data-theme="light"\]\s*\{/);
  assert.match(MAIN, /backgroundColor:\s*"#131519"/);
});

test("full-width bottom console dock has resize handle, tabs, presets, and copy control", () => {
  for (const id of [
    "bottomLogDock",
    "logResizeHandle",
    "dockTabLog",
    "dockTabBatch",
    "dockTabHistory",
    "copyLogButton",
    "railLogToggle",
    "footerLogToggle"
  ]) {
    assert.match(HTML, new RegExp(`id="${id}"`), `missing #${id} in index.html`);
  }
  assert.match(HTML, /data-dock-size="0"/);
  assert.match(HTML, /data-dock-size="200"/);
  assert.match(HTML, /data-dock-size="340"/);
  assert.match(APP, /String\(event\.key \|\| ""\)\.toLowerCase\(\) === "j"/);
});

test("live 16:9 cinema preview, WAV audition, and subtitle search/speaker filters are wired", () => {
  for (const id of [
    "studioPreviewCard",
    "studioPreviewStage",
    "studioPreviewTranslated",
    "studioPreviewSource",
    "studioPreviewPlayBtn",
    "studioPreviewAudio",
    "exportPreviewStage",
    "subtitleSearchInput",
    "subtitleSpeakerFilters"
  ]) {
    assert.match(HTML, new RegExp(`id="${id}"`), `missing #${id} in index.html`);
  }
  assert.match(APP, /function updateLiveSubtitlePreviews\(\)/);
  assert.match(APP, /function toggleStudioPreviewAudio\(\)/);
  assert.match(APP, /function mountSettingsBlocksInDrawer\(\)/);
  assert.match(APP, /function restoreSettingsBlocksFromDrawer\(\)/);
});

test("frontend speaker hex palette matches server.js ASS_SPEAKER_COLOR_PALETTE (BBGGRR -> RRGGBB)", () => {
  const serverBlock = SERVER.match(/const ASS_SPEAKER_COLOR_PALETTE = \[([\s\S]*?)\];/);
  const appBlock = APP.match(/const STUDIO_SPEAKER_HEX_PALETTE = \[([\s\S]*?)\];/);
  assert.ok(serverBlock, "server ASS_SPEAKER_COLOR_PALETTE found");
  assert.ok(appBlock, "app STUDIO_SPEAKER_HEX_PALETTE found");

  const expectedHex = [...serverBlock[1].matchAll(/&H([0-9A-F]{2})([0-9A-F]{2})([0-9A-F]{2})&/gi)].map(
    ([, bb, gg, rr]) => `#${rr}${gg}${bb}`.toLowerCase()
  );
  const actualHex = [...appBlock[1].matchAll(/#[0-9a-f]{6}/gi)].map((m) => m[0].toLowerCase());
  assert.equal(expectedHex.length, 8);
  assert.deepEqual(actualHex, expectedHex);
});

test("mountSettingsBlocksInDrawer unhides llm/asr/style blocks even when already inside their drawer page (before selecting a video)", () => {
  const vm = require("node:vm");
  const fnMatch = APP.match(/function mountSettingsBlocksInDrawer\(\) \{[\s\S]*?\r?\n\}/);
  assert.ok(fnMatch, "mountSettingsBlocksInDrawer found");

  const makeEl = (initiallyHidden = false, initiallyContained = true) => {
    const classes = new Set(initiallyHidden ? ["hidden"] : []);
    const appended = [];
    return {
      classes,
      appended,
      classList: {
        remove: (c) => classes.delete(c),
        contains: (c) => classes.has(c)
      },
      contains: () => initiallyContained,
      append: (child) => appended.push(child)
    };
  };

  // Before selecting a video, llmSettingsBlock starts hidden AND is still a child of llmPage.
  const asrBlock = makeEl(true, false);
  const llmBlock = makeEl(true, false);
  const styleBlock = makeEl(true, false);
  const asrPage = makeEl(false, true);
  const llmPage = makeEl(false, true);
  const stylePage = makeEl(false, false);

  const ctx = {
    asrSettingsBlock: asrBlock,
    llmSettingsBlock: llmBlock,
    styleSettingsBlock: styleBlock,
    document: {
      querySelector(sel) {
        if (sel === '[data-settings-page="asr"]') return asrPage;
        if (sel === '[data-settings-page="llm"]') return llmPage;
        if (sel === '[data-settings-page="style"]') return stylePage;
        return null;
      }
    }
  };
  vm.runInNewContext(`${fnMatch[0]}\nmountSettingsBlocksInDrawer();`, ctx);

  assert.equal(asrBlock.classList.contains("hidden"), false, "asrSettingsBlock must be visible in drawer");
  assert.equal(llmBlock.classList.contains("hidden"), false, "llmSettingsBlock must be visible even when already inside llmPage");
  assert.equal(styleBlock.classList.contains("hidden"), false, "styleSettingsBlock must be visible in drawer");
  assert.equal(llmPage.appended.length, 0, "already-contained llmBlock is not re-appended");
  assert.deepEqual(stylePage.appended, [styleBlock], "detached styleBlock is appended to stylePage");
});
