// Regenerates every icon file from the vector master assets/app-icon.svg.
// Run: npm run build:icons (Electron rasterizes the SVG on any platform).
//
//   assets/app-icon-{16,24,32,48,64,128,256,1024}.png, app-icon.png (256)
//   assets/app-icon.ico   16-256, PNG-encoded entries (Windows exe/installer)
//   build/icon.icns       macOS: Apple's icon grid (824 px shape centred on a
//                         1024 canvas with a drop shadow), 16-1024 incl. @2x
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const ASSETS = path.join(ROOT, "assets");
const MASTER = path.join(ASSETS, "app-icon.svg");
const ICO_SIZES = [16, 24, 32, 48, 64, 128, 256];
// ICNS elements. A Retina slot may share pixels with a
// different logical size, e.g. 256@2x and 512@1x.
const ICNS_ENTRIES = [
  ["ic04", 16], ["ic11", 32],
  ["ic05", 32], ["ic12", 64],
  ["ic07", 128], ["ic13", 256],
  ["ic08", 256], ["ic14", 512],
  ["ic09", 512], ["ic10", 1024]
];

function icnsChunk(type, payload) {
  const header = Buffer.alloc(8);
  header.write(type, 0, 4, "ascii");
  header.writeUInt32BE(8 + payload.length, 4);
  return Buffer.concat([header, payload]);
}

// Finder's 16 and 32 px non-Retina slots use planar, premultiplied ARGB.
// Electron gives us BGRA pixels. Literal runs (up to 128 bytes each)
// encode both small images without a separate compression library.
function smallMacIcon(bitmap, size) {
  const pixels = size * size;
  if (bitmap.length !== pixels * 4) throw new Error("Unexpected icon bitmap dimensions");
  const bytes = [Buffer.from("ARGB")];
  for (const channel of [3, 2, 1, 0]) {
    for (let i = 0; i < pixels; i += 128) {
      const run = Buffer.alloc(129);
      run[0] = 127;
      for (let j = 0; j < 128; j++) run[j + 1] = bitmap[(i + j) * 4 + channel];
      bytes.push(run);
    }
  }
  return Buffer.concat(bytes);
}

// Thinner gaps between nine bars disappear at tray and tab sizes.
function sourceForSize(svg, size) {
  const mark = size <= 16 ? "compact" : size <= 24 ? "small" : "standard";
  return svg.replace('xlink:href="#standard"', `xlink:href="#${mark}"`);
}

function pageFor(svgDataUrl, macGrid) {
  // macOS grid: the shape occupies 824/1024 with ~100 px margins and a soft
  // shadow, so the Dock shows it at the size of other apps' icons.
  const body = macGrid
    ? `<img src="${svgDataUrl}" style="position:absolute;left:9.765625%;top:9.765625%;width:80.46875%;height:80.46875%;filter:drop-shadow(0 1.1vw 1.6vw rgba(0,0,0,0.32))">`
    : `<img src="${svgDataUrl}" style="position:absolute;left:0;top:0;width:100%;height:100%">`;
  return `<html><body style="margin:0;background:transparent;overflow:hidden">${body}</body></html>`;
}

async function render(win, svgDataUrl, size, macGrid) {
  // Render at 2x and downscale: cleaner edges at small sizes.
  const scale = size <= 256 ? 4 : 2;
  const px = size * scale;
  win.setContentSize(px, px);
  await win.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(pageFor(svgDataUrl, macGrid)));
  await new Promise((resolve) => setTimeout(resolve, 150));
  const image = await win.webContents.capturePage({ x: 0, y: 0, width: px, height: px });
  return image.resize({ width: size, height: size, quality: "best" }).toPNG();
}

function writeIco(file, entries) {
  // ICONDIR + ICONDIRENTRY[] + PNG payloads (PNG entries: Windows Vista+).
  const header = Buffer.alloc(6 + 16 * entries.length);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(entries.length, 4);
  let offset = header.length;
  entries.forEach(({ size, png }, index) => {
    const at = 6 + index * 16;
    header.writeUInt8(size >= 256 ? 0 : size, at);
    header.writeUInt8(size >= 256 ? 0 : size, at + 1);
    header.writeUInt8(0, at + 2);
    header.writeUInt8(0, at + 3);
    header.writeUInt16LE(1, at + 4);
    header.writeUInt16LE(32, at + 6);
    header.writeUInt32LE(png.length, at + 8);
    header.writeUInt32LE(offset, at + 12);
    offset += png.length;
  });
  fs.writeFileSync(file, Buffer.concat([header, ...entries.map((entry) => entry.png)]));
}

// Keep packaging independent of the rasterizer so it also works offscreen.
async function buildIconSet(rasterize, toBitmap) {
  const svg = fs.readFileSync(MASTER, "utf8");
  const flat = new Map();
  for (const size of [...ICO_SIZES, 1024]) {
    const png = await rasterize(sourceForSize(svg, size), size, false);
    flat.set(size, png);
    fs.writeFileSync(path.join(ASSETS, `app-icon-${size}.png`), png);
  }
  fs.writeFileSync(path.join(ASSETS, "app-icon.png"), flat.get(256));
  writeIco(path.join(ASSETS, "app-icon.ico"), ICO_SIZES.map((size) => ({ size, png: flat.get(size) })));

  const mac = new Map();
  const chunks = [];
  for (const [type, size] of ICNS_ENTRIES) {
    if (!mac.has(size)) {
      mac.set(size, await rasterize(sourceForSize(svg, size), size, true));
    }
    const png = mac.get(size);
    const legacy = type === "ic04" || type === "ic05";
    chunks.push(icnsChunk(type, legacy ? smallMacIcon(toBitmap(png), size) : png));
  }
  fs.mkdirSync(path.join(ROOT, "build"), { recursive: true });
  fs.writeFileSync(path.join(ROOT, "build", "icon.icns"), icnsChunk("icns", Buffer.concat(chunks)));
}

module.exports = { buildIconSet, sourceForSize };

if (process.versions.electron) {
  const { app, BrowserWindow, nativeImage } = require("electron");
  app.commandLine.appendSwitch("force-device-scale-factor", "1");
  app.disableHardwareAcceleration();
  app.whenReady().then(async () => {
    const win = new BrowserWindow({
      width: 256, height: 256, show: false, transparent: true, frame: false, useContentSize: true,
      webPreferences: { offscreen: true }
    });
    await buildIconSet((svg, size, macGrid) => {
      const url = "data:image/svg+xml;base64," + Buffer.from(svg).toString("base64");
      return render(win, url, size, macGrid);
    }, (png) => nativeImage.createFromBuffer(png).toBitmap());
    console.log("build-icons: done");
    app.exit(0);
  }).catch((error) => {
    console.error(`build-icons: ${error.message}`);
    app.exit(1);
  });
}
