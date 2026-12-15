// App icon set (npm run build:icons): one vector master, font-independent,
// and every packaged icon carries the sizes its platform asks for.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const read = (relative) => fs.readFileSync(path.join(ROOT, relative));
const pngSize = (buffer) => [buffer.readUInt32BE(16), buffer.readUInt32BE(20)];

test("the vector master needs no installed font", () => {
  const svg = read("assets/app-icon.svg").toString("utf8");
  assert.doesNotMatch(svg, /<text/);
  assert.match(svg, /<path d="/);
});

test("PNG icons are rendered at their nominal sizes, up to 1024", () => {
  for (const size of [16, 24, 32, 48, 64, 128, 256]) {
    assert.deepEqual(pngSize(read(`assets/app-icon-${size}.png`)), [size, size], `app-icon-${size}.png`);
  }
  assert.deepEqual(pngSize(read("assets/app-icon.png")), [256, 256]);
  assert.deepEqual(pngSize(read("assets/app-icon-1024.png")), [1024, 1024]);
});

test("the Windows .ico carries 16-256 px PNG entries", () => {
  const ico = read("assets/app-icon.ico");
  assert.equal(ico.readUInt16LE(2), 1);
  const count = ico.readUInt16LE(4);
  const sizes = [];
  for (let index = 0; index < count; index += 1) {
    const at = 6 + index * 16;
    const width = ico.readUInt8(at) || 256;
    const offset = ico.readUInt32LE(at + 12);
    assert.equal(ico.toString("latin1", offset + 1, offset + 4), "PNG", `entry ${width}`);
    assert.deepEqual(pngSize(ico.subarray(offset)), [width, width]);
    const bytes = ico.readUInt32LE(at + 8);
    assert.deepEqual(ico.subarray(offset, offset + bytes), read(`assets/app-icon-${width}.png`));
    sizes.push(width);
  }
  assert.deepEqual(sizes, [16, 24, 32, 48, 64, 128, 256]);
});

test("macOS has matching 1x and 2x images at each Dock and Finder size", () => {
  const icns = read("build/icon.icns");
  assert.equal(icns.toString("ascii", 0, 4), "icns");
  assert.equal(icns.readUInt32BE(4), icns.length);
  const images = {};
  for (let at = 8; at < icns.length;) {
    const type = icns.toString("ascii", at, at + 4);
    const length = icns.readUInt32BE(at + 4);
    assert.ok(length > 8 && at + length <= icns.length);
    const image = icns.subarray(at + 8, at + length);
    if (type === "ic04" || type === "ic05") {
      assert.equal(image.toString("ascii", 0, 4), "ARGB", type);
      let samples = 0;
      for (let i = 4; i < image.length;) {
        const run = image[i++];
        samples += run < 128 ? run + 1 : run - 125;
        i += run < 128 ? run + 1 : 1;
        assert.ok(i <= image.length);
      }
      images[type] = Math.sqrt(samples / 4);
    } else {
      assert.equal(image.toString("ascii", 1, 4), "PNG", type);
      const [width, height] = pngSize(image);
      assert.equal(width, height);
      images[type] = width;
    }
    at += length;
  }
  assert.deepEqual(images, {
    ic04: 16, ic11: 32, ic05: 32, ic12: 64, ic07: 128, ic13: 256,
    ic08: 256, ic14: 512, ic09: 512, ic10: 1024
  });
});

test("the studio header and browser tabs use the new small icons", () => {
  const html = read("index.html").toString("utf8");
  assert.match(html, /<img class="brand-mark"[^>]+src="\.\/assets\/app-icon-24\.png"[^>]+app-icon-48\.png 2x/);
  for (const size of [16, 32]) {
    assert.ok(html.includes(`rel="icon" sizes="${size}x${size}" href="./assets/app-icon-${size}.png"`));
  }
  assert.deepEqual(read("assets/app-icon.png"), read("assets/app-icon-256.png"));
});

test("tray and tab sizes select the simplified wave in the vector master", () => {
  const { sourceForSize } = require("../scripts/build-icons");
  const svg = read("assets/app-icon.svg").toString("utf8");
  for (const [size, mark] of [[16, "compact"], [24, "small"], [32, "standard"], [1024, "standard"]]) {
    assert.ok(svg.includes(`id="${mark}"`));
    assert.ok(sourceForSize(svg, size).includes(`xlink:href="#${mark}"`));
  }
});
