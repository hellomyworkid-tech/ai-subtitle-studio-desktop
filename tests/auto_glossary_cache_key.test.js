// The auto-glossary cache held one entry per job keyed by the source text
// only: after translating to Chinese, switching the target language and
// translating again reused the source -> Chinese term list in the English
// (or Korean...) prompt. The key now covers the target language too.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-glossary-key-test-"));

const { autoGlossaryCacheKey } = require("../server.js");

test("the auto-glossary cache key depends on the target language", () => {
  const text = "星見野先生はどちらに？\n留守でございます。";
  assert.equal(autoGlossaryCacheKey(text, "zh-CN"), autoGlossaryCacheKey(text, "zh-CN"));
  assert.notEqual(autoGlossaryCacheKey(text, "zh-CN"), autoGlossaryCacheKey(text, "en"));
  assert.notEqual(autoGlossaryCacheKey(text, "zh-CN"), autoGlossaryCacheKey(`${text}。`, "zh-CN"));
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  assert.match(source, /const sourceHash = autoGlossaryCacheKey\(fullText, targetLanguage\);/);
});
