// Japanese recognition on MLX: on a full Japanese dialogue sample large-v3
// (decoded without the previous window's text) scored CER 0.178 and missed 36
// lines where large-v2 scored 0.308 and missed 152; translated by the local
// model that was COMET 71.4 against 65.9. So on Apple Silicon the model list
// marks large-v3 as recommended and preselects it for download. faster-whisper
// (Windows) showed no such gap, so its list is unchanged.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "asr-recommendation-"));

const { listAsrModels } = require("../server.js");

function withBackend(backend, fn) {
  const saved = process.env.ASR_BUILTIN_BACKEND;
  process.env.ASR_BUILTIN_BACKEND = backend;
  try {
    return fn();
  } finally {
    if (saved === undefined) {
      delete process.env.ASR_BUILTIN_BACKEND;
    } else {
      process.env.ASR_BUILTIN_BACKEND = saved;
    }
  }
}

test("on MLX the model list recommends large-v3 and nothing else", () => {
  const models = withBackend("mlx", () => listAsrModels());
  assert.deepEqual(models.filter((model) => model.recommended).map((model) => model.id), ["large-v3"]);
});

test("faster-whisper (Windows) recommends nothing, as before", () => {
  const models = withBackend("faster-whisper", () => listAsrModels());
  assert.deepEqual(models.filter((model) => model.recommended), []);
});

test("the settings label the recommended model and preselect it for download", () => {
  const app = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
  assert.match(app, /function asrModelOptionLabel\(model\) \{\s*return model\.recommended \? `\$\{model\.label\}（推荐）` : model\.label;/);
  const refresh = app.slice(app.indexOf("async function refreshAsrModels("));
  assert.match(refresh, /option\.textContent = asrModelOptionLabel\(model\);/);
  assert.match(refresh, /const recommendedMissing = missing\.find\(\(model\) => model\.recommended\);\s*if \(recommendedMissing\) \{\s*downloadAsrModel\.value = recommendedMissing\.id;/);
});
