const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const crypto = require("node:crypto");

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-secrets-"));
process.env.APP_DATA_DIR = dir;
process.env.APP_SETTINGS_DIR = dir;
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.SUBTITLE_API_TOKEN = "local-only-test";
process.env.HF_TOKEN = "not-for-subprocesses";
process.env.LLM_API_KEY = "not-for-model-downloaders";
const {
  appendTaskLog, handleTaskStatus, makeChildEnv, fetchJsonWithTimeout,
  verifyDownload, downloadFileWithRedirects
} = require("../server");
const { redactDiagnostic } = require("../electron/privacy");
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));

test("child environment strips inherited credentials and keeps explicit per-command secrets", () => {
  const clean = makeChildEnv();
  assert.equal(clean.HF_TOKEN, undefined);
  assert.equal(clean.LLM_API_KEY, undefined);
  assert.equal(clean.SUBTITLE_API_TOKEN, undefined);
  assert.equal(clean.HF_HUB_DISABLE_IMPLICIT_TOKEN, "1");
  assert.equal(makeChildEnv({ env: { HF_TOKEN: "one-use" } }).HF_TOKEN, "one-use");
  assert.equal(process.env.HF_TOKEN, "not-for-subprocesses");
});

test("task log and status omit credentials, signed URLs, model result text and home directory names", () => {
  const values = [
    "Authorization: Bearer private-bearer",
    "Cookie: session=private-session; second=private-cookie",
    '{"apiKey":"private-api","hfToken":"private-hf"}',
    "https://private-account:private-pass@example.invalid/path?X-Amz-Signature=private-signed",
    "C:\\Users\\private-windows\\folder /Users/private-mac/file /home/private-user/file",
    "local-only-test",
    '{"ok":true,"text":"private-text","turns":[]}'
  ];
  appendTaskLog("test", values.join("\n"));
  const file = fs.readFileSync(path.join(dir, "logs", "task-test.log"), "utf8");
  let status;
  handleTaskStatus("test", { writeHead() {}, end(body) { status = body; } });
  for (const source of [file, status]) {
    assert.doesNotMatch(source, /private-|local-only-test/);
    assert.match(source, /example\.invalid/);
  }
  assert.equal(redactDiagnostic("transcription completed in 24s"), "transcription completed in 24s");
});

test("provider blocks redirects and redacts keys echoed in upstream errors", async t => {
  t.mock.method(global, "fetch", async (_, options) => {
    assert.equal(options.redirect, "error");
    return { ok: false, json: async () => ({ error: { message: "Rejected synthetic-value" } }) };
  });
  await assert.rejects(fetchJsonWithTimeout("https://api.invalid", {
    headers: { "x-goog-api-key": "synthetic-value" }
  }, 500), /Rejected \*\*\*/);
});

test("executable archive requires an exact SHA-256 even if the size matches", async () => {
  const file = path.join(dir, "download.part");
  const pin = crypto.createHash("sha256").update("good").digest("hex");
  fs.writeFileSync(file, "good");
  await verifyDownload(file, pin, "test");
  fs.writeFileSync(file, "edit");
  await assert.rejects(verifyDownload(file, pin, "test"), /SHA-256/);
  await assert.rejects(verifyDownload(file, "", "test"), /SHA-256/);
  await assert.rejects(downloadFileWithRedirects("http://example.invalid/app", file), /HTTPS/);
  await assert.rejects(downloadFileWithRedirects("https://user:password@example.invalid/app", file), /HTTPS/);
});
