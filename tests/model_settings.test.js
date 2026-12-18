// Unit tests for the settings/edit-save infrastructure:
//   - handleSaveModelSettings: sessionOnlyApiKey (nested under `settings`,
//     legacy top-level spelling) keeps the key in memory only and persists
//     model-settings.json with apiKey blanked; new profiles default to session only;
//     GET serves the in-memory key back
//   - sanitizeAppSettings: diarize/maxSpeakers/chineseEngine whitelist
//   - normalizeEditedSegments: music/lowConfidence/speaker markers survive a
//     save round-trip, invalid markers are dropped, the row filter is unchanged
// Handlers run against mock req/res objects — no port is bound.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-model-settings-test-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const {
  resolveTaskLlmConfig,
  resolveHfDownloadToken,
  stripAsrConfigSecrets,
  normalizeAsrConfig,
  handleGetAppSettings,
  handleSaveAppSettings,
  sanitizeModelSettings,
  handleGetModelSettings,
  handleSaveModelSettings,
  sanitizeAppSettings,
  normalizeEditedSegments
} = require("../server.js");

const MODEL_SETTINGS_FILE = path.join(APP_DATA_DIR, "model-settings.json");

function mockReq(payload) {
  return new Readable({
    read() {
      this.push(JSON.stringify(payload));
      this.push(null);
    }
  });
}

function mockRes() {
  return {
    status: 0,
    body: "",
    writeHead(status) {
      this.status = status;
    },
    end(body) {
      this.body = body;
    },
    json() {
      return JSON.parse(this.body);
    }
  };
}

function readPersistedSettings() {
  return JSON.parse(fs.readFileSync(MODEL_SETTINGS_FILE, "utf8"));
}

// ---------------------------------------------------------------------------
// Session-only API key
// ---------------------------------------------------------------------------

test("model settings: nested settings.sessionOnlyApiKey keeps the key off disk, in memory only", async () => {
  const saveRes = mockRes();
  await handleSaveModelSettings(
    mockReq({ settings: { provider: "openai", apiKey: "sk-session-secret", sessionOnlyApiKey: true } }),
    saveRes
  );
  assert.equal(saveRes.status, 200);
  const persistedRaw = fs.readFileSync(MODEL_SETTINGS_FILE, "utf8");
  assert.ok(!persistedRaw.includes("sk-session-secret"), persistedRaw);
  assert.equal(readPersistedSettings().apiKey, "");

  // GET serves the in-memory key back while the session lives.
  const getRes = mockRes();
  await handleGetModelSettings(mockReq({}), getRes);
  assert.equal(getRes.json().settings.apiKey, "sk-session-secret");
});

test("model settings: the legacy top-level sessionOnlyApiKey spelling is still honored", async () => {
  const saveRes = mockRes();
  await handleSaveModelSettings(
    mockReq({ settings: { provider: "openai", apiKey: "sk-top-level-secret" }, sessionOnlyApiKey: true }),
    saveRes
  );
  assert.equal(saveRes.status, 200);
  const persistedRaw = fs.readFileSync(MODEL_SETTINGS_FILE, "utf8");
  assert.ok(!persistedRaw.includes("sk-top-level-secret"), persistedRaw);
  assert.equal(readPersistedSettings().apiKey, "");

  const getRes = mockRes();
  await handleGetModelSettings(mockReq({}), getRes);
  assert.equal(getRes.json().settings.apiKey, "sk-top-level-secret");
});

test("model settings: a plain save defaults to session only and replaces the previous key", async () => {
  const saveRes = mockRes();
  await handleSaveModelSettings(mockReq({ settings: { provider: "openai", apiKey: "sk-persisted" } }), saveRes);
  assert.equal(saveRes.status, 200);
  assert.equal(readPersistedSettings().apiKey, "");
  assert.equal(readPersistedSettings().sessionOnlyApiKey, true);

  const getRes = mockRes();
  await handleGetModelSettings(mockReq({}), getRes);
  assert.equal(getRes.json().settings.apiKey, "sk-persisted");
});

// ---------------------------------------------------------------------------
// App settings whitelist
// ---------------------------------------------------------------------------

test("sanitizeAppSettings: diarize/maxSpeakers/chineseEngine pass through with defaults", () => {
  const defaults = sanitizeAppSettings({});
  assert.equal(defaults.asr.diarize, true);
  assert.equal(defaults.asr.maxSpeakers, 0);
  assert.equal(defaults.asr.chineseEngine, "whisper");

  const configured = sanitizeAppSettings({
    asr: { diarize: false, maxSpeakers: 4, chineseEngine: "funasr" }
  });
  assert.equal(configured.asr.diarize, false);
  assert.equal(configured.asr.maxSpeakers, 4);
  assert.equal(configured.asr.chineseEngine, "funasr");

  // "off" follows the same boolean convention as the rest of the ASR config.
  assert.equal(sanitizeAppSettings({ asr: { diarize: "off" } }).asr.diarize, false);
});

test("sanitizeAppSettings: bogus diarize/maxSpeakers/chineseEngine values clamp to defaults", () => {
  const sanitized = sanitizeAppSettings({
    asr: { diarize: "maybe", maxSpeakers: 99, chineseEngine: "bogus" }
  });
  assert.equal(sanitized.asr.diarize, true);
  assert.equal(sanitized.asr.maxSpeakers, 0);
  assert.equal(sanitized.asr.chineseEngine, "whisper");
});

// ---------------------------------------------------------------------------
// Edited-segment normalization (save path)
// ---------------------------------------------------------------------------

test("normalizeEditedSegments: music/lowConfidence/speaker markers survive a save round-trip", () => {
  const [segment] = normalizeEditedSegments([
    {
      id: 3,
      start: "00:00:01,000",
      end: "00:00:02,000",
      sourceText: "♪歌詞♪",
      translatedText: "♪歌词♪",
      music: true,
      lowConfidence: true,
      speaker: 2
    }
  ]);
  assert.equal(segment.music, true);
  assert.equal(segment.lowConfidence, true);
  assert.equal(segment.speaker, 2);
  assert.equal(segment.id, 3);
  assert.equal(segment.translatedText, "♪歌词♪");
});

test("normalizeEditedSegments: invalid markers are dropped, the row filter is unchanged", () => {
  const segments = normalizeEditedSegments([
    { start: "00:00:01,000", end: "00:00:02,000", sourceText: "ok", music: "yes", lowConfidence: 1, speaker: -1 },
    { start: "00:00:02,000", end: "00:00:03,000", sourceText: "ok2", speaker: "x" },
    { start: "00:00:03,000", end: "00:00:04,000", sourceText: "ok3", speaker: 0 },
    { start: "", end: "00:00:05,000", sourceText: "dropped: no start" },
    { start: "00:00:05,000", end: "00:00:06,000", sourceText: "  " }
  ]);
  assert.equal(segments.length, 3);
  assert.ok(!("music" in segments[0]));
  assert.ok(!("lowConfidence" in segments[0]));
  assert.ok(!("speaker" in segments[0]));
  assert.ok(!("speaker" in segments[1]));
  assert.equal(segments[2].speaker, 0);
});

test("saving the local provider preserves the previous cloud profile even for a legacy flat client", async () => {
  const profile = { provider: "openrouter", model: "cloud/custom", apiKey: "dummy-saved", baseUrl: "https://router.invalid/api", batchSize: 18 };
  await handleSaveModelSettings(mockReq({ settings: profile }), mockRes());
  await handleSaveModelSettings(mockReq({ settings: { provider: "local", model: "hy-mt2-7b" } }), mockRes());
  const disk = readPersistedSettings();
  assert.equal(disk.apiKey, "");
  assert.equal(disk.model, "hy-mt2-7b");
  assert.equal(disk.providerProfiles.openrouter.apiKey, "");
  const restored = mockRes();
  await handleGetModelSettings(mockReq({}), restored);
  assert.equal(restored.json().settings.providerProfiles.openrouter.apiKey, profile.apiKey);
  for (const key of ["baseUrl", "model", "batchSize"]) {
    assert.equal(disk.providerProfiles.openrouter[key], profile[key]);
  }
});

test("inactive session-only and no-key profiles cannot write keys to disk or leak into another profile", async () => {
  const settings = { provider: "local", model: "hy-mt2-7b", providerProfiles: {
    openai: { model: "model-a", sessionOnlyApiKey: true, apiKey: "test-ephemeral" },
    claude: { model: "model-b", apiKey: "test-durable" },
    custom: { noApiKey: true, apiKey: "ignored-no-key" },
    invalid: { apiKey: "ignored-unknown" }
  } };
  await handleSaveModelSettings(mockReq({ settings }), mockRes());
  const disk = readPersistedSettings();
  assert.doesNotMatch(JSON.stringify(disk), /test-ephemeral|ignored-/);
  assert.equal(disk.providerProfiles.openai.sessionOnlyApiKey, true);
  assert.equal(disk.providerProfiles.claude.apiKey, "");
  const res = mockRes();
  await handleGetModelSettings(mockReq({}), res);
  const restored = res.json().settings;
  assert.equal(restored.apiKey, "");
  assert.equal(restored.providerProfiles.openai.apiKey, "test-ephemeral");
  assert.equal(restored.providerProfiles.custom.apiKey, "");
  assert.equal(restored.providerProfiles.claude.apiKey, "test-durable");
  await handleSaveModelSettings(mockReq({ settings: { provider: "openai", apiKey: "" } }), mockRes());
  const cleared = mockRes();
  await handleGetModelSettings(mockReq({}), cleared);
  assert.equal(cleared.json().settings.apiKey, "");
  assert.ok(!cleared.json().settings.providerProfiles.openai);
});

const { createSettingsStore } = require("../electron/settings-store");

// Model the Electron async API without touching an OS keychain or real settings.
function fakeVault() {
  const secrets = new Map();
  return {
    async encryptStringAsync(value) {
      const id = String(secrets.size + 1);
      secrets.set(id, value);
      return Buffer.from(id);
    },
    async decryptStringAsync(buffer) {
      const result = secrets.get(buffer.toString());
      if (!result) throw new Error("locked");
      return { result, shouldReEncrypt: false };
    }
  };
}

function isolatedStore(file, vault, sanitize = sanitizeModelSettings) {
  return createSettingsStore({ file, sanitize, storage: async () => vault, write: fs.writeFileSync });
}

test("cloud keys stay out of settings after restart, endpoint changes, overrides and failed reads", async () => {
  const file = path.join(APP_DATA_DIR, "remembered-cloud.json");
  const vault = fakeVault();
  const writer = isolatedStore(file, vault);
  const profile = { provider: "openai", baseUrl: "https://one.invalid/v1/", model: "demo" };
  await writer.update(() => ({ ...profile, apiKey: "temporary" }));
  const saved = await writer.credential({ id: profile.provider, baseUrl: profile.baseUrl,
    action: "remember", value: "test-persistent" });
  assert.equal(saved.value, undefined);
  assert.equal((await writer.read()).settings.apiKey, "");
  const reader = isolatedStore(file, vault);
  const config = { ...profile, useSavedApiKey: true };
  const run = (input, store = reader) => resolveTaskLlmConfig(input, "zh-CN", store);
  assert.equal((await run(config)).apiKey, "test-persistent");
  assert.equal((await run({ ...config, apiKey: "override" })).apiKey, "override");
  assert.equal((await run({ ...config, provider: "local" })).apiKey, "");
  assert.equal((await run({ ...config, provider: "custom", noApiKey: true })).apiKey, "");
  await assert.rejects(run({ ...config, provider: "claude" }), /无法读取/);
  await assert.rejects(run({ ...config, baseUrl: "https://other.invalid" }), /无法读取/);
  await assert.rejects(run(config, isolatedStore(file, null)), /系统授权/);
  assert.equal((await run(config)).apiKey, "test-persistent");
  assert.doesNotMatch(JSON.stringify(await reader.read()), /test-persistent|temporary|override/);
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /test-persistent|temporary|override/);
  await reader.credential({ action: "forget", id: profile.provider, baseUrl: profile.baseUrl });
  await assert.rejects(run(config), /无法读取/);
});

test("HF token is resolved only for missing pyannote models and never stored with a job", async () => {
  const config = normalizeAsrConfig({ diarize: true, diarizationEngine: "pyannote", useSavedHfToken: true });
  const calls = [];
  const store = { resolveSaved: async id => { calls.push(id); return "stub-hf"; } };
  assert.equal(await resolveHfDownloadToken(config, true, store), "");
  assert.equal(await resolveHfDownloadToken({ ...config, hfToken: "manual" }, false, store), "manual");
  assert.equal(await resolveHfDownloadToken({}, false, store), "");
  assert.deepEqual(calls, []);
  assert.equal(await resolveHfDownloadToken(config, false, store), "stub-hf");
  assert.deepEqual(calls, ["pyannote"]);
  assert.doesNotMatch(JSON.stringify(stripAsrConfigSecrets(config)), /hfToken|useSavedHfToken|stub-hf/);
  await assert.rejects(resolveHfDownloadToken(config, false, {
    resolveSaved: async () => { throw new Error("private details"); }
  }), e => /无法读取/.test(e.message) && !/private details/.test(e.message));
});

test("reading settings and changing providers never call the vault, even with mixed secrets", async () => {
  const file = path.join(APP_DATA_DIR, "quiet-start.json");
  const original = { provider: "openai", apiKey: "legacy-active", providerProfiles: {
    claude: { encryptedSecret: "untouched", model: "claude-test" }
  } };
  fs.writeFileSync(file, JSON.stringify(original));
  const store = createSettingsStore({ file, sanitize: sanitizeModelSettings, write: fs.writeFileSync,
    storage: async () => assert.fail("implicit vault access") });
  const first = await store.read();
  assert.equal(first.credentials.openai.kind, "legacy");
  assert.equal(first.credentials.claude.kind, "locked");
  assert.doesNotMatch(JSON.stringify(first), /legacy-active|untouched/);
  assert.equal(fs.readFileSync(file, "utf8"), JSON.stringify(original));
  await store.update(s => ({ provider: "local", providerProfiles: {
    openai: { ...s, model: "another" }, claude: s.providerProfiles.claude
  } }));
  const raw = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.equal(raw.providerProfiles.openai.apiKey, "legacy-active");
  assert.equal(raw.providerProfiles.claude.encryptedSecret, "untouched");
  await store.update(s => ({ provider: "claude", ...s.providerProfiles.claude, apiKey: "session-only",
    providerProfiles: { openai: s.providerProfiles.openai } }));
  assert.equal((await store.read()).settings.apiKey, "session-only");
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /session-only/);
  assert.equal(JSON.parse(fs.readFileSync(file, "utf8")).encryptedSecret, "untouched");
});

test("migration and task use affect only the selected provider, forgetting requires no vault", async () => {
  const file = path.join(APP_DATA_DIR, "legacy.json");
  const vault = fakeVault();
  const original = { provider: "openai", apiKey: "legacy-active", providerProfiles: {
    claude: { apiKey: "legacy-other", model: "claude-test" }
  } };
  fs.writeFileSync(file, JSON.stringify(original));
  const store = isolatedStore(file, vault);
  const target = { id: "openai", baseUrl: (await store.read()).settings.baseUrl };
  await assert.rejects(isolatedStore(file, null).credential({ ...target, action: "migrate" }));
  assert.equal(fs.readFileSync(file, "utf8"), JSON.stringify(original));
  assert.doesNotMatch(JSON.stringify(await store.credential({ ...target, action: "migrate" })), /legacy-active/);
  const raw = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.equal(raw.apiKey, "");
  assert.ok(raw.encryptedSecret);
  assert.equal(raw.providerProfiles.claude.apiKey, "legacy-other");
  const restarted = isolatedStore(file, vault);
  assert.equal((await restarted.read()).settings.apiKey, "");
  await assert.rejects(restarted.credential({ ...target, action: "unlock" }), /Invalid credential request/);
  assert.equal(await restarted.resolveSaved(target.id, target.baseUrl), "legacy-active");
  assert.equal((await restarted.read()).settings.apiKey, "");
  await isolatedStore(file, null).credential({ ...target, action: "forget" });
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /encryptedSecret|legacy-active/);
});

test("legacy HF token survives startup, unrelated saves and permission denial until explicit migration", async () => {
  const file = path.join(APP_DATA_DIR, "asr-legacy.json");
  fs.writeFileSync(file, JSON.stringify({ asr: { hfToken: "token-to-migrate" } }));
  let calls = 0;
  const store = createSettingsStore({ file, sanitize: sanitizeAppSettings, write: fs.writeFileSync,
    storage: async () => { calls++; throw new Error("denied"); } });
  const state = await store.read();
  assert.equal(state.credentials.pyannote.kind, "legacy");
  assert.equal(state.settings.asr.hfToken, "");
  await store.update(s => ({ ...s, asr: { ...s.asr, language: "en" } }));
  assert.equal(calls, 0);
  const before = fs.readFileSync(file, "utf8");
  const migrate = { id: "pyannote", action: "migrate" };
  await assert.rejects(store.credential(migrate), /denied/);
  await store.read();
  assert.equal(calls, 1);
  assert.equal(fs.readFileSync(file, "utf8"), before);
  const vault = fakeVault();
  await isolatedStore(file, vault, sanitizeAppSettings).credential(migrate);
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /token-to-migrate/);
  const restarted = isolatedStore(file, vault, sanitizeAppSettings);
  assert.equal((await restarted.read()).settings.asr.hfToken, "");
  assert.equal(await restarted.resolveSaved("pyannote"), "token-to-migrate");
  assert.equal((await restarted.read()).settings.asr.hfToken, "");
});

test("failed encryption, a changed URL or a swapped credential cannot overwrite or leak a key", async () => {
  const file = path.join(APP_DATA_DIR, "corrupt.json");
  const settings = { provider: "openai", apiKey: "existing", sessionOnlyApiKey: false };
  fs.writeFileSync(file, JSON.stringify(settings));
  const broken = fakeVault();
  broken.decryptStringAsync = async () => ({ result: "{}" });
  const store = isolatedStore(file, fakeVault());
  const target = { id: "openai", baseUrl: (await store.read()).settings.baseUrl };
  await assert.rejects(isolatedStore(file, broken).credential({ ...target, action: "migrate" }), /verification/);
  assert.equal(fs.readFileSync(file, "utf8"), JSON.stringify(settings));
  await store.credential({ ...target, action: "remember", value: "replacement" });
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /replacement|existing/);
  const other = "https://other.invalid";
  await store.update(s => ({ ...s, baseUrl: other, apiKey: "" }));
  await assert.rejects(store.resolveSaved(target.id, other), /context/);
  await store.update(s => ({ ...s, baseUrl: target.baseUrl }));
  assert.equal(await store.resolveSaved(target.id, target.baseUrl), "replacement");
  const raw = JSON.parse(fs.readFileSync(file, "utf8"));
  raw.provider = "claude";
  fs.writeFileSync(file, JSON.stringify(raw));
  await assert.rejects(store.resolveSaved("claude", target.baseUrl), /context/);
  assert.equal(fs.readFileSync(file, "utf8"), JSON.stringify(raw));
});

test("HF token never lands in cleartext, survives unrelated saves and clears on explicit deletion", async () => {
  const res = mockRes();
  await handleSaveAppSettings(mockReq({ settings: { asr: { hfToken: "synthetic-token", sessionOnlyHfToken: false } } }), res);
  assert.match(res.json().warning, /仅|只保留/);
  const file = path.join(APP_DATA_DIR, "app-settings.json");
  assert.doesNotMatch(fs.readFileSync(file, "utf8"), /synthetic-token/);
  await handleSaveAppSettings(mockReq({ settings: { asr: { language: "ja" } } }), mockRes());
  const read = mockRes();
  await handleGetAppSettings(mockReq({}), read);
  assert.equal(read.json().settings.asr.hfToken, "synthetic-token");
  await handleSaveAppSettings(mockReq({ settings: { asr: { hfToken: "" } } }), mockRes());
  await handleGetAppSettings(mockReq({}), read);
  assert.equal(read.json().settings.asr.hfToken, "");
});

test("explicit persistence without OS storage reports session fallback and never writes plaintext", async () => {
  const res = mockRes();
  await handleSaveModelSettings(mockReq({ settings: { provider: "custom", apiKey: "no-vault", sessionOnlyApiKey: false } }), res);
  assert.match(res.json().warning, /只保留/);
  assert.equal(readPersistedSettings().sessionOnlyApiKey, true);
  assert.doesNotMatch(fs.readFileSync(MODEL_SETTINGS_FILE, "utf8"), /no-vault/);
});
