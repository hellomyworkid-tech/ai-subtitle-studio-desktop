"use strict";

const fs = require("node:fs");

// The server is also run directly by Node. Never replace OS-backed encryption
// with a key kept next to the settings file or Linux's plaintext fallback.
async function desktopStorage() {
  if (!process.versions.electron || process.type !== "browser") return null;
  const { safeStorage } = require("electron");
  if (!await safeStorage.isAsyncEncryptionAvailable()) return null;
  if (process.platform === "linux" && ["basic_text", "unknown"].includes(safeStorage.getSelectedStorageBackend())) return null;
  return safeStorage;
}

function slots(settings) {
  if (settings.asr) {
    return [{ profile: settings.asr, field: "hfToken", flag: "sessionOnlyHfToken", id: "pyannote" }];
  }
  return [settings, ...Object.values(settings.providerProfiles)].map(profile => ({
    profile, field: "apiKey", flag: "sessionOnlyApiKey", id: profile.provider
  }));
}

function contextFor({ id, profile }) {
  return JSON.stringify([id, profile.baseUrl || ""]);
}

function itemFor(raw, id, active = raw.provider) {
  if (id === "pyannote") return raw.asr;
  return active === id ? raw : raw.providerProfiles?.[id];
}

function storedCredential(item, slot) {
  if (!item?.encryptedSecret && !item?.[slot.field]) return null;
  return {
    kind: item.encryptedSecret ? "locked" : "legacy",
    baseUrl: item.credentialBaseUrl ?? slot.profile.baseUrl ?? ""
  };
}

// Keep temporary input in memory separately from the encrypted credentials.
// Reading preferences never opens the vault. Only a backend operation using
// one specific provider (or a confirmed save/migration) needs vault access.
function createSettingsStore({ file, sanitize, write, storage = desktopStorage }) {
  let memory = new Map();
  let tail = Promise.resolve();
  function queue(action) {
    const pending = tail.then(action);
    tail = pending.catch(() => {});
    return pending;
  }

  function load() {
    if (!fs.existsSync(file)) return { raw: null, settings: null, credentials: {} };
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    const settings = sanitize(raw);
    const credentials = {};
    for (const slot of slots(settings)) {
      const saved = storedCredential(itemFor(raw, slot.id, settings.provider), slot);
      if (saved) credentials[slot.id] = saved;
      slot.profile[slot.field] = slot.profile.noApiKey ? "" : memory.get(contextFor(slot)) || "";
      slot.profile[slot.flag] = true;
    }
    return { raw, settings, credentials };
  }

  function update(build) {
    const state = load();
    const settings = sanitize(build(state.settings));
    const disk = structuredClone(settings);
    const next = new Map();
    let warning = "";
    for (const slot of slots(settings)) {
      const { profile, field, flag, id } = slot;
      const target = itemFor(disk, id);
      if (profile[field]) {
        next.set(contextFor(slot), profile[field]);
        if (!profile[flag]) warning = "新密钥只保留到本次退出。如需长期保存，请点击“记住密钥”。";
      }
      profile[flag] = true;
      target[field] = "";
      target[flag] = true;
      const saved = state.credentials[id];
      if (!saved) continue;
      const original = itemFor(state.raw, id, state.settings.provider);
      const key = saved.kind === "locked" ? "encryptedSecret" : field;
      target[key] = original[key];
      target[flag] = false;
      // Editing a URL must never silently rebind a saved credential.
      if (saved.baseUrl !== (target.baseUrl || "")) target.credentialBaseUrl = saved.baseUrl;
    }
    for (const id of Object.keys(state.credentials)) {
      if (!itemFor(disk, id)) throw new Error("Cannot drop a saved credential on a preferences write");
    }
    write(file, JSON.stringify(disk, null, 2));
    memory = next;
    return { settings, warning };
  }

  async function credential({ action, id, baseUrl = "", value = "" }, forTask = false) {
    const { raw, settings, credentials } = load();
    const slot = settings && slots(settings).find(s => s.id === id);
    if (!slot || baseUrl !== (slot.profile.baseUrl || "")) throw new Error("Stale credential request");
    const item = itemFor(raw, id, settings.provider);
    const saved = credentials[id];
    const context = contextFor(slot);
    if (!forTask && action === "forget") {
      delete item.encryptedSecret;
      delete item.credentialBaseUrl;
      item[slot.field] = "";
      item[slot.flag] = true;
      write(file, JSON.stringify(raw, null, 2));
      memory.delete(context);
      return { id, credential: null };
    }
    if (slot.profile.noApiKey || (!forTask && !["migrate", "remember"].includes(action))) {
      throw new Error("Invalid credential request");
    }
    if (!forTask && action === "remember") {
      if (typeof value !== "string" || !value.trim()) throw new Error("Empty credential");
      value = value.trim();
    } else {
      const expected = forTask ? "locked" : "legacy";
      if (saved?.kind !== expected || saved.baseUrl !== baseUrl) throw new Error("Invalid credential context");
      if (!forTask) value = item[slot.field];
    }
    const vault = await storage();
    if (!vault) throw new Error("Secure storage unavailable");
    let rewrite = !forTask;
    if (!rewrite) {
      const result = await vault.decryptStringAsync(Buffer.from(item.encryptedSecret, "base64"));
      const decoded = JSON.parse(result.result);
      if (decoded.context !== context || typeof decoded.value !== "string" || !decoded.value) {
        throw new Error("Invalid credential context");
      }
      value = decoded.value;
      rewrite = result.shouldReEncrypt;
    }
    if (rewrite) {
      const sealed = await vault.encryptStringAsync(JSON.stringify({ context, value }));
      const check = JSON.parse((await vault.decryptStringAsync(sealed)).result);
      if (check.context !== context || check.value !== value) throw new Error("Credential verification failed");
      item.encryptedSecret = sealed.toString("base64");
      delete item.credentialBaseUrl;
      item[slot.field] = "";
      item[slot.flag] = false;
      write(file, JSON.stringify(raw, null, 2));
    }
    // Do not put a decrypted secret into settings responses or the renderer.
    if (forTask) return value;
    memory.delete(context);
    return { id, credential: { kind: "locked", baseUrl } };
  }

  return {
    read: () => queue(() => {
      const { settings, credentials } = load();
      return { settings, credentials };
    }),
    update: build => queue(() => update(build)),
    credential: request => queue(() => credential(request)),
    resolveSaved: (id, baseUrl = "") => queue(() => credential({ id, baseUrl }, true))
  };
}

module.exports = { createSettingsStore };
