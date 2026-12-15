"use strict";

function childEnvironment() {
  const env = { ...process.env };
  for (const name of Object.keys(env)) {
    if (/^(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|SUBTITLE_API_TOKEN|LLM_API_KEY|LLAMA_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|OPENROUTER_API_KEY)$/i.test(name)) {
      delete env[name];
    }
  }
  env.HF_HUB_DISABLE_IMPLICIT_TOKEN = "1";
  return env;
}

// Only sanitize diagnostics. Never mutate a request, transcript or process
// output consumed by the protocol parser.
function redactDiagnostic(value, secrets = []) {
  let text = String(value || "");
  for (const secret of secrets) {
    if (secret && typeof secret === "string") text = text.replaceAll(secret, "***");
  }
  return text
    .replace(/(\b(?:https?|socks5h?):\/\/)[^\s/@]+@/gi, "$1***@")
    .replace(/(\bhttps?:\/\/[^\s?"'<>#]+)[?#][^\s"'<>]*/gi, "$1?***")
    .replace(/(\b(?:authorization|proxy-authorization|cookie|set-cookie)["']?\s*[:=]\s*)[^\r\n]*/gi, "$1***")
    .replace(/(\b(?:bearer|basic)\s+)\S+/gi, "$1***")
    .replace(/((?:^|[^\w])(?:x-api-key|x-goog-api-key|api[-_]?key|access[-_]?token|hf[-_]?token|token|password|secret|signature|key)["']?\s*[:=]\s*)(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;&}]+)/gi, "$1***")
    .replace(/\b(?:hf_|sk-|ghp_|github_pat_|AIza)[A-Za-z0-9_-]{6,}/g, "***")
    .replace(/(?:\/(?:Users|home)\/[^/\s"']+|[A-Z]:[\\/]+Users[\\/]+[^\\/"'\r\n]+)/gi, "~");
}

module.exports = { childEnvironment, redactDiagnostic };
