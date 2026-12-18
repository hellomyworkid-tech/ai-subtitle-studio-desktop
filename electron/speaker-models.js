"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { sha256File } = require("./resumable-download");

// Only the assets used for audio diarization. Exclude sample media and video-only ONNX files.
// Rows are [filename, bytes, SHA-256]. HF revisions are immutable. ModelScope
// returns the digests in /repo/files and the HF configs match their Git blobs.
const SPEAKER_CATALOG = {
  pyannote: [
    {
      repo: "pyannote/speaker-diarization-3.1", revision: "84fd25912480287da0247647c3d2b4853cb3ee5d", label: "分离配置",
      files: [
        ["config.yaml", 469, "04ad9cd59a93c3a7c754200ecc9e1c4ba87bf1657ef8a4debf7555e711daeeda"]
      ]
    },
    {
      repo: "pyannote/segmentation-3.0", revision: "e66f3d3b9eb0873085418a7b813d3b369bf160bb", label: "说话人分割",
      files: [
        ["config.yaml", 399, "fa65a47a751602f04cc570135007d76859b69e8f9f1bfdf5878a5145980d4263"],
        ["pytorch_model.bin", 5905440, "da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298"]
      ]
    },
    {
      repo: "pyannote/wespeaker-voxceleb-resnet34-LM", revision: "837717ddb9ff5507820346191109dc79c958d614", label: "声纹提取",
      files: [
        ["config.yaml", 221, "6ff718cff3c5d7a4493537ab7f4780cad7e3d32453f59099b4076aefa07a9974"],
        ["pytorch_model.bin", 26645418, "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56"]
      ]
    }
  ],
  funasr: [
    {
      repo: "iic/speech_campplus_speaker-diarization_common", revision: "master", label: "分离配置",
      files: [
        ["config.yaml", 538, "dc99defb2de71fe20e800f14b5c644645607a63cffeb60b5c9f1321d621b61b9"],
        ["configuration.json", 507, "406f6ec313e6e359b6d8605afaa520a3180b5ac33ef2e4e90114a92e3f886dd1"]
      ]
    },
    {
      repo: "damo/speech_campplus_sv_zh-cn_16k-common", revision: "v2.0.2", label: "声纹提取",
      files: [
        ["campplus_cn_common.bin", 28036335, "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"],
        ["config.yaml", 537, "17342041bd5b22f6fd7e32f6e7a267b0bf65f018c0a721bada6547e3d28fbfc9"],
        ["configuration.json", 581, "6f7acaf1e81ca121f4a3c71b6ddb66beec24350a3ef330e2c846f17829176a8f"]
      ]
    },
    {
      repo: "damo/speech_campplus-transformer_scl_zh-cn_16k-common", revision: "v1.0.0", label: "换人检测",
      files: [
        ["campplus_cn_encoder.pt", 27280631, "104c182d5865349a4c9a087e2adfe1b0e27f7e989e9b9ec1a9b9566b624413ef"],
        ["configuration.json", 453, "d1aaac1fe468a9efdbde606b69ab527146a651e4a91fb10b49a051f77ae01b2f"],
        ["transformer_backend.pt", 10740984, "dd9fb813a66927413fce473087326ca0c66aa049bc1d4fa3064f188fcb102a97"]
      ]
    },
    {
      repo: "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch", revision: "v2.0.2", label: "语音检测",
      files: [
        ["am.mvn", 8040, "6820fef9687708c4fc3fab2530179c8fcea6262daa25514380056cd8f6eb1754"],
        ["config.yaml", 1215, "486861ca26ddb79081663b6179cb204c6bfae71c52f04aafc48a9e9d8dde1e93"],
        ["configuration.json", 366, "db71666c971cb16cc7f52988a6335ac39b79a845e95155ec2cbd1cc79bfd8abf"],
        ["model.pb", 1721366, "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5"]
      ]
    }
  ]
};

function modelUrl(engine, group, name) {
  if (engine === "pyannote") {
    return "https://huggingface.co/" + group.repo + "/resolve/" + group.revision + "/" + name;
  }
  return "https://modelscope.cn/api/v1/models/" + group.repo + "/repo?Revision=" +
    encodeURIComponent(group.revision) + "&FilePath=" + encodeURIComponent(name);
}

function fileInfo(file) {
  const stat = fs.statSync(file, { throwIfNoEntry: false });
  return stat?.isFile() ? stat : null;
}

// Checking the settings page never needs a Python environment or a token.
// Hash a file once per version, including existing caches from older releases.
function createSpeakerModels({ modelDir, hfCache, hfFallbacks = [], msCache, writeAtomic, catalog = SPEAKER_CATALOG }) {
  const checked = new Map();
  const preparing = new Set();
  async function valid(file, size, hash) {
    const st = fileInfo(file);
    if (st?.size !== size) return false;
    const version = [st.ino, st.ctimeMs, st.mtimeMs, hash].join(":");
    if (checked.get(file) !== version) {
      if (await sha256File(file) !== hash) return false;
      checked.set(file, version);
    }
    return true;
  }

  async function inspectAt(engine, hub) {
    if (!Object.hasOwn(catalog, engine)) throw new Error("未知的说话人分离引擎。");
    const hf = engine === "pyannote";
    let bytes = 0, partialBytes = 0, totalBytes = 0;
    const missing = [], dirs = [], refs = [];
    for (const group of catalog[engine]) {
      let dir;
      if (hf) {
        const root = path.join(hub, "models--" + group.repo.replace("/", "--"));
        const ref = path.join(root, "refs", "main");
        const current = fileInfo(ref) ? fs.readFileSync(ref, "utf8").trim() : "";
        const pinned = path.join(root, "snapshots", group.revision);
        // Prefer a working main even if the repo advanced without changing
        // the model. Never mix files from different revisions.
        dir = pinned;
        if (/^[a-f0-9]{40}$/i.test(current) && current !== group.revision) {
          const existing = path.join(root, "snapshots", current);
          if ((await Promise.all(group.files.map(([name, size, hash]) =>
            valid(path.join(existing, name), size, hash)))).every(Boolean)) dir = existing;
        }
        if (current !== path.basename(dir)) refs.push({ ref, revision: group.revision });
      } else {
        // Existing ModelScope caches are read-only here. New downloads go
        // under data so a partial SDK snapshot is never mistaken for ours.
        dir = path.join(modelDir, "camplus", group.repo);
        for (const hub of [path.join(msCache, "models"), msCache]) {
          const candidate = path.join(hub, group.repo);
          if ((await Promise.all(group.files.map(([name, size, hash]) =>
            valid(path.join(candidate, name), size, hash)))).every(Boolean)) {
            dir = candidate;
            break;
          }
        }
      }
      dirs.push(dir);
      for (const [name, size, hash] of group.files) {
        totalBytes += size;
        const destPath = path.join(dir, name);
        if (await valid(destPath, size, hash)) {
          bytes += size;
          continue;
        }
        const partial = fileInfo(destPath + ".part")?.size || 0;
        if (partial <= size) partialBytes += partial;
        missing.push({ label: group.label, urls: [modelUrl(engine, group, name)], destPath, bytes: size, sha256: hash });
      }
    }
    const status = {
      ready: !missing.length && !refs.length, bytes, partialBytes, totalBytes,
      needsToken: hf && missing.length > 0, missing: [...new Set(missing.map(file => file.label))]
    };
    return { status, missing, dirs, refs, hub };
  }

  async function inspect(engine) {
    const primary = await inspectAt(engine, hfCache);
    // Desktop builds use data/.hf-cache. A complete older HF cache is also
    // usable, but inference must receive that exact root. Never write to it.
    if (engine === "pyannote" && !primary.status.ready) {
      for (const hub of hfFallbacks) {
        try {
          const existing = await inspectAt(engine, hub);
          if (existing.status.ready) return existing;
        } catch { /* An inaccessible secondary cache is optional. */ }
      }
    }
    return primary;
  }

  async function prepare(engine, { getToken, transfer, signal }) {
    if (preparing.has(engine)) throw new Error("该分离模型正在下载，请稍后刷新。");
    preparing.add(engine);
    try {
      const plan = await inspect(engine);
      const { status, missing, refs } = plan;
      if (status.ready) return plan;
      signal?.throwIfAborted();
      const hfToken = status.needsToken ? await getToken() : "";
      if (status.needsToken && !hfToken) throw new Error("请先填写 HF Token 并在 Hugging Face 接受两个模型的使用条款。");
      let offset = status.bytes;
      for (const { label, ...file } of missing) {
        signal?.throwIfAborted();
        await transfer(label, offset, status.totalBytes, { ...file, httpsOnly: true, hfToken });
        if (!await valid(file.destPath, file.bytes, file.sha256)) throw new Error(label + " 校验失败，请重试。");
        offset += file.bytes;
      }
      signal?.throwIfAborted();
      for (const { ref, revision } of refs) {
        fs.mkdirSync(path.dirname(ref), { recursive: true });
        writeAtomic(ref, revision);
      }
      const result = await inspect(engine);
      if (!result.status.ready) throw new Error("分离模型文件不完整，请重新下载。");
      return result;
    } finally {
      preparing.delete(engine);
    }
  }

  return { inspect, prepare };
}

module.exports = { SPEAKER_CATALOG, createSpeakerModels };

