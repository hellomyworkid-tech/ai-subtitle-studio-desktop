"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { sha256File } = require("./resumable-download");

// SHA-256 and Content-Range sizes from the official PyTorch wheel indexes.
// Limit the fast path to the bundled Windows x64 CPython 3.12 runtime.
const wheels = {
  "cu121": [
    {
      "name": "torch-2.5.1+cu121-cp312-cp312-win_amd64.whl",
      "bytes": 2449331371,
      "sha256": "473d76257636c66b22cbfac6f616d6b522ef3d3473c13decb1afda22a7b059eb"
    },
    {
      "name": "torchaudio-2.5.1+cu121-cp312-cp312-win_amd64.whl",
      "bytes": 4132013,
      "sha256": "80400d75da5852bb5491f6259d47a163a00c2d1479ed57d3d95fde205e1b2815"
    }
  ],
  "cpu": [
    {
      "name": "torch-2.5.1+cpu-cp312-cp312-win_amd64.whl",
      "bytes": 205405035,
      "sha256": "a6b720410350765d3d77c01a5ce098a6c45af446284e45e87a98b8a16e7d564d"
    },
    {
      "name": "torchaudio-2.5.1+cpu-cp312-cp312-win_amd64.whl",
      "bytes": 2419912,
      "sha256": "68b58c1dae7bb738df8a36f0d147d2c9c69e56a35ff40dedb84ac30aff2e59e1"
    }
  ],
  "cu128": [
    {
      "name": "torch-2.7.1+cu128-cp312-cp312-win_amd64.whl",
      "bytes": 3273024349,
      "sha256": "2bb8c05d48ba815b316879a18195d53a6472a03e297d971e916753f8e1053d30"
    },
    {
      "name": "torchaudio-2.7.1+cu128-cp312-cp312-win_amd64.whl",
      "bytes": 4655660,
      "sha256": "4586e3106701b06a4f9377f5c1da9e1d8555e16bd58fd7d810aa3f6cf50bd713"
    }
  ],
  "funasr": [
    {
      "name": "torch-2.8.0+cpu-cp312-cp312-win_amd64.whl",
      "bytes": 619352539,
      "sha256": "2be20b2c05a0cce10430cc25f32b689259640d273232b2de357c35729132256d"
    },
    {
      "name": "torchaudio-2.8.0+cpu-cp312-cp312-win_amd64.whl",
      "bytes": 2495725,
      "sha256": "9b302192b570657c1cc787a4d487ae4bbb7f2aab1c01b1fcc46757e7f86f391e"
    }
  ]
};

function wheelPlan(flavor, cacheDir) {
  const channel = flavor === "funasr" ? "cpu" : flavor;
  return wheels[flavor].map(({ name, bytes, sha256 }) => {
    const suffix = "/whl/" + channel + "/" + encodeURIComponent(name);
    return {
      bytes, sha256, destPath: path.join(cacheDir, name), httpsOnly: true,
      urls: ["https://download-r2.pytorch.org" + suffix, "https://download.pytorch.org" + suffix,
        "https://mirror.sjtu.edu.cn/pytorch-wheels/" + channel + "/" + encodeURIComponent(name)]
    };
  });
}

function hasPinnedRuntime(python, platform = process.platform, arch = process.arch) {
  if (platform !== "win32" || arch !== "x64") return false;
  try {
    const cfg = fs.readFileSync(path.join(path.dirname(python), "..", "pyvenv.cfg"), "utf8");
    return /^version(?:_info)?\s*=\s*3\.12\./m.test(cfg);
  } catch { return false; }
}

function wheelStatus(plan) {
  let totalBytes = 0, partialBytes = 0;
  for (const { destPath, bytes } of plan) {
    totalBytes += bytes;
    for (const file of [destPath, destPath + ".part"]) {
      const st = fs.statSync(file, { throwIfNoEntry: false });
      if (st?.isFile() && st.size <= bytes) {
        partialBytes += st.size;
        break;
      }
    }
  }
  return { totalBytes, partialBytes };
}

async function fetchWheels(plan, transfer, signal) {
  const { totalBytes } = wheelStatus(plan);
  let offset = 0;
  for (const file of plan) {
    signal?.throwIfAborted();
    const stat = fs.statSync(file.destPath, { throwIfNoEntry: false });
    if (stat?.size !== file.bytes || await sha256File(file.destPath) !== file.sha256) {
      await transfer(file, offset, totalBytes);
    }
    offset += file.bytes;
  }
  signal?.throwIfAborted();
  return plan.map(file => file.destPath);
}

module.exports = { wheelPlan, wheelStatus, fetchWheels, hasPinnedRuntime };

