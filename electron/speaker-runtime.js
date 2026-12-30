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

// Official PyPI file names, byte counts, SHA-256 hashes and storage paths.
// Pin the large distributions only on first setup of a Windows 3.12 venv.
// Existing environments keep their compatible NumPy/Numba stack.
const funAsrFiles = [
  ["numpy-2.5.5-cp312-cp312-win_amd64.whl", 12580189,
    "919eb420662b0b4ba34889df503f3d5329775b0c1d5f7e5f5af4fba8315b1e30",
    "d1/71/b1ce51834c21020d189332979d38ba7350eb6cd7ca8c8ec424a663b0ca6f"],
  ["scipy-1.18.1-cp312-cp312-win_amd64.whl", 36658278,
    "5e4d44984abc0020154ea81b247adeddcc3ac5527b975ff798bd1ba0adc513c2",
    "39/e7/979fd14e75008623df31ba70d6bb144700f68feadcea042021c06a05bf82"],
  ["llvmlite-0.50.0-cp312-cp312-win_amd64.whl", 41865553,
    "c20595cc3a76e3c85140fdafbf9246c732ddf8e0e646ba2f4e4881f87567300d",
    "64/70/f395702c20b514363061055b5bdebe3513e544139e6d412a5c86e8ea0b30"],
  ["scikit_learn-1.10.0-cp312-cp312-win_amd64.whl", 8599815,
    "3b5d917bf6bb63e5734b090b9a6b24ff686d04a220888c8de9e0dcf4c9af956e",
    "32/47/8d948270f42e8e6d64387e6c2317598429f0e290ad1d5fd937fdc6ad7eaa"],
  ["transformers-5.27.1-py3-none-any.whl", 14024846,
    "fa82934c056b7cbec8f5db14b2a9ed6ea80ca9e61594f35e434ce208ed5f3ca8",
    "07/b3/ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12"],
  ["jieba-0.42.1.tar.gz", 19214172,
    "055ca12f62674fafed09427f176506079bc135638a14e23e25be909131928db2",
    "c6/cb/18eeb235f833b726522d7ebed54f2278ce28ba9438e3135ab0278d9792a2"]
];

function funAsrPackagePlan(python, cacheDir) {
  const site = path.join(path.dirname(python), "..", "Lib", "site-packages");
  const installed = fs.readdirSync(site);
  if (funAsrFiles.some(([name]) => installed.some(entry =>
    entry.startsWith(name.split("-")[0] + "-") && entry.endsWith(".dist-info")))) return [];
  return funAsrFiles.map(([name, bytes, sha256, prefix]) => ({
    bytes, sha256, destPath: path.join(cacheDir, name), httpsOnly: true,
    urls: ["https://files.pythonhosted.org/packages/" + prefix + "/" + name]
  }));
}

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

module.exports = { wheelPlan, wheelStatus, fetchWheels, hasPinnedRuntime, funAsrPackagePlan };

