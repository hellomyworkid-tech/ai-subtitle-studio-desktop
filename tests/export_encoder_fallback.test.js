// Burn-in export: an NVENC failure falls back to libx264, but a cancelled
// task must not (the user's stop killed the GPU ffmpeg; the fallback used to
// start a fresh CPU encode nobody could stop). The response names the
// encoder that actually produced the file.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "subtitle-export-fallback-test-"));

const { runExportWithEncoderFallback } = require("../server.js");

const GPU = { gpu: true, codec: "h264_nvenc", label: "NVIDIA NVENC" };

test("an NVENC failure falls back to libx264 and reports it", async () => {
  const plans = [];
  const used = await runExportWithEncoderFallback({
    encoderPlan: GPU,
    isCancelled: () => false,
    log: () => {},
    run: async (plan) => {
      plans.push(plan.label);
      if (plan.gpu) {
        throw new Error("nvenc: no capable devices found");
      }
    }
  });
  assert.deepEqual(plans, ["NVIDIA NVENC", "CPU libx264"]);
  assert.equal(used.label, "CPU libx264");
});

test("a cancelled export never starts the CPU fallback", async () => {
  const plans = [];
  await assert.rejects(
    runExportWithEncoderFallback({
      encoderPlan: GPU,
      isCancelled: () => true,
      log: () => {},
      run: async (plan) => {
        plans.push(plan.label);
        throw new Error("FFmpeg exited with code 255");
      }
    }),
    /255/
  );
  assert.deepEqual(plans, ["NVIDIA NVENC"]);
});

test("CPU-only plans run once and report themselves", async () => {
  const plans = [];
  const used = await runExportWithEncoderFallback({
    encoderPlan: { gpu: false, codec: "libx264", label: "CPU libx264" },
    isCancelled: () => false,
    log: () => {},
    run: async (plan) => plans.push(plan.label)
  });
  assert.deepEqual(plans, ["CPU libx264"]);
  assert.equal(used.label, "CPU libx264");
});
