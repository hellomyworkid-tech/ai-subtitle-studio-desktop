// Offline audit of the d0db7d1 workflow. Run with node tools/audit-subtitle-quality.cjs.
// Only synthetic inputs, an isolated temp directory, and the existing startup test's DOM double.
// A nonzero exit is intentional while a quality check fails. No API key, port or model is needed.
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const vm = require("node:vm");
const { createRequire } = require("node:module");
const { Readable } = require("node:stream");
const assert = require("node:assert/strict");
const root = path.resolve(__dirname, "..");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "studio-quality-"));
process.env.APP_DATA_DIR = path.join(tmp, "data");
process.env.APP_SETTINGS_DIR = path.join(tmp, "settings");
process.env.SUBTITLE_NO_LISTEN = "1";
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
const crisp = require("../crisp-asr.js");

// Read unexported save handlers in memory, leaving application files as-is.
function load(relative, cut, extra) {
  const file = path.join(root, relative);
  const src = fs.readFileSync(file, "utf8");
  if (cut) assert.ok(src.includes(cut), "Update the test fixture marker");
  const run = new Function("module", "require", "__dirname", "__filename",
    (cut ? src.slice(0, src.indexOf(cut)) : src) + "\nreturn {" + extra + "};");
  return run({ exports: {} }, createRequire(file), path.dirname(file), file);
}
const srv = load("server.js", null, "...module.exports,handleSaveSubtitles,getVisibleJobs,handleTranslateLocked");
const { startPage } = load("tests/app_startup.test.js", "const OLD_OLLAMA_LOCAL", "startPage");
function ui() {
  const { sandbox, page } = startPage();
  sandbox.document.createDocumentFragment = () => sandbox.document.createElement("fragment");
  sandbox.document.createTextNode = text => text;
  return { sandbox, page, run: expr => vm.runInContext(expr, sandbox) };
}
const cue = (id, sourceText, speaker = 0) => ({
  id, sourceText, speaker, translatedText: "",
  start: srv.formatSrtTime(1000 * id), end: srv.formatSrtTime(1000 * id + 900)
});
const rowA = cue(1, "出発します。");
const rowB = cue(1, "到着しました。");
const reply = data => ({ ok: true, status: 200, json: async () => data });
function fixture(name) {
  const f = path.join(tmp, name + ".srt");
  fs.writeFileSync(f, "1\n00:00:01,000 --> 00:00:01,900\n" + rowA.sourceText + "\n\n");
  const result = srv.importSubtitleFile(f, { targetLanguage: "zh-CN" });
  assert.equal(result.bilingual, false);
  return result.job;
}
const disk = file => path.join(process.env.APP_DATA_DIR, file.replace(/^data[\\/]/, ""));
const readRows = job => srv.loadTranscriptSegments(disk(job.transcriptFile)).segments;
async function route(url, init) {
  if (url.startsWith("/api/subtitles?")) {
    const file = new URL(url, "http://localhost").searchParams.get("file");
    const segments = readRows({ transcriptFile: file });
    return reply({ segments, count: segments.length });
  }
  const fn = { "/api/save-transcript": srv.handleSaveTranscript, "/api/save-subtitles": srv.handleSaveSubtitles }[url];
  assert.ok(fn, "Unhandled test route: " + url);
  const req = Readable.from([Buffer.from(init.body)]);
  req.headers = { "content-type": "application/json" };
  let body, status;
  await fn(req, { writeHead(n) { status = n; }, end(b) { body = JSON.parse(b); } });
  assert.equal(status, 200, JSON.stringify(body));
  return reply(body);
}
function batchPage(jobs) {
  const u = ui();
  u.sandbox.fetch = route;
  u.sandbox.items = jobs.map(j => ({ ...j, jobId: j.id, name: j.sourceName }));
  u.run('batchMode=true; batchItems=items; activeWorkflowStep="transcribe";');
  return u;
}
const cases = [];
function check(id, title, fn) { cases.push({ id, title, fn }); }

check("B1", "Editing a batch transcript must not silently overwrite an existing translation", async () => {
  const original = fixture("translated");
  await route("/api/save-subtitles", { body: JSON.stringify({
    jobId: original.id, segments: [{...rowA, translatedText:"现在出发。"}]
  }) });
  const j = srv.getVisibleJobs().find(x => x.id === original.id);
  j.segments = JSON.parse(fs.readFileSync(disk(j.jsonFile)));
  const before = JSON.parse(fs.readFileSync(disk(j.jsonFile)))[0].translatedText;
  assert.ok(before);
  const u = batchPage([j]);
  await u.run("showBatchItem(0)");
  u.run('currentSubtitleSegments[0].sourceText="今すぐ出発します。"; setSubtitleEditsDirty(true)');
  assert.equal(await u.run("ensureSubtitleEditsSaved()"), true);
  const after = JSON.parse(fs.readFileSync(disk(j.jsonFile)))[0].translatedText;
  return [after === before, { before, after, markedTranslated: u.run("itemTranslated(batchItems[0])") }];
});

check("B2", "A delayed batch response must not replace the selected job's rows", async () => {
  const a = fixture("first"), b = fixture("second");
  srv.applyTranscriptEdits(disk(b.transcriptFile), [rowB]);
  const u = batchPage([a,b]);
  let release, started;
  const pending = new Promise(done => { started = done; });
  u.sandbox.fetch = (url, init) => {
    if (url.includes(encodeURIComponent(a.transcriptFile))) {
      return new Promise(resolve => { release = () => resolve(route(url, init)); started(); });
    }
    return route(url, init);
  };
  const first = u.run("showBatchItem(0)");
  await pending;
  await u.run("showBatchItem(1)");
  release();
  await first;
  const shown = u.run("currentSubtitleSegments[0].sourceText");
  assert.equal(u.run("currentJobId"), b.id);
  u.run('currentSubtitleSegments[0].sourceText+="!"; setSubtitleEditsDirty(true)');
  await u.run("ensureSubtitleEditsSaved()");
  const written = readRows(b)[0].sourceText;
  return [shown === rowB.sourceText && written === rowB.sourceText + "!", { selected: rowB.sourceText, shown, written }];
});

check("S1", "A source-only save should reopen at the transcription stage", async () => {
  const j = fixture("mono");
  const u = ui();
  u.sandbox.fetch = route;
  u.sandbox.job = j;
  await u.run('currentJobId=job.id; currentTranscriptFile=job.transcriptFile; loadSubtitles(currentTranscriptFile)');
  u.run('currentStage="transcribed"; currentSubtitleSegments[0].sourceText+="!"; setSubtitleEditsDirty(true)');
  assert.equal(await u.run("ensureSubtitleEditsSaved()"), true);
  const job = srv.getVisibleJobs().find(x => x.id === j.id);
  u.sandbox.job = job;
  const reopened = u.run("stageFromJob(job)");
  return [reopened === "transcribed", { before: u.run("currentStage"), saved: job.status, reopened }];
});

check("S2", "Changes made after sending a save must stay dirty", async () => {
  const u = ui();
  u.sandbox.rows = [{ ...rowA, translatedText: "第一版" }];
  let release, sent;
  u.sandbox.fetch = (url, init) => new Promise(resolve => {
    sent = JSON.parse(init.body).segments[0].translatedText;
    release = () => resolve(reply({ saved: 1 }));
  });
  u.run('currentSubtitleSegments=rows; setSubtitleEditsDirty(true)');
  const saving = u.run("saveSubtitleEdits({auto:true})");
  u.run('currentSubtitleSegments[0].translatedText="第二版"; setSubtitleEditsDirty(true)');
  release();
  assert.equal(await saving, true);
  const dirty = u.run("subtitleEditsDirty");
  return [dirty || sent === "第二版", { sent, visible: u.run("currentSubtitleSegments[0].translatedText"), dirty }];
});

check("A1", "Distinct clauses with the same opening must survive ASR cleanup", () => {
  const raw = "今日は晴れ。今日は休み。今日は誕生日。今日は早く帰る。";
  const out = crisp.reconcileCrispOutput({ transcription: [{ text: raw, words: [], offsets: { from: 0, to: 6200 } }] }, "ja");
  const final = out.segments.map(x => x.text).join("");
  return [final === raw, { raw, final }];
});

check("T1", "Known different speakers should not share a local translation unit", () => {
  const units = srv.groupLocalTranslatorUnits([cue(1,"私は行く",1),cue(2,"私は行かない。",2)]);
  return [units.length === 2, units];
});

check("T2", "Valid local separators must preserve a negation and a third clause", () => {
  const sources = ["賛成する人も", "反対する人も。"];
  const group = srv.groupLocalTranslatorUnits(sources.map((text,i) => cue(i+1, text)));
  const pair = srv.splitLocalTranslatorUnit("有人同意 ||| 有人不同意。", sources, "zh-CN");
  const output = srv.splitLocalTranslatorUnit("我同意 ||| 我不同意 ||| 明天再谈。", ["私は賛成","私は反対","明日話そう。"], "zh-CN");
  return [pair.join("").includes("不同意") && output.join("").includes("不同意") && output.join("").includes("明天"), {group, pair, output}];
});

check("T3", "Retranslation with a different model should not return all old translations", async () => {
  const u = ui();
  u.sandbox.rows = [rowA];
  u.run(`currentTranscriptFile="data/transcripts/test.srt"; currentJobId="retranslate";
    currentStage="translated"; currentSubtitleSegments=rows;
    getModelSettings=()=>({provider:"openai-compatible", noApiKey:true, autoGlossary:false, model:"new", correctionMode:"off",batchSize:10});
    getModelConfigProblem=()=>"";`);
  let sent;
  u.sandbox.fetch = async (url, init) => {
    if (url === "/api/translate") {
      sent = JSON.parse(init.body);
      return reply({segments:[],count:0});
    }
    return reply({});
  };
  // Drive the real dialog. Its checkbox differentiates a one-time fresh
  // comparison from a restart that intentionally reuses translation memory.
  const pending = u.page.listeners("#retranslateButton").click[0]();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(u.page.element("#confirmFreshTranslation").checked, true);
  u.page.listeners("#appConfirmPrimary").click.at(-1)();
  await pending;
  assert.equal(sent?.ignoreTranslationMemory, true);
  assert.ok(sent, "no translation request captured");
  // Use a real temporary transcript and the server's progress/memory code.
  // Only the external model is replaced. Count actual requests per model.
  const job = fixture("retranslate");
  const calls = [];
  const nativeFetch = global.fetch;
  global.fetch = async (url, init) => {
    const model = JSON.parse(init.body).model;
    calls.push(model);
    const content = JSON.stringify([{ id:1, translatedText:model === "old" ? "旧译。" : "新译。" }]);
    return new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status:200 });
  };
  async function translate(model, flags = {}) {
    let status, body;
    const res = { writeHead(n) { status = n; }, end(data) { body = JSON.parse(data); } };
    await srv.handleTranslateLocked({ headers:{} }, res, {
      ...sent, file:job.transcriptFile, jobId:job.id, ...flags,
      llmConfig:{ ...sent.llmConfig, model, baseUrl:"http://example.invalid/v1" }
    });
    assert.equal(status, 200, JSON.stringify(body));
    return body.segments[0].translatedText;
  }
  try {
    const normal = { restart:false, ignoreTranslationMemory:false, resumeFresh:false };
    const first = await translate("old", normal);
    const result = await translate(sent.llmConfig.model);
    // Completion removes the fresh checkpoint. A normal run should still read the original memory.
    const preserved = await translate("old", normal);
    return [first === "旧译。" && result === "新译。" && preserved === first && calls.join(",") === "old,new",
      { restart:sent.restart, fresh:sent.ignoreTranslationMemory, calls, first, result, preserved }];
  } finally { global.fetch = nativeFetch; }
});

check("U1", "Filtering to one cue must not keep an invisible preview selection", () => {
  const u = ui();
  u.sandbox.rows = [rowA,{...rowB,id:2}];
  u.run('renderSubtitles(rows,2); subtitleSearchQuery="到着"; renderSubtitleTableFromCurrentSegments()');
  const selected = u.run("selectedSubtitleIndex");
  return [selected !== 0, { onlyMatch:1, selected }];
});

check("C1", "A real long decoding loop is still reduced", () => {
  const kept = crisp.collapseRepetitionLoops("ただいま。".repeat(10));
  return [kept === "ただいま。ただいま。", kept];
});

check("C2", "A cloud translation batch can move its cut to a nearby sentence end", () => {
  const items = Array.from({length:20},(_,i)=>cue(i+1,i===9 ? "まだ途中で" : "続きです。"));
  const batches = srv.chunkTranslationBatches(items,10);
  return [batches.some(b => b.includes(items[9]) && b.includes(items[10])), batches.map(b=>b.length)];
});

check("C3", "Transcript writes reject an incompatible timeline", () => {
  const j = fixture("mismatch");
  const result = srv.applyTranscriptEdits(disk(j.transcriptFile), [{...rowB,start:"00:00:03,000"}]);
  return [Boolean(result.error) && readRows(j)[0].sourceText === rowA.sourceText, {rejected:Boolean(result.error)}];
});

(async () => {
  let failed = 0, errors = 0;
  for (const {id,title,fn} of cases) {
    let timer;
    try {
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(Error("Check did not finish")), 5000);
      });
      const [ok, detail] = await Promise.race([fn(), timeout]);
      console.log(id, ok ? "PASS" : "FAIL", title, JSON.stringify(detail));
      if (!ok) failed++;
    } catch (e) {
      errors++;
      console.error(id, "ERROR", e.stack);
    } finally { clearTimeout(timer); }
  }
  console.log({ checks:cases.length, failed, errors });
  process.exitCode = errors ? 2 : failed ? 1 : 0;
})();
