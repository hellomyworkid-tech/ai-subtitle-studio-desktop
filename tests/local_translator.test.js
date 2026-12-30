// Local translation models (Hy-MT2) get their own request format instead of
// the cloud rule list: the batch as Hy-MT2's structured-data JSON, cues that
// cut one sentence apart joined by " ||| " so the sentence is translated
// whole, and the translation cut back per cue. Regression case:
// without the joining, a mid-word cut (耐えられな|くなった) got the whole
// sentence in the first cue and a repeat or a stray "。" in the second.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");

const APP_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "local-translator-data-"));
process.env.SUBTITLE_NO_LISTEN = "1";
process.env.APP_DATA_DIR = APP_DATA_DIR;

const server = require("../server.js");

test("Windows unpacks ZIPs into literal paths without the Archive module", { skip: process.platform !== "win32" }, async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-zip-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const dest = path.join(dir, "翻译 [test] 'engine'");
  const zip = path.join(dir, "翻译 'test'.zip");
  const tar = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");
  if (!fs.existsSync(tar)) return t.skip("Windows tar unavailable");
  fs.writeFileSync(path.join(dir, "sample.txt"), "ready");
  require("node:child_process").execFileSync(tar, ["-acf", "archive.zip", "sample.txt"], { cwd: dir, windowsHide: true });
  fs.renameSync(path.join(dir, "archive.zip"), zip);
  await server.extractZipWithPowerShellAsync(zip, dest);
  assert.equal(fs.readFileSync(path.join(dest, "sample.txt"), "utf8"), "ready");
  fs.writeFileSync(zip, "invalid");
  await assert.rejects(server.extractZipWithPowerShellAsync(zip, path.join(dir, "invalid")), /解压安装包失败/);
});

function cue(id, start, end, sourceText) {
  return { id, start, end, sourceText, translatedText: "" };
}

const SAMPLE_CUES = [
  cue(13, "00:00:36,000", "00:00:40,598", "繰り返し強く罵られて、誰も耐えられな"),
  cue(14, "00:00:40,598", "00:00:42,507", "くなった。"),
  cue(15, "00:00:42,507", "00:00:43,320", "僕じゃ"),
  cue(16, "00:00:43,380", "00:00:45,480", "包丁からも別の指紋を見つけたんだ！"),
  cue(23, "00:01:08,117", "00:01:12,914", "未決勾留期間のうち30日を合計に"),
  cue(24, "00:01:12,914", "00:01:13,851", "算入する。"),
  cue(37, "00:02:54,430", "00:02:55,150", "案内係です"),
  cue(38, "00:02:58,170", "00:03:01,170", "向こうの方に地図を渡して差し上げたらどうですかと"),
  cue(75, "00:05:20,730", "00:05:22,597", "青い屋根の家で暮らしてるん"),
  cue(76, "00:05:22,597", "00:05:22,890", "ですよ。")
];

test("cues that cut one sentence apart form one unit; a full next sentence or a pause does not join", () => {
  const units = server.groupLocalTranslatorUnits(SAMPLE_CUES).map((unit) => unit.map((index) => SAMPLE_CUES[index].id));
  assert.deepEqual(units, [[13, 14], [15], [16], [23, 24], [37], [38], [75, 76]]);
});

test("Latin-script cues join only before a short sentence-ending tail", () => {
  const units = server.groupLocalTranslatorUnits([
    cue(1, "00:00:01,000", "00:00:02,000", "I think that"),
    cue(2, "00:00:02,100", "00:00:03,000", "we should go."),
    cue(3, "00:00:03,100", "00:00:04,000", "Wait"),
    cue(4, "00:00:04,100", "00:00:05,000", "I need to find my keys first.")
  ]);
  assert.deepEqual(units, [[0, 1], [2], [3]]);
});

test("batches never split a unit", () => {
  const batches = server.chunkLocalTranslatorBatches(SAMPLE_CUES, 3).map((batch) => batch.map((segment) => segment.id));
  assert.deepEqual(batches, [[13, 14, 15], [16, 23, 24], [37, 38], [75, 76]]);
});

test("the prompt is Hy-MT2's structured-data template plus only the glossary terms that occur", () => {
  const prompt = server.buildLocalTranslatorPrompt(
    { 66: "今回の協力は、星空研究所、P&G" },
    "zh-CN",
    "星空研究所 → 星空研究所\n北風社 = 北风社\nP&G：宝洁"
  );
  assert.match(prompt, /^参考下面的翻译：\n星空研究所 翻译成 星空研究所\nP&G 翻译成 宝洁\n/);
  assert.doesNotMatch(prompt, /北風社/);
  assert.match(prompt, /将下方 \{"66":"今回の協力は、星空研究所、P&G"\} 中的 JSON 格式数据翻译为 中文。/);
  assert.doesNotMatch(prompt, /\|\|\|/);
  assert.match(server.buildLocalTranslatorPrompt({ 1: "a ||| b" }, "zh-CN"), /保留相同数量的分隔符/);
  assert.match(server.buildLocalTranslatorPrompt({ 1: "x" }, "en", "", { inlineData: false }), /将下方的 JSON 格式数据翻译为 英语。/);
});

test("near-JSON answers parse by key: 」 for a quote, missing commas, an echoed prompt after the answer", () => {
  const keys = ["84", "85", "86", "87"];
  const sloppy = '{"84":"当然。」,"85":"一审的判决是不公正的。","86":"间接证据而已，""87":"被迫说的……"}';
  assert.deepEqual(server.parseLocalTranslatorObject(sloppy, keys), {
    84: "当然。", 85: "一审的判决是不公正的。", 86: "间接证据而已，", 87: "被迫说的……"
  });
  const echoed = '{"39":"为什么？","40":"为什么啊..."} 中的 JSON 格式数据翻译为中文。 # 严格约束 1. **结构锁定** # 数据输入 {"39":"なんで?","40":"なんでって..."}';
  assert.deepEqual(server.parseLocalTranslatorObject(echoed, ["39", "40"]), { 39: "为什么？", 40: "为什么啊..." });
  const echoedLoose = '{"39":"为什么？", "40":"为什么啊...} 中的 JSON 格式数据翻译为中文。\n# 严格约束';
  assert.equal(server.parseLocalTranslatorObject(echoedLoose, ["39", "40"])[40], "为什么啊...");
});

test("a unit's translation goes back per cue: the model's separators, else a cut at punctuation or a word", () => {
  const split = (value, parts) => server.splitLocalTranslatorUnit(value, parts, "zh-CN");
  assert.deepEqual(split("我就住在蓝色屋顶的房子里 ||| 呀。", ["青い屋根の家で暮らしてるん", "ですよ。"]), ["我就住在蓝色屋顶的房子里", "呀。"]);
  // The whole sentence went into the first part and the tail repeated it.
  assert.deepEqual(
    split("屡次受到辱骂，谁都已经无法再忍受了。 ||| 再也受不了了。", ["繰り返し強く罵られて、誰も耐えられな", "くなった。"]),
    ["屡次受到辱骂，谁都已经无法再", "忍受了。"]
  );
  // A part that is only punctuation is no part.
  assert.deepEqual(
    split("屡次受到辱骂，谁都已经无法再忍受了 ||| 。", ["繰り返し強く罵られて、誰も耐えられな", "くなった。"]),
    ["屡次受到辱骂，谁都已经无法再", "忍受了。"]
  );
  // No separator at all: cut at the punctuation nearest the source ratio.
  assert.deepEqual(split("我是向导。我是说把地图给那位怎么样", ["案内係です", "向こうの方に地図を渡して差し上げたらどうですかと"]), ["我是向导。", "我是说把地图给那位怎么样"]);
  assert.deepEqual(server.splitLocalTranslatorUnit("不是我", ["僕じゃ"], "zh-CN"), ["不是我"]);
});

function startFakeModel(answer) {
  const requests = [];
  const fake = http.createServer((req, res) => {
    let body = "";
    req.on("data", (chunk) => { body += chunk; });
    req.on("end", () => {
      const payload = JSON.parse(body);
      requests.push({ payload, auth: req.headers.authorization });
      const content = answer(payload.messages[0].content, requests.length);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content }, finish_reason: "stop" }] }));
    });
  });
  return new Promise((resolve) => fake.listen(0, "127.0.0.1", () => resolve({ fake, requests, baseUrl: `http://127.0.0.1:${fake.address().port}/v1` })));
}

function localConfig(baseUrl, extra = {}) {
  return {
    ...server.normalizeLlmConfig({ provider: "local", model: "hy-mt2-7b", batchSize: 10, ...extra }, "zh-CN"),
    baseUrl,
    apiKey: "k",
    localParallel: 2
  };
}

test("translateWithProvider sends Hy-MT2 requests and maps the answer back per cue", async () => {
  const { fake, requests, baseUrl } = await startFakeModel((prompt) => {
    const data = JSON.parse(prompt.slice(prompt.lastIndexOf("# 数据输入\n") + "# 数据输入\n".length));
    const out = {};
    for (const [key, value] of Object.entries(data)) {
      out[key] = value.split(" ||| ").map((part, index) => `译${key}-${index}`).join(" ||| ");
    }
    return JSON.stringify(out);
  });
  const config = localConfig(baseUrl);
  const result = await server.translateWithProvider(SAMPLE_CUES, "zh-CN", config);
  fake.close();
  assert.deepEqual(result.map((segment) => segment.translatedText), [
    "译13-0", "译13-1", "译15-0", "译16-0", "译23-0", "译23-1", "译37-0", "译38-0", "译75-0", "译75-1"
  ]);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].auth, "Bearer k");
  assert.equal(requests[0].payload.temperature, 0.2);
  assert.equal(requests[0].payload.top_k, 20);
  assert.match(requests[0].payload.messages[0].content, /"13":"繰り返し強く罵られて、誰も耐えられな \|\|\| くなった。"/);
});

test("cues the model left out are retried; what came back is kept", async () => {
  const { fake, requests, baseUrl } = await startFakeModel((prompt, call) => {
    const data = JSON.parse(prompt.slice(prompt.lastIndexOf("# 数据输入\n") + "# 数据输入\n".length));
    const out = {};
    for (const key of Object.keys(data)) {
      if (call > 1 || key !== "16") {
        out[key] = data[key].split(" ||| ").map(() => `译${key}`).join(" ||| ");
      }
    }
    return JSON.stringify(out);
  });
  const result = await server.translateWithProvider(SAMPLE_CUES.slice(0, 4), "zh-CN", localConfig(baseUrl));
  fake.close();
  assert.deepEqual(result.map((segment) => segment.translatedText), ["译13", "译13", "译15", "译16"]);
  assert.equal(requests.length, 2);
  assert.match(requests[1].payload.messages[0].content, /"16":"包丁からも/);
  assert.doesNotMatch(requests[1].payload.messages[0].content, /"13"/);
});

test("an embedded run of cue keys never becomes a subtitle or a partial translation", async t => {
  const batch = Array.from({ length: 10 }, (_, i) =>
    cue(91 + i, "00:00:01,000", "00:00:02,000", "Sample sentence " + i + "."));
  const leaked = "译文，" + batch.slice(3).map(row => '」「' + row.id + '」「后文。').join("");
  const malformed = '{"91":"第一句。","92":"第二句。","93":"' + leaked + '」}';
  const calls = [];
  const { fake, baseUrl } = await startFakeModel((prompt, count) => {
    const ids = Object.keys(JSON.parse(prompt.split("# 数据输入\n").at(-1)));
    calls.push(ids);
    if (count === 1) return malformed;
    return JSON.stringify(Object.fromEntries(ids.map(id => [id, "译文" + id])));
  });
  t.after(() => fake.close());
  const progressPath = path.join(APP_DATA_DIR, "cue-keys-progress.json");
  const memoryPath = path.join(APP_DATA_DIR, "cue-keys-memory.json");
  const result = await server.translateWithProvider(batch, "zh-CN", localConfig(baseUrl), "mixed-cues", { progressPath, memoryPath });
  assert.deepEqual(result.map(row => row.translatedText), ["第一句。", "第二句。", ...batch.slice(2).map(r => "译文" + r.id)]);
  assert.deepEqual(calls, [batch.map(r => String(r.id)), batch.slice(2).map(r => String(r.id))]);
  for (const file of [progressPath, memoryPath]) assert.doesNotMatch(fs.readFileSync(file, "utf8"), /」「94/);
  const log = fs.readFileSync(path.join(APP_DATA_DIR, "logs", "task-mixed-cues.log"), "utf8");
  assert.match(log, /第 93 条返回格式异常/);
  assert.doesNotMatch(log, /后文/);
});

test("persistent invalid local replies keep the original cue instead of saving a leaked ID", async t => {
  const { fake, baseUrl } = await startFakeModel(() => JSON.stringify({ 41: "总共42本书。」「４２」「别的句子。" }));
  t.after(() => fake.close());
  const source = cue(41, "00:00:01,000", "00:00:02,000", "I have 42 books.");
  const [row] = await server.translateWithProvider([source], "zh-CN", localConfig(baseUrl));
  assert.equal(row.translationFallback, true);
  assert.equal(row.translatedText, source.sourceText);
});

test("well-formed JSON with mixed cue text is retried before splitting grouped cues", async t => {
  const calls = [];
  const { fake, baseUrl } = await startFakeModel((prompt, count) => {
    const ids = Object.keys(JSON.parse(prompt.split("# 数据输入\n").at(-1)));
    calls.push(ids);
    if (count === 1) return JSON.stringify({ 13: "前文 ||| 后文」「15」「错位。", 15: "不是我。" });
    return JSON.stringify({ 13: "前文", 14: "后文。" });
  });
  t.after(() => fake.close());
  const rows = await server.translateWithProvider(SAMPLE_CUES.slice(0,3), "zh-CN", localConfig(baseUrl));
  assert.deepEqual(rows.map(row => row.translatedText), ["前文", "后文。", "不是我。"]);
  assert.deepEqual(calls, [["13", "15"], ["13", "14"]]);
});

test("resume and translation memory ignore stale embedded cue keys but preserve numeric dialogue", async t => {
  const rows = [
    cue(7, "00:00:00,000", "00:00:01,000", "First."),
    cue(8, "00:00:01,000", "00:00:02,000", "Second."),
    cue(9, "00:00:02,000", "00:00:03,000", "Third."),
    cue(10, "00:00:03,000", "00:00:04,000", "Read 「A」「12」「C」.")
  ];
  const progressPath = path.join(APP_DATA_DIR, "stale-cue-keys.json");
  const memoryPath = path.join(APP_DATA_DIR, "stale-cue-keys-memory.json");
  const contaminated = "第一句。」 「8」 「不应该在这里。";
  fs.writeFileSync(progressPath, JSON.stringify([{ ...rows[0], translatedText: contaminated },
    { ...rows[2], translatedText: "第「94」号，时间是 10:30。" }]));
  const memory = { entries: {} };
  assert.equal(server.recordTranslationMemoryEntries(memory, [{ ...rows[0], translatedText: contaminated }], "zh-CN"), 0);
  server.recordTranslationMemoryEntries(memory, [{ ...rows[1], translatedText: "原值。" },
    { ...rows[3], translatedText: "读「A」「12」「C」。" }], "zh-CN");
  Object.values(memory.entries).find(entry => entry.translatedText === "原值。").translatedText = '第二句。” “9” “错位。';
  server.saveTranslationMemory(memoryPath, memory);
  const { fake, requests, baseUrl } = await startFakeModel(() => JSON.stringify({7:"第一句。",8:"第二句。"}));
  t.after(() => fake.close());
  const result = await server.translateWithProvider(rows, "zh-CN", localConfig(baseUrl), "", { progressPath, memoryPath });
  assert.equal(requests.length, 1);
  assert.deepEqual(result.map(r=>r.translatedText), ["第一句。","第二句。","第「94」号，时间是 10:30。","读「A」「12」「C」。"]);
});

test("local context crosses batch boundaries but stops at scene gaps and never adds answer keys", async t => {
  const rows = [
    cue(1,"00:00:01,000","00:00:02,000","前の場面。"),
    {...cue(2,"00:00:10,000","00:00:11,000","到着しましたか？"),speaker:0},
    {...cue(3,"00:00:11,000","00:00:12,000","まだです。"),speaker:1},
    cue(4,"00:00:13,000","00:00:14,000","待ちます。")
  ];
  const { fake, requests, baseUrl } = await startFakeModel(prompt => {
    const key = Object.keys(JSON.parse(prompt.split("# 数据输入\n").at(-1)))[0];
    return JSON.stringify({[key]:"测试译文"});
  });
  t.after(() => fake.close());
  await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl,{batchSize:1}));
  const prompt = requests.map(r => r.payload.messages[0].content).find(s => s.includes('"3":'));
  assert.match(prompt,/说话人0「到着しましたか？」/);
  assert.match(prompt,/后文.*待ちます/);
  assert.match(prompt,/说话人1/);
  assert.doesNotMatch(prompt,/前の場面/);
  assert.deepEqual(JSON.parse(prompt.split("# 数据输入\n").at(-1)),{3:"まだです。"});
});

test("recurring names use a language-specific cache and explicit aliases override auto translations", async t => {
  const rows = [{sourceText:"沢村さんですか。"}, {sourceText:"沢村先生は来ますか。"}];
  const { fake, requests, baseUrl } = await startFakeModel((prompt,n) => JSON.stringify({1:n===1?"泽村":"Sawamura"}));
  t.after(() => fake.close());
  const config = localConfig(baseUrl);
  const terms = await server.extractGlossaryTerms(rows,config,"",{jobId:"names"});
  assert.deepEqual(terms,[{source:"沢村",target:"泽村"}]);
  assert.deepEqual(await server.extractGlossaryTerms(rows,config,"",{jobId:"names"}),terms);
  assert.equal(requests.length,1);
  const en = await server.extractGlossaryTerms(rows,{...config,targetLanguage:"en"},"",{jobId:"names"});
  assert.equal(en[0].target,"Sawamura");
  const glossary = server.mergeGlossaryWithAutoTerms("沢村 | サワムラ = 澤村", terms);
  const prompt = server.buildLocalTranslatorPrompt({1:"サワムラの家です。"},"zh-CN",glossary);
  assert.match(prompt,/サワムラ 翻译成 澤村/);
  assert.doesNotMatch(prompt,/泽村/);
});

test("review retries only bad translations, retains unresolved flags on save and excludes them from memory", async t => {
  const rows = [
    cue(1,"00:00:01,000","00:00:02,000","おはよう。"),
    cue(2,"00:00:02,000","00:00:03,000","ありがとう。"),
    cue(3,"00:00:03,000","00:00:04,000","沢村さん。"),
    cue(4,"00:00:04,000","00:00:05,000","東京")
  ];
  const memoryPath = path.join(APP_DATA_DIR,"review-memory.json");
  const progressPath = path.join(APP_DATA_DIR,"review-progress.json");
  const { fake, requests, baseUrl } = await startFakeModel((prompt,n) => JSON.stringify(
    n===1 ? {1:"早安。",2:"ありがとう。",3:"泽存先生。",4:"东京"} :
    n===2 ? {2:"谢谢。"} : {3:"泽存先生。"}));
  t.after(() => fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl,{glossary:"沢村 = 泽村"}),"",{memoryPath,progressPath});
  const prompts = requests.map(r => r.payload.messages[0].content);
  assert.deepEqual(prompts.map(s => Object.keys(JSON.parse(s.split("# 数据输入\n").at(-1)))), [["1","2","3","4"],["2"],["3"]]);
  assert.match(prompts[1],/残留原文/);
  assert.equal(result[1].translatedText,"谢谢。");
  assert.deepEqual(result.filter(r=>r.translationReview).map(r=>r.id),[3]);
  assert.match(server.normalizeEditedSegments(result)[2].translationReview,/术语/);
  assert.equal(Object.values(JSON.parse(fs.readFileSync(memoryPath)).entries).length,3);
  const resumed = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl,{glossary:"沢村 = 泽村"}),"",{progressPath});
  assert.equal(requests.length,4);
  assert.equal(resumed[2].translationReview,result[2].translationReview);
});

test("source echoes get a bounded context-free retry even after malformed review JSON", async t => {
  const rows = [
    cue(1, "00:00:01,000", "00:00:02,000", "ごめんね。"),
    cue(2, "00:00:02,000", "00:00:03,000", "大丈夫か。"),
    cue(3, "00:00:03,000", "00:00:04,000", "おいおい、")
  ];
  const { fake, requests, baseUrl } = await startFakeModel((prompt,n) => [
    JSON.stringify({1:"对不起。",2:"大丈夫か。",3:"おいおい、"}),
    "{}", "没事吧？", JSON.stringify({3:"おいおい、"}), JSON.stringify({3:"おいおい、"})
  ][n-1]);
  t.after(() => fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl),"",{});
  const prompts = requests.map(r => r.payload.messages[0].content);
  assert.equal(prompts.length,5);
  assert.match(prompts[1],/ごめんね/);
  assert.doesNotMatch(prompts[2],/ごめんね|おいおい|对不起/);
  assert.equal(result[1].translatedText,"没事吧？");
  assert.deepEqual(result.filter(r => r.translationReview).map(r => r.id),[3]);
});

test("plain single-cue review accepts a translation but not labels, other numbers or several replies", () => {
  const {singleChineseReply} = require("../electron/cue-quality.js");
  assert.equal(singleChineseReply("喂喂，","zh-CN"),"喂喂，");
  assert.equal(singleChineseReply("“你没事吧？”","zh-CN","大丈夫？"),"你没事吧？");
  assert.equal(singleChineseReply("“你没事吧？”","zh-CN","「大丈夫？」"),"“你没事吧？”");
  assert.equal(singleChineseReply("喂喂，","ja"),"");
  for (const bad of ['14":"台词', '译文：你好', '你好” “请进', '你好\n请进', '你好|||请进', '说话人2「你好」', '你好です', '{"12":"你好"}']) {
    assert.equal(singleChineseReply(bad,"zh-CN"),"");
  }
});

test("a review cannot borrow a whole neighbouring clause by adding a pronoun", async t => {
  const rows = [cue(20,"00:00:01,000","00:00:02,000","何時間でも、"),
    cue(21,"00:00:02,000","00:00:03,000","何日でもやってやるぞ")];
  const {fake,requests,baseUrl}=await startFakeModel((prompt,n)=>[
    JSON.stringify({20:"几个小时都行。",21:"何日でもやってやるぞ"}),
    "我几个小时都行，随时都可以做。", "多少天我都奉陪。"
  ][n-1]);
  t.after(()=>fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.equal(requests.length,3);
  assert.equal(result[1].translatedText,"多少天我都奉陪。");
});

test("context review checks added first-person subjects and respects explicit subjects and speaker changes", async t => {
  const rows = [
    {...cue(1,"00:00:00,000","00:00:01,000","旅行したいんでしょ？"),speaker:1},
    {...cue(2,"00:00:01,000","00:00:02,000","北海道に行きたい。"),speaker:1},
    {...cue(3,"00:00:02,000","00:00:03,000","私も行きたい。"),speaker:1},
    {...cue(4,"00:00:03,000","00:00:04,000","沖縄に行きたい。"),speaker:2}
  ];
  const {fake,requests,baseUrl} = await startFakeModel((prompt,n)=>n===1 ? JSON.stringify(
    {1:"你想去旅行，对吧？",2:"我想去北海道。",3:"我也想去。",4:"我想去冲绳。"}) : "说话人1「你想旅行吗？ ||| 你想去北海道。」");
  t.after(()=>fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.equal(requests.length,2);
  assert.match(requests[1].payload.messages[0].content,/你想去旅行/);
  assert.match(requests[1].payload.messages[0].content,/人称与前文/);
  assert.match(requests[1].payload.messages[0].content,/旅行したいんでしょ？ \|\|\| 北海道に行きたい。/);
  assert.equal(result[0].translatedText,"你想去旅行，对吧？");
  assert.equal(result[1].translatedText,"你想去北海道。");
  assert.equal(result[3].translatedText,"我想去冲绳。");
  assert.ok(result.every(r => !r.translationReview));
});

test("review cannot splice a neighbouring cue into a subtitle if the model loses the separator", async t => {
  const rows = [
    {...cue(1,"00:00:00,000","00:00:01,000","本人も来る。"),speaker:0},
    {...cue(2,"00:00:01,000","00:00:02,000","待ってください。"),speaker:0}
  ];
  const {fake,requests,baseUrl} = await startFakeModel((_,n)=>JSON.stringify(n===1
    ? {1:"我也会来。",2:"请等待。"} : {1:"他也会来，请等待。"}));
  t.after(()=>fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.equal(requests.length,2);
  assert.match(requests[1].payload.messages[0].content,/本人 翻译成 当事人/);
  assert.equal(result[0].translatedText,"我也会来。");
  assert.match(result[0].translationReview,/第三人称/);
  assert.equal(result[1].translatedText,"请等待。");
});

test("review allows shared names, abbreviations, numbers and explicitly preserved terms", () => {
  const { translationIssue } = require("../electron/translation-review.js");
  const issue = (src,dst,terms) => translationIssue(src,dst,"zh-CN",terms);
  for (const word of ["OpenAI","2026","京都","OK"]) assert.equal(issue(word,word),"");
  assert.equal(issue("カナ","カナ",[{source:"カナ",target:"カナ"}]),"");
  assert.match(issue("ありがとう","谢谢ございます"), /原文/);
  assert.match(issue("I cannot wait.","I cannot wait."), /未翻译/);
  assert.match(issue("はじめまして","好".repeat(150)), /长度/);
  assert.match(issue("とても長い文章を全部書いたのに何もありません","无"), /漏译/);
});

test("a local translation model skips the steps it cannot do; cloud models keep them", () => {
  const local = server.normalizeLlmConfig({ provider: "local", model: "hy-mt2-7b" });
  assert.equal(server.isLocalTranslationModel(local), true);
  assert.equal(server.canUseLlmSemanticSegmentation(local), false, "no boundary repair / LLM split / correction");
  assert.equal(server.canExtractAutoGlossary(local), true, "7B extracts the auto glossary");
  assert.equal(server.canExtractAutoGlossary(server.normalizeLlmConfig({ provider: "local", model: "hy-mt2-1.8b" })), false);
  const cloud = server.normalizeLlmConfig({ provider: "gemini", apiKey: "x", model: "gemini-3-flash-preview" });
  assert.equal(server.isLocalTranslationModel(cloud), false);
  assert.equal(server.canUseLlmSemanticSegmentation(cloud), true);
});

test("the old Ollama-style local settings move to a catalog model; concurrency follows the server's slots", () => {
  const migrated = server.normalizeLlmConfig({ provider: "local", baseUrl: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b" });
  assert.match(migrated.model, /^hy-mt2-/);
  assert.equal(migrated.baseUrl, "");
  assert.equal(server.getTranslationConcurrency({ ...migrated, localParallel: 4 }), 4);
});

test("correction with a local translation model keeps the transcript and says why", async () => {
  const transcriptDir = path.join(APP_DATA_DIR, "transcripts");
  fs.mkdirSync(transcriptDir, { recursive: true });
  const srt = path.join(transcriptDir, "local-correct.srt");
  fs.writeFileSync(srt, "1\n00:00:01,000 --> 00:00:02,000\n星見の、案内だ。\n\n2\n00:00:03,000 --> 00:00:04,000\n有線?\n", "utf8");
  const { Readable } = require("node:stream");
  const req = Readable.from([Buffer.from(JSON.stringify({ file: "data/transcripts/local-correct.srt", llmConfig: { provider: "local", model: "hy-mt2-7b" }, mode: "standard" }))]);
  req.headers = { "content-type": "application/json", "x-task-id": "local-correct" };
  let status = 0;
  let body = "";
  await server.handleCorrectTranscript(req, { writeHead(code) { status = code; }, end(text) { body = text; } });
  const result = JSON.parse(body);
  assert.equal(status, 200, body);
  assert.equal(result.mode, "off");
  assert.deepEqual(result.segments.map((segment) => segment.sourceText), ["星見の、案内だ。", "有線?"]);
  const log = fs.readFileSync(path.join(APP_DATA_DIR, "logs", "task-local-correct.log"), "utf8");
  assert.match(log, /本次使用离线整理.*不调用云端校正/);
});

// llama-server answers "Compute error." when the GPU runs out of memory (seen
// with a second big model loaded). Retrying cannot help, and that text tells
// the user nothing about what to do.
test("a local model out of GPU memory stops with advice instead of the raw error", async () => {
  const requests = [];
  const fake = http.createServer((req, res) => {
    requests.push(req.url);
    req.resume();
    req.on("end", () => {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { code: 500, message: "Compute error.", type: "server_error" } }));
    });
  });
  fake.unref();
  await new Promise((resolve) => fake.listen(0, "127.0.0.1", resolve));
  const config = localConfig(`http://127.0.0.1:${fake.address().port}/v1`);
  await assert.rejects(server.translateWithProvider(SAMPLE_CUES.slice(0, 3), "zh-CN", config), (error) => {
    assert.match(error.message, /本地模型内存不足/);
    assert.match(error.message, /换小一档的模型/);
    return true;
  });
  fake.close();
  assert.equal(requests.length, 1, "no retries that cannot help");
});

test("Windows Vulkan OOM and missing-driver errors are explained in Chinese too", () => {
  assert.equal(typeof server.explainLocalModelError, "function");
  for (const raw of [
    "本地模型启动失败（llama-server 已退出）。\nggml_vulkan: Device memory allocation of size 18236702880 failed.",
    "ggml_vulkan: ErrorOutOfDeviceMemory (VK_ERROR_OUT_OF_DEVICE_MEMORY)",
    "failed to allocate Vulkan0 buffer",
    "terminate called after throwing an instance of 'std::bad_alloc'"
  ]) {
    const explained = server.explainLocalModelError(new Error(raw));
    assert.match(explained.message, /本地模型内存不足/, raw);
  }
  const missingDriver = server.explainLocalModelError(new Error("The code execution cannot proceed because vulkan-1.dll was not found."));
  assert.match(missingDriver.message, /Vulkan 显卡驱动/);
  const source = fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8");
  const prepareFn = source.match(/async function prepareLocalLlmConfig\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(prepareFn, /explainLocalModelError/, "startup failures should also pass through explainLocalModelError");
  const dlFn = source.match(/async function handleDownloadLocalLlm\([\s\S]*?\r?\n}\r?\n/)[0];
  assert.match(dlFn, /extractZipWithPowerShellAsync/, "Windows zip extraction should not block the event loop");
});

test("similar translations preserve contrasts, names, numbers and the entire third cue", () => {
  const check = (parts, source) => assert.deepEqual(server.splitLocalTranslatorUnit(parts.join(" ||| "), source, "zh-CN"), parts);
  check(["有人同意", "有人不同意。"], ["賛成する人も", "反対する人も。"]);
  check(["我同意", "我不同意", "明天再谈。"], ["賛成", "反対", "また明日。"]);
  check(["上次的第一名是小田。", "这次是小林。"], ["前回の一位は小田さん", "今度は小林さん。"]);
  check(["第一批总共有120人参加。", "20人参加。"], ["前のグループは120人", "次は20人。"]);
  check(["我已经清清楚楚地说过我同意。", "我不同意。"], ["はっきり賛成と言った", "私は反対。"]);
  check(["我知道。", "我知道。"], ["分かる", "分かる。"]);
});

test("speaker changes separate replies but do not tear a contiguous word in two", () => {
  function units(text, reply, speaker, next, gap = 100) {
    return server.groupLocalTranslatorUnits([
      {...cue(1,"00:00:01,000","00:00:02,000",text),speaker},
      {...cue(2,server.formatSrtTime(2000+gap),"00:00:04,000",reply),speaker:next}
    ]);
  }
  assert.deepEqual(units("私は行く","私は行かない。",0,"1"), [[0],[1]]);
  assert.deepEqual(units("私は行く","私は行かない。",1,2,0), [[0],[1]]);
  assert.deepEqual(units("私は行く","私は行かない。",null,2), [[0,1]]);
  assert.deepEqual(units("私お待ち","しておりました。",5,12,68), [[0,1]]);
  assert.deepEqual(units("私お待ち","しておりました。",5,12,400), [[0],[1]]);
  assert.deepEqual(units("私お待ち","わかりました。",5,12,68), [[0],[1]]);
  assert.deepEqual(units("しかし若","いから",5,6,0), [[0,1]]);
  assert.deepEqual(units("しかし若","いから",5,6,700), [[0],[1]]);
  assert.deepEqual(units("しかし若","いから",5,5,700), [[0,1]]);
});

test("proportional fallback reserves real text for every cue when the model strands punctuation", () => {
  const split = (text,source) => server.splitLocalTranslatorUnit(text,source,"zh-CN");
  assert.deepEqual(split("请进吧 |||。",["いらっしゃいま","すって。"]),["请进","吧。"]);
  for (const text of ["走吧 ||| 。", "请进吧 ||| 。 ||| ！", "𠮷野家 ||| ！ ||| ！"]) {
    const source = text.split("|||").map((v,i)=>i===0?"ずっと待っていました":"よ");
    const parts = split(text,source);
    assert.equal(parts.join(""),text.replace(/\s*\|\|\|\s*/g,""));
    assert.ok(parts.every(x=>/[\p{L}\p{N}]/u.test(x)),parts);
  }
});

test("a merged answer too short for its cues is retried without accepting quotes as speech", async t => {
  for (const [text, source] of [["「好」", ["はい", "はい。"]], ["嗯", ["あ", "の", "ね。"]], ["“OK”", ["All", "right."]]]) {
    assert.deepEqual(server.splitLocalTranslatorUnit(text, source, "zh-CN"), []);
  }
  const calls = [];
  const translations = { 13: "每天挨骂，", 14: "受不了了。", 15: "不是我。" };
  t.mock.method(global, "fetch", async (url, init) => {
    const prompt = JSON.parse(init.body).messages[0].content;
    const object = JSON.parse(prompt.split("# 数据输入\n").at(-1));
    calls.push(Object.keys(object));
    const content = JSON.stringify(Object.fromEntries(Object.keys(object).map(key => [
      key, object[key].includes("|||") ? "「好」" : translations[key]
    ])));
    return new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200 });
  });
  const config = localConfig("http://example.invalid/v1");
  const rows = await server.translateWithProvider(SAMPLE_CUES.slice(0, 3), "zh-CN", config);
  assert.deepEqual(rows.map(row => row.translatedText), Object.values(translations));
  assert.deepEqual(calls, [["13", "15"], ["13", "14"]]);

  // Even when no other cues were recovered the retry should send one batch.
  calls.length = 0;
  const pair = await server.translateWithProvider(SAMPLE_CUES.slice(0, 2), "zh-CN", config);
  assert.deepEqual(pair.map(row => row.translatedText), Object.values(translations).slice(0, 2));
  assert.deepEqual(calls, [["13"], ["13", "14"]]);
});

test("a punctuation-only answer on a separate retry cannot replace spoken text", async t => {
  const calls = [];
  t.mock.method(global, "fetch", async (url, init) => {
    const prompt = JSON.parse(init.body).messages[0].content;
    const object = JSON.parse(prompt.split("# 数据输入\n").at(-1));
    calls.push(Object.keys(object));
    const content = JSON.stringify(object[13]?.includes("|||") ? { 13: "嗯" } : { 13: "每天挨骂，", 14: "。" });
    return new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200 });
  });
  const pair = await server.translateWithProvider(SAMPLE_CUES.slice(0, 2), "zh-CN", localConfig("http://example.invalid/v1"));
  assert.deepEqual(calls, [["13"], ["13", "14"], ["14"]]);
  assert.deepEqual(pair.map(row => row.translatedText), ["每天挨骂，", SAMPLE_CUES[1].sourceText]);
});

test("a local batch stays intact across partial memory, then reuses a complete matching context", async t => {
  const rows = ["The bus.", "Only", "one", "more", "stop.", "Wait", "there."].map((text,i) =>
    cue(i+1, "00:00:0"+i+",000", "00:00:0"+i+",500", text));
  const memoryPath = path.join(APP_DATA_DIR, "stable-context.json");
  const memory = { entries: {} };
  server.recordTranslationMemoryEntries(memory, [rows[0],rows[4]].map(row => ({...row, translatedText:"old"})), "zh-CN");
  server.saveTranslationMemory(memoryPath, memory);
  const {fake, requests, baseUrl} = await startFakeModel(prompt => {
    const obj = JSON.parse(prompt.split("# 数据输入\n").at(-1));
    return JSON.stringify(Object.fromEntries(Object.entries(obj).map(([key,value]) =>
      [key, value.split("|||").map((_,j) => "新译"+key+j).join(" ||| ")])));
  });
  t.after(() => fake.close());
  const run = data => server.translateWithProvider(data, "zh-CN", localConfig(baseUrl), "", {memoryPath});
  const first = await run(rows);
  assert.equal(requests.length,1);
  assert.ok(first.every(row=>row.translatedText.startsWith("新译")));
  assert.equal((await run(rows))[1].translatedText,first[1].translatedText);
  assert.equal(requests.length,1);
  await run(rows.map((r,i)=> i===4 ? {...r,sourceText:"A different stop."} : r));
  assert.equal(requests.length,2);
});

test("excess separators and truncated JSON keys never survive partial response recovery", async t => {
  const rows = ["First.", "Second.", "Third.", "Fourth."].map((text,i) =>
    cue(i+1,"00:00:0"+i+",000","00:00:0"+i+",900",text));
  const {fake,requests,baseUrl} = await startFakeModel((prompt,n) => n===1
    ? JSON.stringify({1:"甲|||乙",3:'丙 4":"丁',4:"丁"})
    : JSON.stringify({1:"甲",2:"乙",3:"丙"}));
  t.after(()=>fake.close());
  const result = await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.deepEqual(result.map(s=>s.translatedText),["甲","乙","丙","丁"]);
  assert.deepEqual(requests.map(r=>Object.keys(JSON.parse(r.payload.messages[0].content.split("# 数据输入\n").at(-1)))),
    [["1","2","3","4"],["1","2","3"]]);
});

test("a Japanese dependent clause and long predicate translate together on separate original time codes", async t => {
  const rows = [
    {...cue(4,"00:00:02,000","00:00:04,000","みんなで協力するのが"),speaker:2},
    {...cue(5,"00:00:04,000","00:00:06,000","当然だと思いませんか。"),speaker:2}
  ];
  assert.deepEqual(server.groupLocalTranslatorUnits(rows), [[0,1]]);
  assert.deepEqual(server.groupLocalTranslatorUnits([rows[0],{...rows[1],speaker:3}]), [[0],[1]]);
  const {fake,baseUrl} = await startFakeModel(()=>JSON.stringify({4:"大家互相合作， ||| 难道不是理所当然的吗？"}));
  t.after(()=>fake.close());
  const result=await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.deepEqual(result.map(s=>s.translatedText),["大家互相合作，","难道不是理所当然的吗？"]);
  assert.deepEqual(result.map(s=>[s.start,s.end]),rows.map(s=>[s.start,s.end]));
});

test("recursive completion accepts an unnumbered single Chinese answer and keeps the good siblings", async t => {
  const rows=[cue(96,"00:00:11,000","00:00:12,000","待って。"),cue(97,"00:00:12,000","00:00:13,000","無理です。")];
  const {fake,requests,baseUrl}=await startFakeModel((_,n)=>n===1?'{"96":"等等。","97」「不可能。」}':"不可能。");
  t.after(()=>fake.close());
  const result=await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.deepEqual(result.map(s=>s.translatedText),["等等。","不可能。"]);
  assert.equal(requests.length,2);
  assert.match(requests[1].payload.messages[0].content,/只翻译这一条/);
  assert.ok(!result[1].translationFallback);
});

test("Chinese subtitles protect compounds even when the model itself breaks a word",()=>{
  const sources=["先生はご存知ないでしょうが、3年ほど前まで弊所に席を置いて","いた弁護士です。"];
  for (const sep of [""," ||| "]) {
    const parts=server.splitLocalTranslatorUnit("您可能不知道，他三年前还在这家律"+sep+"所工作。",sources,"zh-CN");
    assert.equal(parts.join(""),"您可能不知道，他三年前还在这家律所工作。");
    assert.ok(parts.some(p=>p.includes("律所")));
  }
});

test("neighbor review retries a borrowed line and keeps actual repeated dialogue", async t => {
  const rows=["Is that all?","Yes, yes.","See you.","See you."].map((text,i)=>
    cue(i+1,"00:00:0"+i+",000","00:00:0"+i+",800",text));
  const {fake,requests,baseUrl}=await startFakeModel((prompt,n)=>JSON.stringify(n===1?
    {1:"就这些吗？",2:"好的好的，就这些吗？",3:"明天还是同一时间见。",4:"明天还是同一时间见。"}:{2:"好的。"}));
  t.after(()=>fake.close());
  const result=await server.translateWithProvider(rows,"zh-CN",localConfig(baseUrl));
  assert.equal(requests.length,2);
  assert.equal(result[1].translatedText,"好的。");
  assert.equal(result[2].translatedText,result[3].translatedText);
});
