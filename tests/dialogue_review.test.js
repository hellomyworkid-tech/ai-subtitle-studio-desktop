const test = require("node:test");
const assert = require("node:assert/strict");
const { languageWindows, confirmedMandarin, refineDialogue, padBriefCues } = require("../electron/dialogue-review");
const quality = require("../electron/cue-quality");

test("mixed-language checks require nearby evidence and two consistent readings", () => {
  const phrase = {start:3,end:4,text:"相場"};
  assert.deepEqual(languageWindows([phrase]),[]);
  assert.deepEqual(languageWindows([phrase,{start:5,end:6,text:"中国語ですか"}]),[0]);
  assert.equal(confirmedMandarin("相場","你好吗?","你好吗"),"你好吗？");
  assert.equal(confirmedMandarin("相場","你好","您好"),"");
  assert.equal(confirmedMandarin("相場","日本人","日本人"),"");
});

test("short display extensions respect gaps, neighbors, word times and video end", () => {
  const rows=[{start:0,end:0.05},{start:0.4,end:0.5},{start:1.5,end:1.52,words:[{start:1.5,end:1.52}]}];
  assert.equal(padBriefCues(rows,1.57),3);
  assert.equal(rows[0].start,0);
  assert.equal(rows[0].end,0.4);
  assert.equal(rows[2].end,1.57);
  assert.equal(rows[2].words[0].start,1.5);
  assert.ok(rows.every((r,i)=>r.end>r.start && (!i||r.start>=rows[i-1].end)));
});

test("split a name and reply only when separated, index words, and never silently change a possible name", () => {
  const r={language:"ja",segments:[
    {start:1,end:2.4,text:"きたむら",words:[{text:"きたむら",start:1,end:2.4}]},
    {start:4,end:5.3,text:"北村さんはい",words:[{text:"北村さん",start:4,end:4.5},{text:"はい",start:4.9,end:5.3}]},
    {start:7,end:8,text:"はいはい",words:[{text:"はい",start:7,end:7.5},{text:"はい",start:7.5,end:8}]}]};
  refineDialogue(r,8);
  assert.deepEqual(r.segments.map(x=>x.text),["きたむら","北村さん","はい","はいはい"]);
  assert.match(r.segments[0].sourceReview,/北村/);
  assert.equal(r.segments[3].wordEnd,r.words.length);
});
test("cue artifacts are distinct from valid quotes and real repetition", () => {
  assert.ok(quality.damagedField('半句 15":"多余一句',"Half."));
  assert.ok(!quality.damagedField("第「94」号，时间 10:30。","Number 94 at 10:30."));
  assert.ok(!quality.echoIssue({sourceText:"はい",translatedText:"好的"},{sourceText:"はい",translatedText:"好的"}));
  assert.ok(quality.echoIssue({sourceText:"はいはいはいはい",translatedText:"好的好的好的好的，这边就可以了。"},
    {sourceText:"はいはいはいはい、こちらでOKです。",translatedText:"是是是是，这边就可以了哦。"}));
});
