"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const timing = require("../electron/whisper-timing");
const quality = require("../electron/cue-quality");
const parse = (tokens) => timing.parseTiming({language:"ja", segments:[{
  id:1,text:tokens.map(t=>t[2]).join(""),words:tokens.map(([start,end,word])=>({start,end,word,probability:0.8}))
}]}, 10, s=>s.trim(), ()=>false);

test("XXL keeps native token pauses, punctuation and zero-duration subwords",()=>{
  const result=parse([[0,.52,"いえ"],[1.45,1.75,"彼"],[1.75,1.75,"は"],[1.75,3,"医者です。"],[3,3.5,"本当?"]]);
  assert.deepEqual(result.segments.map(s=>s.text),["いえ","彼は医者です。","本当?"]);
  assert.deepEqual(result.segments.map(s=>s.start),[0,1.45,3]);
  assert.equal(result.words[1].text,"彼は");
  assert.deepEqual(result.segments.map(s=>[s.wordStart,s.wordEnd]),[[0,1],[1,3],[3,4]]);
});
test("XXL incomplete output safely selects SRT compatibility",()=>{
  assert.equal(timing.parseTiming({segments:[{text:"No timestamps"}]},5,String,()=>false),null);
  assert.equal(timing.parseTiming({segments:[{text:"Unmatched",words:[{word:"U",start:0,end:1}]}]},5,String,()=>false),null);
  assert.equal(parse([[2,1,"invalid"]]),null);
});
test("offline Japanese review preserves originals, respects protected terms and checks context",()=>{
  const segments=["うちが弁償する。","戦車もできないの?","坪倉さん","ツボクラー!","未決交流日数中の期間を刑に算入する。"].map((text,i)=>({text,start:i,end:i+1}));
  const recheck=rows=>timing.refineJapanese({segments:rows,words:[],language:"ja"},["未決交流"]);
  recheck(segments);
  assert.equal(segments[1].text,"洗車もできないの?");
  assert.equal(segments[1].rawSourceText,"戦車もできないの?");
  assert.match(segments[1].sourceReview,/戦車/);
  assert.equal(segments[3].text,"坪倉!");
  assert.match(segments[4].text,/未決交流/);
  const military=[{text:"戦場で戦車を見た",start:0,end:1},{text:"損害を弁償する",start:1,end:2}];
  recheck(military);assert.match(military[0].text,/戦車/);
});
test("mixed speech changes only with agreeing, language-specific evidence",()=>{
  const x={segments:[{text:"二相馬"},{text:"未知"},{text:"日本女?"}]};
  timing.applyListening(x,[0,1,2],[["你说我吗","你说我吗？"],["我是小王","张三"],["你是我媽","你是我妈"]]);
  assert.equal(x.segments[0].text,"你说我吗？");assert.equal(x.segments[1].text,"未知");
  assert.equal(x.segments[2].text,"日本女?");assert.ok(x.segments[2].sourceReview);
});
test("short speakers use speech ends, not display padding, and no cue crosses the video end",()=>{
  const r=parse([[0,1,"本当?"],[1.03,1.61,"いえ"],[2.53,3,"彼はね。"],[3.4,3.48,"はい"]]);
  r.segments.forEach((s,i)=>s.speaker=i<2?5:6);
  timing.finish(r,3.55);
  timing.checkReplies(r,[{speaker:5,start:0,end:1.35},{speaker:6,start:2.52,end:3.5}]);
  assert.equal(r.segments[1].speaker,6);
  assert.ok(r.segments[1].sourceReview);
  assert.ok(r.segments.at(-1).end<=3.55);
  assert.ok(r.segments.every((z,i,rows)=>!i||rows[i-1].end<=z.start));
});
test("readability splits retain real token spans, never divide a word",()=>{
  const row={wordStart:8,words:[{text:"律师",startMs:0,endMs:860},{text:"事务所",startMs:900,endMs:2100}]};
  const sliced=timing.timedParts(row,["律师","事务所"]);
  assert.deepEqual(sliced.map(s=>[s.startMs,s.endMs,s.wordStart,s.wordEnd]),[[0,860,8,9],[900,2100,9,10]]);
  assert.equal(timing.timedParts(row,["律","师事务所"]),null);
});
test("a repeated question differs from a genuine reply",()=>{
  assert.equal(quality.repeatedQuestion("您有想过或者考虑过我的情况吗？","考虑过吗？"),true);
  assert.equal(quality.repeatedQuestion("您有想过或者考虑过我的情况吗？","没有考虑过吗？"),false);
  assert.equal(quality.polishChinese("3年前之前，患有心脏病。"),"3年前，患有心脏病。");
});
