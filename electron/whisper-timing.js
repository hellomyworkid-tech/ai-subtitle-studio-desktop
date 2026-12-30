"use strict";

const { padBriefCues, languageWindows, confirmedMandarin } = require("./dialogue-review");
const compact = t => String(t).replace(/\s+/g, "");
const round = t => Math.round(t * 1000) / 1000;
const punctuation = /[。！？!?…]["'”’」』）)]*$/u;
const letters = /[\p{L}\p{N}]/u;

// Keep lexical tokens, including the zero-duration pieces produced by BPE.
// Attach those to the nearest timed token without inventing a time.
function timedWords(raw, duration) {
  const result = [];
  let pending = "";
  for (const v of raw.words || []) {
    const word = String(v.word ?? v.text ?? "");
    const start = round(Math.max(0, Number(v.start)));
    const end = round(Math.min(duration || Infinity, Number(v.end)));
    if (!Number.isFinite(start + end) || end < start - 0.001) return null;
    const prev = result.at(-1);
    if (start >= end || !word.trim()) {
      if (prev) prev.text += word;
      else pending += word;
      continue;
    }
    if (prev && prev.end > start + 0.02) return null;
    result.push({start, end, text: pending + word, probability: v.probability, segmentId: raw.id});
    pending = "";
  }
  const chars = result.map(w => w.text).join("");
  return result.length && compact(chars) === compact(raw.text) ? result : null;
}

function splitWords(words, language, emit) {
  let begin = 0;
  for (let i = 1; i < words.length; i++) {
    const prev = words[i-1], next = words[i];
    const pause = next.start - prev.end;
    const stop = punctuation.test(prev.text.trim()) ||
      (/\.$/.test(prev.text) && /^\s/u.test(next.text) && !/\b(?:Mr|Dr|Mrs|Ms|Prof|St)\.$/i.test(prev.text));
    if (!stop && pause < 0.65) continue;
    if (prev.end - words[begin].start < 0.18 || words.at(-1).end - next.start < 0.18) continue;
    if (!stop && compact(words.slice(begin,i).map(w=>w.text).join("")).length<=4 &&
        /[、,]$/.test(prev.text) && pause < 1) continue;
    if (!letters.test(words.slice(begin,i).map(w=>w.text).join("")) || !letters.test(words.slice(i).map(w=>w.text).join(""))) continue;
    splitLong(words.slice(begin,i),language,emit);
    begin = i;
  }
  splitLong(words.slice(begin),language,emit);
}

// When the readability pass wants smaller screenfuls, split only at a
// complete word. Retain each slice's timing metadata and any natural pause.
function timedParts(segment, parts) {
  if (!Array.isArray(segment.words) || !segment.words.length) return null;
  const words=segment.words, out=[];
  let offset=0;
  for (const part of parts) {
    const start=offset, target=compact(part);
    let actual="";
    while (offset<words.length && actual.length<target.length) actual+=compact(words[offset++].text);
    if (!target || actual!==target) return null;
    const span=words.slice(start,offset);
    if (span.at(-1).endMs-span[0].startMs<350) return null;
    out.push({words:span,startMs:span[0].startMs,endMs:span.at(-1).endMs,
      ...(Number.isInteger(segment.wordStart) ? {wordStart:segment.wordStart+start,wordEnd:segment.wordStart+offset} : {})});
  }
  return offset===words.length ? out : null;
}

// Choose clause boundaries among actual token times. Leave a long sentence
// intact for translation if a readable internal cut cannot be established.
function splitLong(words, language, emit) {
  const full = words.map(w=>w.text).join("");
  if (language !== "ja" || full.length <= 35 || words.length < 4) return emit(words);
  const segmenter = new Intl.Segmenter("ja",{granularity:"word"});
  const breaks = new Set([...segmenter.segment(full)].map(s=>s.index));
  let left = "", cut = 0, score = -Infinity;
  for (let i=1;i<words.length;i++) {
    left += words[i-1].text;
    const right = full.slice(left.length);
    if (left.length < 7 || right.length < 7 || !breaks.has(left.length) ||
        words[i-1].end - words[0].start < 0.75 || words.at(-1).end - words[i].start < 0.75) continue;
    const weight = /[、，,]$/.test(left) ? 10 :
      /(?:のが|のは|だが|けれども|ですので|ですが|まして|だから|なので|から|ながら|すると|であり)$/u.test(left) ? 8 :
      words[i].start - words[i-1].end >= 0.24 ? 6 : 0;
    if (!weight) continue;
    const value = weight - Math.abs(left.length-right.length)*0.11;
    if (value>score) { score=value;cut=i; }
  }
  if (!cut) return emit(words);
  splitLong(words.slice(0,cut),language,emit);
  splitLong(words.slice(cut),language,emit);
}

function parseTiming(payload, duration, clean, ignore) {
  if (!Array.isArray(payload?.segments) || !payload.segments.length) return null;
  const language = String(payload.language || "").toLowerCase();
  const segments = [], words = [];
  for (const raw of payload.segments) {
    const text = clean(raw.text || "");
    if (!text || ignore(text)) continue;
    const timed = timedWords(raw,duration);
    if (!timed || (segments.length && timed[0].start < segments.at(-1).end - 0.02)) return null;
    splitWords(timed,language,part=>{
      const wordStart=words.length;
      words.push(...part);
      segments.push({id:segments.length+1, start:part[0].start, end:part.at(-1).end,
        text:clean(part.map(w=>w.text).join("")), wordStart,wordEnd:words.length});
    });
  }
  if (!segments.length || !words.length) return null;
  return {language,segments,words,xxlWordTiming:true};
}

// MLX emits already cleaned sentences and a single word array. Keep MLX's
// own text and indices: rebuilding from raw words can resurrect a filtered
// hallucination or erase spacing between Latin words.
function fromMlx(payload) {
  if (payload?.engine !== "whisper-mlx-sentence" || payload.config?.wordTimestamps !== true ||
      !Array.isArray(payload.words) || !Array.isArray(payload.segments) || !payload.segments.length ||
      !Number.isFinite(payload.duration) || payload.duration <= 0) return null;
  const { language, words, duration } = payload;
  const segments = [];
  let previousEnd = 0;
  for (const row of payload.segments) {
    const { wordStart, wordEnd, sourceText, start, end } = row;
    if (typeof sourceText !== "string" || !sourceText.trim() ||
        !Number.isInteger(wordStart) || !Number.isInteger(wordEnd) ||
        wordStart < previousEnd || wordEnd <= wordStart || wordEnd > words.length ||
        !Number.isFinite(start) || !Number.isFinite(end) || start < (segments.at(-1)?.end ?? 0) ||
        end <= start || end > duration + 0.001) return null;
    previousEnd = wordEnd;
    const span = words.slice(wordStart, wordEnd);
    let last = start;
    for (const word of span) {
      if (!word?.text || !Number.isFinite(word.start) || !Number.isFinite(word.end) ||
          word.start < last - 0.001 || word.end <= word.start || word.end > end + 0.001) return null;
      last = word.end;
    }
    if (compact(span.map(w => w.text).join("")) !== compact(sourceText)) return null;
    const { sourceText: text, ...metadata } = row;
    // Never divide a prepared display string by a character ratio. A gap
    // may be split only when the original characters line up with the words.
    if (language !== "ja" || row.music || span.map(w => w.text).join("") !== text) {
      segments.push({ ...metadata, id: segments.length + 1, text });
      continue;
    }
    let offset = wordStart;
    splitWords(span, language, part => {
      const next = offset + part.length;
      segments.push({ ...metadata, id: segments.length + 1, text: part.map(w => w.text).join(""),
        wordStart: offset, wordEnd: next, start: offset === wordStart ? start : part[0].start,
        end: next === wordEnd ? end : part.at(-1).end });
      offset = next;
    });
  }
  return { ...payload, segments, mlxWordTiming: true };
}

function hasWordTiming(payload) {
  return payload?.xxlWordTiming === true || payload?.mlxWordTiming === true;
}

// Require a domain-specific construction in the same sentence or nearby
// dialogue. Do not replace homophones globally. Preserve the original in
// the sidecar and mark each change for review in the editor.
const rules = [
  [/戦車(?=も|を|す|し|が|代|場)/gu,"洗車", /(?:洗車|車を洗|ワックス|ガソリン|弁償|車の汚れ)/u, /戦争|砲|軍隊|装甲|戦場/u],
  [/校長(?=(?:から|に|の柄)[^。！？!?]{0,14}指紋)/gu,"包丁",/指紋/u,/学校|生徒|先生|教師/u],
  [/こっちなのぞ(?=[!！。]|$)/gu,"こっちなんだぞ",/弁償|払う|負担/u],
  [/^自分(?=[、,，]\s*被告人)/u,"主文",/懲役|刑に処|無罪/u],
  [/未決交流(?=日数|期間|中)/gu,"未決勾留",/刑|算入|懲役|判決/u],
  [/高訴審/gu,"控訴審",/弁護|無実|判決|裁判|控訴/u],
  [/国宣(?=弁護|なんて|の弁護)/gu,"国選",/弁護|控訴|裁判|一審/u],
  [/視線(?=になって|弁護人)/gu,"私選",/弁護|控訴|国選/u],
  [/ウイジン(?=は|を|で)/gu,"初陣",/勝利|初戦|出場|戦い/u],
  [/資本業務提供/gu,"資本業務提携",/資本業務/u],
  [/大腸筋/gu,"大胸筋",/三頭筋|腹筋|腹背筋|胸板|筋肉/u],
  [/年金(?=の入り具合|の入った)/gu,"年季",/バッグ|鞄|道具|ベテラン/u,/支給|退職|受給/u],
  [/人行き(?=区間)/gu,"一駅",/席を譲|電車|駅前/u],
  [/通りで(?=日本語|英語)/gu,"道理で",/上手|うまい|流暢/u],
  [/一応に(?=断じ|決めつけ)/gu,"一様に",/年齢|若い|一律|年を召/u]
];
const familyReadings = {山:"ヤマ",田:"タ",中:"ナカ",佐:"サ",藤:"トウ",鈴:"スズ",木:"キ",高:"タカ",橋:"ハシ",小:"コ",林:"バヤシ",松:"マツ",坪:"ツボ",倉:"クラ",川:"カワ",井:"イ",上:"ウエ",森:"モリ",村:"ムラ",石:"イシ",原:"ハラ",渡:"ワタ",辺:"ナベ",前:"マエ",本:"モト"};
function change(row, text, note) {
  row.rawSourceText ||= row.text;
  row.sourceReview = note + " · 原识别「" + row.rawSourceText.slice(0,52) + "」";
  row.text = text;
}
function refineJapanese(result, protectedTerms=[]) {
  if (result.language!=="ja") return [];
  const {segments,words}=result, names = new Map();
  for (const row of segments) {
    for (const match of row.text.matchAll(/([\p{Script=Han}]{2,3})(?:さん|くん|先生|君|様|ちゃん)/gu)) {
      const reading = [...match[1]].map(c=>familyReadings[c]);
      if (!reading.every(Boolean)) continue;
      const key = reading.join("");
      if (!names.has(key)) names.set(key, new Set());
      names.get(key).add(match[1]);
    }
  }
  for (const [i,row] of segments.entries()) {
    if (row.music || protectedTerms.some(t=>t && row.text.includes(t))) continue;
    const context=segments.slice(Math.max(0,i-3),i+4).filter(s=>s.start<row.end+13 && s.end>row.start-13).map(s=>s.text).join("\n");
    for (const [pattern,target,required,excluded] of rules) {
      if (!required.test(context) || excluded?.test(context)) continue;
      const fixed = row.text.replace(pattern,target);
      if (fixed !== row.text) change(row,fixed,"根据上下文校正同音词，请回听");
    }
    const call = /^([ァ-ヴ]{3,9})ー*[！!？?。]*$/u.exec(row.text);
    const candidates = call && names.get(call[1]);
    if (candidates?.size === 1) change(row,row.text.replace(/^[ァ-ヴー]+/u,[...candidates][0]),"与片中称呼读音一致，请核对人名");
  }
  return languageWindows(segments).filter(i=>{
    const row=segments[i];
    const scores=words.slice(row.wordStart,row.wordEnd).map(w=>w.probability).filter(Number.isFinite);
    return !row.music && !row.rawSourceText && !protectedTerms.some(t=>t && row.text.includes(t)) &&
      scores.length && scores.reduce((s,v)=>s+v,0)/scores.length < .60;
  }).slice(0,4);
}

// Speaker clusters can extend a fraction of a second past a question.
// Only use the answering speaker when timing and the next turn support it.
function checkReplies(result, turns) {
  if (!hasWordTiming(result) || result.language!=="ja") return;
  const rows=result.segments;
  for (let i=1;i<rows.length-1;i++) {
    const prev=rows[i-1],r=rows[i],next=rows[i+1];
    if (!/[？?]$/u.test(prev.sourceText ?? prev.text) || !/^(?:はい|いえ|いいえ|ううん|ええ)[。！!]?$/u.test(r.sourceText ?? r.text) ||
        !Number.isInteger(prev.speaker) || !Number.isInteger(next.speaker) || prev.speaker!==r.speaker ||
        next.speaker===prev.speaker || r.start-prev.end>.35 || next.start-r.end>1.1) continue;
    const finish=result.words[r.wordEnd-1]?.end;
    if (!finish || finish-r.start>1 || !turns.some(t=>t.speaker===r.speaker && t.start<=prev.end &&
        t.end>=r.start && t.end<=finish-.15)) continue;
    r.speaker=next.speaker;
    r.sourceReview ||= "问答交界处的短答，已按后续说话人归类，请核对";
  }
}
function applyListening(result,indices,answers) {
  for (const [n,i] of indices.entries()) {
    const row=result.segments[i], samples=answers?.[n] || [];
    let confirmed="";
    for (let j=0;j<samples.length&&!confirmed;j++) {
      for(const other of samples.slice(j+1)) {
        confirmed=confirmedMandarin(row.text,samples[j],other);
        if(confirmed)break;
      }
    }
    const distinct = new Set(samples.map(s=>s.replace(/[\p{P}\s]/gu,"")));
    if (confirmed && distinct.size === 1 && /(?:[吗呢么？?]|谢谢|对不起|请问|中文|中国|日本|什么)/u.test(confirmed)) {
      change(row,confirmed,"多次普通话复听一致，请核对");
    }
    else row.sourceReview ||= "附近可能切换了语言，识别置信度偏低，请回听";
  }
}

function finish(result,duration) {
  const rows=result.segments;
  for(let i=1;i<rows.length;i++) {
    if(rows[i-1].end>rows[i].start) rows[i-1].end=rows[i].start;
  }
  return padBriefCues(rows,duration);
}

module.exports={fromMlx,hasWordTiming,parseTiming,refineJapanese,applyListening,finish,timedParts,checkReplies};
