"use strict";

// A pronunciation match only raises a review hint. Surnames have many readings.
const endings = new Map(Object.entries({
  山:"やま", 川:"かわ", 村:"むら", 沢:"さわ", 田:"た", 原:"はら", 倉:"くら", 蔵:"くら",
  木:"き", 坂:"さか", 林:"はやし", 野:"の", 島:"しま", 橋:"はし", 崎:"さき", 本:"もと",
  井:"い", 松:"まつ", 森:"もり", 谷:"たに", 口:"くち", 岡:"おか", 藤:"とう", 代:"しろ", 中:"なか"
}));
function nameHint(segment, names) {
  const reading = segment.text.replace(/[ー。！？!?っ…〜]/gu, "");
  if (segment.end - segment.start < 1 || !/^[ぁ-ん]{4,7}$/u.test(reading)) return "";
  const choices = names.filter(name => {
    const ending = endings.get(name.at(-1));
    return ending?.length >= 2 && reading.endsWith(ending) && reading.length - ending.length >= 2;
  });
  return choices.length === 1 ? "可能是人名「" + choices[0] + "」，请回听确认" : "";
}

function languageWindows(segments) {
  const selected = [];
  for (const [i, segment] of segments.entries()) {
    if (segment.end - segment.start > 3.2 || !/^(?:[\p{Script=Han}]{2,7}|[ァ-ヴー]{3,9})[。！？?]?$/u.test(segment.text)) continue;
    const neighbors = segments.slice(Math.max(0,i-3), i+4).filter(other =>
      other !== segment && other.end >= segment.start-9 && other.start <= segment.end+9);
    if (neighbors.some(row => /(?:中国(?:人|語|の方)|台湾(?:人|の方)|中文|北京語|上海語|広東語)/u.test(row.text))) {
      selected.push(i);
      if (selected.length === 12) break;
    }
  }
  return selected;
}

function confirmedMandarin(original, first, second) {
  const clean = text => String(text || "").replace(/[\p{P}\s]/gu,"");
  const a = clean(first);
  if (!a || a !== clean(second) || a === clean(original) || !/^[\p{Script=Han}]{2,10}$/u.test(a)) return "";
  if (!/(?:[你您]|[吗呢吧么了]$|谢谢|对不起|不是|什么|请问|我[是说想])/u.test(a)) return "";
  return /[吗呢么]$/u.test(a) ? a+"？" : a;
}

// Preserve the ASR word times. Add display time only inside unoccupied
// gaps, never across another subtitle or past the end of the recording.
function padBriefCues(rows, duration) {
  let count = 0;
  for (const [i,row] of rows.entries()) {
    if (row.end - row.start >= 0.45) continue;
    const before = row.start, after = row.end;
    const limit = Math.min(duration || after, rows[i+1]?.start ?? Infinity);
    row.end = Math.max(after, Math.min(limit, +(row.start+0.7).toFixed(3)));
    row.start = Math.min(before, Math.max(rows[i-1]?.end || 0, before - 0.22, row.end - 0.7));
    row.start = +row.start.toFixed(3);
    if (before !== row.start || after !== row.end) count++;
  }
  return count;
}

function turnBreak(segment) {
  const words = segment.words;
  for (let i=1; i<words.length; i++) {
    const left = words.slice(0,i).map(w=>w.text).join("").trim();
    const right = words.slice(i).map(w=>w.text).join("").trim();
    const gap = words[i].start - words[i-1].end;
    // A vocative followed by an isolated response, or a question repeated
    // verbatim by the speaker answering it. Don't split repeated assent.
    if (gap >= 0.18 && /(?:さん|先生|様|くん|ちゃん|君)[？！?]?$/u.test(left)
        && /^(?:はい|いいえ|なんですか|何ですか)[！？。]?$/u.test(right)) return i;
    if (gap >= -0.01 && /^[\p{Script=Han}ァ-ヴー]{1,8}$/u.test(left)
        && right.replace(/^(はい|ええ)[、,。]?/u,"") !== right
        && right.replace(/^(はい|ええ)[、,。]?/u,"").startsWith(left)) return i;
  }
  return -1;
}

function refineDialogue(result, duration, log) {
  const original = result.segments;
  if (result.language === "ja") {
    const names = [...new Set(original.flatMap(row =>
      Array.from(row.text.matchAll(/([\p{Script=Han}々]{2,3})(?:さん|先生|くん|様|ちゃん)/gu),m=>m[1])))];
    const rows = [];
    for (const segment of original) {
      const cut = turnBreak(segment);
      if (cut > 0) {
        const left = segment.words.slice(0,cut), right = segment.words.slice(cut);
        for (const words of [left,right]) rows.push({
          start:words[0].start, end:words.at(-1).end, words, text:words.map(w=>w.text).join("").trim(),
          sourceReview:"疑似问答换人，已按词时间拆分，请核对"
        });
      } else {
        const hint = nameHint(segment,names);
        if (hint) segment.sourceReview = hint;
        if (/^(?:僕|私|俺|あたし)じゃ(?:[^なあっ]|あ[^り]).{3,}(?:あなた|お前|君)/u.test(segment.text) ||
            /(?:優先|禁止|必要|注意|ください)[\p{Script=Han}]{2,4}人です/u.test(segment.text))
          segment.sourceReview = "疑似两人接话，请核对识别文字和说话人边界";
        rows.push(segment);
      }
    }
    result.segments = rows;
    if (rows.length > original.length) log?.("问答断句：按词时间拆出 " + (rows.length-original.length) + " 条短答。");
  }
  const padded = padBriefCues(result.segments, duration);
  if (padded) log?.("短字幕：在相邻空隙内延长 " + padded + " 条显示时间。");
  const words = [];
  for (const [i, row] of result.segments.entries()) {
    row.id = i+1;
    row.wordStart = words.length;
    words.push(...row.words);
    row.wordEnd = words.length;
  }
  result.words = words;
  const count = result.segments.filter(r => r.sourceReview).length;
  if (count) log?.("识别后检查：" + count + " 条人名或对话边界待复核。");
}

module.exports = { languageWindows, confirmedMandarin, refineDialogue, padBriefCues };
