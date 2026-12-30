"use strict";

// Local translation models sometimes write a malformed next key, or put
// several independent answers into one value without emitting any key at all.
function damagedField(value, source) {
  const markers = t => Array.from(String(t || "").normalize("NFKC").matchAll(
    /(\d{1,6})\s*["”」』]\s*:\s*["“「『]/gu
  ), m => m[1]);
  const from = markers(source);
  return markers(value).some((key,i) => key !== from[i]);
}

function unexpectedParts(value, sources) {
  const separate = text => String(text).split(/[|｜]\s*[|｜]\s*[|｜]/u);
  if (sources.some(s => separate(s).length > 1)) return false;
  const parts = separate(value);
  return parts.length > sources.length || (parts.length > 1 && /｜|\|\s+\|/u.test(value));
}

// Hy-MT2 can omit the JSON envelope for a single subtitle. Only accept
// a single line of Chinese prose, never a labelled answer or broken key.
function singleChineseReply(content, targetLanguage, source = "") {
  const line = String(content || "").trim();
  if (!/^zh/i.test(targetLanguage) || !/\p{Script=Han}/u.test(line) ||
      /[{}\[\]\r\n|｜#<>]|[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]|["」”』]\s*[,，]?\s*["「“『]/u.test(line) ||
      /(?:\d+["」”』]?|["」”』])\s*[:：]|说话人\s*\d|^(?:以下是|参考下面|译文|翻译|解释|前文|后文|对不起，我无法|抱歉，我无法)/u.test(line)) return "";
  if (!/["“”「」『』]/u.test(source) && /^(?:“[^“”]+”|"[^"]+")$/u.test(line)) return line.slice(1, -1).trim();
  return line;
}

function japaneseContinuation(head, tail, gap) {
  if (gap >= 0 && gap <= 160 && /[\u3040-\u30ff]/u.test(head) &&
      (/(?:って|いて|して|んで|れて|めて|かけて)$/u.test(head) &&
       /^(?:い[るたて]|おり|いただ|いらっしゃ|しま)/u.test(tail) ||
       /[\p{Script=Han}]$/u.test(head) && /^(?:していらっしゃ|しております)/u.test(tail))) return true;
  if (gap < -60 || gap > 280 || head.length < 5 || tail.length < 4 ||
      !/[ぁ-ん]/u.test(head) || !/[ぁ-ん]/u.test(tail) || !/[。！？!?]$/u.test(tail)) return false;
  // Join dependent clauses, not two well-formed turns merely close in time.
  return /(?:のが|のは|ことを|ことが|という|ために|だけで|なければ|けれども|にもかかわらず|ているから|てるから|しているのに|としての|についての|[をにがのへと])$/u.test(head) ||
    /^(?:可能性|ということ|わけでは|ことが|ことを|はずが)/u.test(tail);
}

const compact = t => String(t || "").normalize("NFKC").toLowerCase().replace(/[\p{P}\p{S}\s]/gu, "");
function badChineseBreak(left, right) {
  const pair = left.slice(-1) + right[0];
  return /^(?:律所|律师|律師|事务|事務|务所|務所|道德|礼仪|禮儀|起诉|羁押|心脏|脏病|体力|医院|大学|先生|小姐|博士|警察|被告|工作|公司|法院|考虑|年纪|可能|已经|不能|应该|没有|我们|你们|他们)$/u.test(pair) ||
    (/\d$/u.test(left) && /^[\d%％年月日岁时分秒]/u.test(right));
}

function repeatedQuestion(head,tail) {
  if (!/[?？]$/u.test(head) || !/[?？]$/u.test(tail)) return false;
  const key=compact(tail).replace(/(?:吗|嗎|呢|么|麼)$/u,"");
  return key.length>=3 && key.length<=10 && compact(head).length>=key.length+6 &&
    !/[不没无非]/u.test(key) && compact(head).includes(key);
}

function polishChinese(text) {
  return text.replace(/(\d+\s*[年月天]前)之前/gu,"$1")
    .replace(/可能(?=(?:患有|发生|出現|出现|存在|造成|导致)[\p{Script=Han}]{1,15}的可能性)/gu,"");
}

function echoIssue(row, other) {
  if (!other || other.musicSkipped || other.translationFallback) return "";
  const src = compact(row.sourceText), src2 = compact(other.sourceText);
  const out = compact(row.translatedText), neighbor = compact(other.translatedText);
  if (!src || !src2 || !out || !neighbor || src === src2 || src.includes(src2)) return "";
  if (other.id<row.id && !/[。？！!?]$/u.test(other.sourceText) &&
      /[\u3040-\u30ff]/u.test(row.sourceText) && repeatedQuestion(other.translatedText,row.translatedText))
    return "反问与相邻译文重复";
  // Preserve repeated speech, short interjections, and legitimate shared names.
  if (out === neighbor && out.length >= 8 && !src2.includes(src) && src.length >= 5 && src2.length >= 5)
    return "与相邻条译文完全重复";
  // A model can prepend a pronoun to the copied preceding line.
  const afterPronoun = neighbor.length >= 6 && out.replace(/^(?:我|你|您|他|她)们?/u,"").startsWith(neighbor);
  if (neighbor.length >= 4 && out.length >= neighbor.length + 3 &&
      (out.endsWith(neighbor) || out.startsWith(neighbor) || afterPronoun) &&
      !src.includes(src2.slice(0, 3)) && !src2.includes(src))
    return "译文含有相邻整句";
  if (out.length < 8 || neighbor.length < 7) return "";
  // An acknowledgement can inherit an adjacent sentence even if the number
  // of repetitions differs ("yes yes" vs "yes yes yes, ...").
  const tail = neighbor.replace(/[呀啊哟哦呢啦吧]$/u, "");
  if (src2.includes(src) && src2.length >= src.length + 4 && out.length > src.length + 3 &&
      tail.length > 6 && out.replace(/[呀啊哟哦呢啦吧]$/u, "").endsWith(tail.slice(-6)))
    return "短答疑似带入相邻对白";
  for (let n = Math.min(24, out.length - 1, neighbor.length - 1); n >= 6; n--) {
    if (!(out.endsWith(neighbor.slice(-n)) || out.startsWith(neighbor.slice(0,n)))) continue;
    if (src2.includes(src) && src2.length >= src.length + 4 && out.length > src.length + 3)
      return "短答疑似带入相邻对白";
    if (n >= 9 && !src2.includes(src) && !src.endsWith(src2.slice(-4)) && !src.startsWith(src2.slice(0,4)))
      return "疑似重复相邻译文";
  }
  return "";
}

module.exports = { damagedField, unexpectedParts, singleChineseReply, japaneseContinuation, echoIssue, badChineseBreak, repeatedQuestion, polishChinese };
