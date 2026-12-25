"use strict";

// A user may explicitly link different spellings. Similar looking ASR
// results alone are not sufficient evidence to merge two people's names.
function glossaryEntries(glossary) {
  const entries = new Map();
  for (const line of String(glossary || "").split(/\r?\n/).slice(0, 200)) {
    const match = line.trim().match(/^(.+?)\s*(?:→|->|=|：|:)\s*(.+)$/);
    if (!match) continue;
    for (const alias of match[1].split(/[|｜]/)) {
      const source = alias.trim();
      if (source && !entries.has(source)) entries.set(source, match[2].trim());
    }
  }
  return [...entries].map(([source, target]) => ({ source, target }));
}

function termOccurs(source, text) {
  if (!text.includes(source)) return false;
  if (!/^[A-Za-z0-9]/.test(source) && !/[A-Za-z0-9]$/.test(source)) return true;
  for (let i = text.indexOf(source); i >= 0; i = text.indexOf(source, i + source.length)) {
    if (!/[a-z0-9]/i.test(text[i - 1] || "") && !/[a-z0-9]/i.test(text[i + source.length] || "")) return true;
  }
  return false;
}

function localNameCandidates(text) {
  const names = new Set();
  for (const match of text.matchAll(/([\p{Script=Han}々]{2,4}|[ァ-ヴー]{2,12})(?:先生|さん|くん|君|さま|様|氏|ちゃん)/gu)) {
    if (!/^(?:皆|奥|母|父|兄|姉|客|医者|店員|弁護士|社長|部長|警察|疲れ|世話|子供|学生|患者|運転手|主人|近所|本人|監督)$/.test(match[1])) names.add(match[1]);
  }
  for (const match of text.matchAll(/\b(?:Dr|Ms|Mrs|Mr|Prof)\.?\s+([A-Z][a-zA-Z'-]{1,24})\b/g)) names.add(match[1]);
  for (const match of text.matchAll(/[\p{Script=Han}々ァ-ヴー]{2,12}(?:事務所|研究所|大学|病院|学園|財団|委員会|株式会社)/gu)) names.add(match[0]);
  return [...names].map(source => ({ source, count: text.split(source).length - 1 }))
    .filter(item => item.count >= 2)
    .sort((a, b) => b.count - a.count)
    .slice(0, 40).map(item => item.source);
}

function usableName(source, value, targetLanguage) {
  if (typeof value !== "string") return false;
  const text = value.trim();
  if (!text || text.length > Math.max(20, source.length * 4) ||
      !/^[\p{L}\p{M}\p{N}·・.\- '’]+$/u.test(text)) return false;
  if (/^zh/i.test(targetLanguage) && /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text)) return false;
  if (/^zh/i.test(targetLanguage) && /^\p{Script=Han}+$/u.test(source) &&
      (!/^\p{Script=Han}+$/u.test(text) || text.length !== source.length)) return false;
  return true;
}

function translationIssue(source, translated, language, terms = []) {
  const text = String(translated || "").trim();
  if (!/[\p{L}\p{N}]/u.test(source)) return "";
  if (!/[\p{L}\p{N}]/u.test(text)) return "疑似漏译";
  if (/^#\s*(?:任务目标|数据输入|严格约束)|\|\|\||\{\s*"\d+"\s*[:：]|^(?:以下是翻译|译文如下)/mu.test(text) ||
      text.length > Math.max(64, source.length * 6)) return "格式或长度异常";
  const applicable = terms.filter(t => termOccurs(t.source, source));
  if (applicable.some(t => !text.toLowerCase().includes(t.target.toLowerCase()) &&
      !applicable.some(other => other.source.includes(t.source) && text.includes(other.target)))) return "译名或术语不一致";
  const plain = applicable.reduce((s, term) => s.replaceAll(term.target, ""), text);
  if (/^zh/i.test(language)) {
    if (/[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(plain)) return "疑似残留原文";
    if (/(?:先生|女士|小姐|老师)[/／](?:先生|女士|小姐|老师)/u.test(plain)) return "称谓有多个备选";
  }
  if (/^(?:en|fr|de|es|it|pt)\b/i.test(language) && /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2}/u.test(plain)) return "疑似残留原文";
  if (/^zh/i.test(language) && /[a-z]/.test(plain)) {
    const phrase = plain.match(/\b[a-z']+(?:\s+[a-z']+){2,}\b/i)?.[0];
    if (phrase && source.toLowerCase().includes(phrase.toLowerCase())) return "疑似未翻译";
  }
  if (source.replace(/[^\p{L}]/gu, "").length >= 18 && text.replace(/[^\p{L}\p{N}]/gu, "").length <= 1) return "疑似漏译";
  return "";
}

const personIssues = {
  third: "可能误将当事人译为说话者，请保留第三人称",
  passive: "可能给被动句擅加了第一人称",
  listener: "人称与前文可能不一致，请延续对听话人的描述"
};

// Only question an implied first person when there is positive contrary
// evidence. Japanese routinely omits the subject of a first-person verb.
function dialogueIssue(source, translated, language, previous) {
  const text = String(translated || "").trim();
  const compact = s => String(s || "").replace(/[\p{P}\s]/gu, "");
  const last = previous.at(-1);
  if (last && compact(text).length >= 10 && compact(text) === compact(last.translatedText) &&
      compact(source) !== compact(last.sourceText) && Math.min(source.length, last.sourceText.length) >= 8) {
    return "与不同原文的上一条译文重复";
  }
  if (!/^zh/i.test(language) || !/[\u3041-\u3096]/u.test(source) || !/我|咱/.test(text) ||
      /私|僕|俺|我|わたし|あたし|おれ|ぼく|自分|われわれ|弊社|当社|こっち/u.test(source)) return "";
  if (/本人(?:だって|でさえ|すら|も|が|は)/.test(source)) return personIssues.third;
  if (/我的/.test(text) && /(?:され|られ)る/.test(source)) return personIssues.passive;
  if (previous.some(s => /[你您]/.test(s.translatedText) && /(?:でしょ(?:う)?|だろ(?:う)?|よね)[?？。]?$/.test(s.sourceText)) &&
      /我(?:的|想|喜欢|希望|打算|准备|要|爱)|咱们/.test(text)) return personIssues.listener;
  return "";
}

module.exports = { glossaryEntries, termOccurs, localNameCandidates, usableName, translationIssue, dialogueIssue, personIssues };
