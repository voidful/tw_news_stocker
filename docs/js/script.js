"use strict";

const $ = id => document.getElementById(id);
const dayMs = 86400000;
const watchKey = "twnews_watchlist";
const watch = new Set();
try {
  const saved = JSON.parse(localStorage.getItem(watchKey));
  if (Array.isArray(saved)) saved.forEach(code => watch.add(String(code)));
} catch { /* The watchlist also works in memory. */ }

function node(tag, text = "", css = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (css) item.className = css;
  return item;
}

function button(text, action, css = "secondary") {
  const element = node("button", text, css);
  element.onclick = action;
  return element;
}

function taipei(ts) {
  return new Date(Date.parse(ts) + 8 * 3600000).toISOString().slice(0, 16).replace("T", " ");
}

function shift(day, delta) {
  return new Date(Date.parse(day + "T00:00Z") + delta * dayMs).toISOString().slice(0, 10);
}

function publisherBasis(item) {
  if (item.publisher) return "rss";
  if ((item.title || "").includes(" - ")) return "title_suffix";
  return item.source_host ? "host" : "unknown";
}

function publisher(item) {
  switch (publisherBasis(item)) {
    case "rss": return item.publisher;
    case "title_suffix": return item.title.slice(item.title.lastIndexOf(" - ") + 3);
    case "host": return item.source_host;
    default: return "來源未標示";
  }
}

function safeLink(link) {
  try {
    const url = new URL(link);
    return ["http:", "https:"].includes(url.protocol) ? url.href : "";
  } catch { return ""; }
}

async function readJson(path) {
  const response = await fetch("./data/" + path, {cache: "no-cache"});
  if (!response.ok) throw new Error(path);
  return response.json();
}

const cache = new Map();
function loadDay(day) {
  if (!cache.has(day)) {
    cache.set(day, readJson("news/" + day + ".json").then(rows => {
      if (!Array.isArray(rows)) throw new Error(day);
      return rows;
    }).catch(error => {
      cache.delete(day);
      throw error;
    }));
  }
  return cache.get(day);
}

let dates = [], names = {}, weights = {}, news = [], current = [], latestDay = "";
let generation = 0, visible = 0;

function notice(text) {
  $("warning").textContent = text;
  $("warning").hidden = !text;
}

function score(row, code) {
  const value = row.per_company?.[code];
  if (!Number.isFinite(value)) return null;
  const mode = $("trustMask").value;
  const side = value < 0 ? "neg" : "pos";
  const weight = weights[row.source_host];
  const factor = Number(typeof weight === "number" ? weight : weight?.[side] ?? 1);
  return mode === "both" || mode === side ? value * factor : value;
}

function format(value) {
  return (value > 0 ? "+" : "") + value.toFixed(2);
}

function codesFor(item, query) {
  let codes = (item.codes || []).map(String);
  if ($("wlOnly").checked) codes = codes.filter(code => watch.has(code));
  if (!query) return codes;
  if (/^\d{4,6}$/.test(query)) return codes.filter(code => code === query);
  const selected = codes.filter(code => code.includes(query) ||
    normalize(names[code] || "").includes(query));
  if (selected.length) return selected;
  return normalize(item.title || "").includes(query) ? codes : [];
}

function normalize(s) {
  return s.trim().toLowerCase().replaceAll("臺", "台");
}

function article(item, codes) {
  const div = node("article", "", "entry");
  const meta = node("div", "", "meta");
  const basis = publisherBasis(item);
  const label = {rss: "RSS", title_suffix: "標題尾綴", host: "收錄主機", unknown: ""}[basis];
  const host = item.source_host;
  const domain = host && host !== "news.google.com" && host !== publisher(item) ? " · " + host : "";
  meta.append(node("span", publisher(item) + (label ? "（" + label + "）" : "") + domain),
    node("time", taipei(item.ts)));
  div.append(meta);
  const link = safeLink(item.link);
  if (link && new URL(link).hostname === "news.google.com") {
    meta.append(node("span", "經 Google 新聞轉址"));
  }
  const title = node(link ? "a" : "span", item.title || "（無標題）");
  if (link) {
    title.href = link;
    title.target = "_blank";
    title.rel = "noopener noreferrer";
  }
  div.append(title);
  const tags = node("div", "", "meta");
  for (const code of codes) {
    const value = score(item, code);
    const label = [code, names[code], value === null ? "未計分" : format(value)].filter(Boolean).join(" ");
    tags.append(button(label, () => { $("q").value = code; render(); }, "secondary tag"));
  }
  if (codes.length) div.append(tags);
  return div;
}

function chart(code, rows) {
  const days = +$("range").value;
  if (days < 2) return null;
  const totals = new Map();
  for (const item of rows) {
    const day = taipei(item.ts).slice(0, 10);
    totals.set(day, (totals.get(day) || 0) + score(item, code));
  }
  const series = Array.from({length: days}, (_, i) =>
    totals.get(shift($("endDate").value, i - days + 1)) || 0);
  const peak = Math.max(1, ...series.map(Math.abs));
  const canvas = node("canvas");
  canvas.width = 88;
  canvas.height = 26;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "每日標題分數 " + series.map(format).join("、"));
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  series.forEach((v, i) => ctx.lineTo(1 + i * 86 / (days - 1), 13 - v * 11 / peak));
  ctx.stroke();
  return canvas;
}

function rankRow({code, total, rows, positive, negative}) {
  const li = node("li");
  const header = node("div", "", "row");
  const sign = total === 0 ? "" : total > 0 ? "positive" : "negative";
  header.append(node("strong", code + " " + (names[code] || "")),
    node("span", format(total), "score " + sign));
  const graph = chart(code, rows);
  if (graph) header.append(graph);
  const tracked = watch.has(code);
  const star = button(tracked ? "★ 取消" : "☆ 追蹤", () => {
    if (tracked) watch.delete(code);
    else watch.add(code);
    render();
    try { localStorage.setItem(watchKey, JSON.stringify([...watch])); }
    catch { notice("此瀏覽器僅能在本頁暫存觀察名單。"); }
  });
  star.setAttribute("aria-label", star.textContent + " " + code);
  star.setAttribute("aria-pressed", String(tracked));
  const list = node("div");
  list.hidden = true;
  const k = Math.min(rows.length, 50, Math.max(1, Math.floor(+$("perStockN").value || 5)));
  const expand = button("看 " + k + " 則", () => {
    if (list.hidden) list.replaceChildren(...rows.slice(0, k).map(item => article(item, [code])));
    list.hidden = !list.hidden;
    expand.textContent = list.hidden ? "看 " + k + " 則" : "收合";
    expand.setAttribute("aria-expanded", String(!list.hidden));
  });
  expand.setAttribute("aria-expanded", "false");
  header.append(star, expand);
  const zero = rows.length - positive - negative;
  const counts = "共 " + rows.length + " 則　正分 " + positive + " · 負分 " + negative + " · 零分 " + zero;
  li.append(header, node("p", counts, "note"), list);
  return li;
}

function showMore() {
  const batch = current.slice(visible, visible + 40);
  for (const {item, codes} of batch) $("news").append(article(item, codes));
  visible += batch.length;
  $("more").hidden = visible >= current.length;
  $("more").textContent = "顯示更多（已顯示 " + visible + " / " + current.length + "）";
}

function render() {
  if (!latestDay || !$("endDate").value || !$("endDate").validity.valid) return;
  const query = normalize($("q").value);
  const k = $("srcFreq").value;
  const counts = new Map();
  news.forEach(item => counts.set(publisher(item), (counts.get(publisher(item)) || 0) + 1));
  const allowed = new Set([...counts].sort((a, b) => b[1] - a[1])
    .slice(0, k === "top5" ? 5 : 10).map(pair => pair[0]));
  const groups = new Map();
  const mentioned = new Set();
  current = [];
  for (const item of news) {
    if (k !== "all" && !allowed.has(publisher(item))) continue;
    const codes = codesFor(item, query);
    if (!codes.length && ($("wlOnly").checked || /^\d{4,6}$/.test(query) ||
        (query && !normalize(item.title || "").includes(query)))) continue;
    current.push({item, codes});
    for (const code of codes) {
      mentioned.add(code);
      const value = score(item, code);
      if (value === null) continue;
      if (!groups.has(code)) groups.set(code, {code, total: 0, rows: [], positive: 0, negative: 0});
      const group = groups.get(code);
      group.total += value;
      if (value > 0) group.positive++;
      if (value < 0) group.negative++;
      group.rows.push(item);
    }
  }
  const rows = [...groups.values()];
  rows.forEach(r => { r.total = Math.round(r.total * 10000) / 10000; });
  const byVolume = (a, b) => b.rows.length - a.rows.length || a.code.localeCompare(b.code);
  for (const [id, sign] of [["toppos", 1], ["topneg", -1]]) {
    const list = rows.filter(r => r.total * sign > 0)
      .sort((a, b) => sign * (b.total - a.total) || byVolume(a, b)).slice(0, 15);
    $(id).replaceChildren(...list.map(rankRow));
    if (!list.length) $(id).append(node("li", "此篩選下沒有符合的公司", "empty"));
  }
  document.querySelector("#rankings .grid").hidden = !rows.some(r => r.total !== 0);
  const zeros = rows.filter(r => r.total === 0).sort(byVolume);
  $("zeros").replaceChildren(...zeros.map(rankRow));
  $("zeroCount").textContent = zeros.length + " 家";
  $("neutral").hidden = !zeros.length;
  $("neutral").open = zeros.length > 0 && zeros.length <= 3;
  $("rankings").hidden = !groups.size;
  const end = $("endDate").value;
  $("asof").textContent = shift(end, 1 - +$("range").value) + " 至 " + end +
    "　符合條件新聞 " + current.length + " 則，涉及 " + mentioned.size + " 家公司";
  $("news").replaceChildren();
  $("btnExport").disabled = !current.length;
  visible = 0;
  showMore();
  if (!current.length) $("news").append(node("p", $("wlOnly").checked && !watch.size
    ? "觀察名單還是空的。取消勾選後，可在公司旁按「追蹤」。"
    : "找不到相符新聞。請試試公司名稱、其他日期或重設篩選。", "empty"));
}

async function loadRange() {
  const request = ++generation;
  const end = $("endDate").value;
  const days = +$("range").value;
  current = [];
  news = [];
  $("btnExport").disabled = true;
  $("retry").hidden = true;
  $("more").hidden = $("rankings").hidden = true;
  $("news").replaceChildren();
  notice("");
  if (!end || !$("endDate").validity.valid) {
    $("asof").textContent = "請選擇收錄範圍內的截止日。";
    return;
  }
  $("asof").textContent = "載入資料中…";
  const start = shift(end, 1 - days);
  const buckets = dates.filter(day => shift(start, -1) <= day && day <= end);
  const parts = await Promise.allSettled(buckets.map(loadDay));
  if (request !== generation) return;
  const failed = parts.filter(part => part.status === "rejected").length;
  news = parts.flatMap(part => part.value || []).filter(row => {
    const date = taipei(row.ts).slice(0, 10);
    return date >= start && date <= end;
  }).sort((a, b) => Date.parse(b.ts) - Date.parse(a.ts));
  const seen = new Set(news.map(row => taipei(row.ts).slice(0, 10)));
  const warnings = [];
  if (failed) warnings.push(failed + " 個日檔載入失敗，畫面與匯出僅含已載入的新聞。");
  if (seen.size < days) warnings.push("期間內有 " + (days - seen.size) + " 天沒有收錄記錄。");
  if (start < shift(latestDay, -59)) warnings.push("日期超出近期 60 天重算範圍，舊新聞可能缺少代號或使用早期規則。");
  $("retry").hidden = !failed;
  notice(warnings.join(" "));
  render();
}

function csvCell(value) {
  let s = String(value);
  if (typeof value === "string" && /^[\s]*[=+@-]/.test(s)) s = "'" + s;
  return '"' + s.replaceAll('"', '""') + '"';
}

function exportCsv() {
  const rows = [["ts", "code", "score", "title", "link", "host", "taipei_time", "publisher", "name",
    "publisher_basis", "link_host"]];
  for (const {item, codes} of current) {
    const link = safeLink(item.link);
    for (const code of codes.length ? codes : [""]) {
      rows.push([item.ts, code, code ? score(item, code) ?? "" : "", item.title, link,
        item.source_host || "", taipei(item.ts), publisher(item), names[code] || "",
        publisherBasis(item), link ? new URL(link).hostname : ""]);
    }
  }
  const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], {type: "text/csv;charset=utf-8"}));
  const a = node("a");
  a.href = url;
  a.download = "tw-news-" + $("endDate").value + "-" + $("range").value + "d.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function main() {
  $("retry").onclick = () => location.reload();
  try {
    const [index, companies, sourceWeights] = await Promise.all([
      readJson("news_index.json"), readJson("company_names.json"),
      readJson("source_weights.json").catch(() => ({}))
    ]);
    dates = index;
    names = companies.names;
    weights = sourceWeights;
    const latest = await loadDay(dates[0]);
    const last = Math.max(...latest.map(item => Date.parse(item.ts)));
    latestDay = taipei(new Date(last).toISOString()).slice(0, 10);
    $("latest").textContent = "最新收錄 " + taipei(new Date(last).toISOString()) + "（台灣時間） ";
    $("latest").append(node("span", Date.now() - last > dayMs ? "距今超過一天" : "末日可能未收齊"));
    $("endDate").max = latestDay;
    $("endDate").min = dates[dates.length - 1];
    $("endDate").value = latestDay;
    if (!Object.keys(weights).length) {
      $("trustMask").disabled = true;
      $("trustMask").options[0].textContent = "未提供權重";
    }
    $("retry").onclick = loadRange;
    $("reset").onclick = () => {
      $("q").value = "";
      $("endDate").value = latestDay;
      $("range").value = "7";
      $("wlOnly").checked = false;
      $("srcFreq").value = "all";
      $("trustMask").value = "off";
      $("perStockN").value = "5";
      loadRange();
    };
    for (const id of ["srcFreq", "trustMask", "wlOnly"]) $(id).onchange = render;
    for (const id of ["q", "perStockN"]) $(id).oninput = render;
    for (const id of ["endDate", "range"]) $(id).onchange = loadRange;
    $("btnExport").onclick = exportCsv;
    $("more").onclick = showMore;
    await loadRange();
  } catch {
    $("asof").textContent = "新聞索引或公司資料載入失敗，請檢查連線再試一次。";
    $("retry").hidden = false;
  }
}

main();
