"""Headline matching and calendar-day rollups shared by refresh and offline replay."""
import csv
import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


TAIPEI = timezone(timedelta(hours=8))
WINDOWS = (1, 3, 5, 10, 30, 60)

# Two-character names such as 世界, 數字 and 三星 are often unrelated words.
# Only allow reviewed short forms without an explicit ticker.
SHORT_NAMES = set("""
鴻海 聯電 友達 群創 欣興 廣達 技嘉 華碩 景碩 群聯 台玻 旺宏 華通 台塑 緯創
信驊 智邦 穩懋 南電 富喬 中鋼 元太 台燿 仁寶 威剛 聯茂 奇鋐 研華 萬海
台泥 亞泥 台化 南紡 東元 瑞昱 鈊象 緯穎 光寶 華航 廣明 宏碁 微星
國巨 威盛 台肥 智原 華擎 威鋒 中磊 台耀 華城 康霈 祥碩
""".split())
AMBIGUOUS = {"台灣大", "大台北", "創業家"}
TICKER = re.compile(r"(?:[（(](\d{4,6})[）)]|(?<!\d)(\d{4,6})\.TW(?:O)?(?![A-Za-z0-9]))", re.I)


def timestamp(row):
    value = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def day_of(row):
    return timestamp(row).astimezone(TAIPEI).date()


class Matcher:
    def __init__(self, names, custom=None):
        self.names = names
        entries = defaultdict(set)
        for code, raw in names.items():
            name = raw.replace("臺", "台")
            if name in AMBIGUOUS or (len(name) < 3 and name not in SHORT_NAMES):
                continue
            entries[name].add(code)
            stem = name.rstrip("*")
            if stem != name and (len(stem) >= 3 or stem in SHORT_NAMES):
                entries[stem].add(code)
        if names.get("2330") in {"台積電", "臺積電"}:
            entries["TSMC"].add("2330")
        self.mapping = {name: codes for name, codes in entries.items() if len(codes) == 1}
        self.mapping.update({a: set(v) for a, v in (custom or {}).items() if a and v})
        aliases = sorted(self.mapping, key=lambda a: (-len(a), a))
        patterns = [r"(?<![a-zA-Z])TSMC(?![a-zA-Z])" if name == "TSMC" else re.escape(name)
                    for name in aliases]
        self.pattern = re.compile("|".join(patterns) or r"(?!)")

    def find(self, sentence):
        result = {}
        text = sentence.replace("臺", "台")
        for match in self.pattern.finditer(text):
            alias = match.group()
            result[alias] = self.mapping[alias]
        for match in TICKER.finditer(text):
            code = match.group(1) or match.group(2)
            if code in self.names and not any(code in codes for codes in result.values()):
                result[match.group()] = {code}
        return result


def index_day(records, end):
    first = end - timedelta(days=max(WINDOWS) - 1)
    result = defaultdict(list)
    for row in records:
        day = day_of(row)
        if first <= day <= end:
            result[day].append(row)
    return result


def publish(directory: Path, records, names):
    """One vote per news ID and code, including mentions with no sentiment words."""
    end = max(day_of(row) for row in records)
    days = index_day(records, end)
    # A missing score must not inflate the number of zero-score mentions.
    # Reject incomplete inputs before touching any of the six CSV files.
    for rows in days.values():
        for row in rows:
            for code in row["codes"]:
                value = (row.get("per_company") or {}).get(code)
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Missing or invalid score for {code} at {row['ts']}")
    as_of = end.isoformat()
    latest = max(timestamp(r) for r in days[end])
    through = latest.astimezone(TAIPEI).isoformat()
    doc = ["# 台股新聞標題統計", "", f"最新收錄時間（台灣） {through}",
           "", "依記錄時間計算台灣日曆日，末日可能未收齊。分數是標題分數總和，"
           "提及包含零分新聞。同分時依提及數、代號排序。正、負、零欄分別是該公司各類分數的新聞則數。非投資建議。", ""]
    for window in WINDOWS:
        start = end - timedelta(days=window - 1)
        totals = defaultdict(float)
        hits = defaultdict(int)
        signs = defaultdict(lambda: [0, 0, 0])
        covered = 0
        for day, rows in days.items():
            if day < start:
                continue
            covered += 1
            for row in rows:
                for code in set(row["codes"]):
                    hits[code] += 1
                    value = row["per_company"][code]
                    totals[code] += value
                    if value > 0:
                        signs[code][0] += 1
                    elif value < 0:
                        signs[code][1] += 1
                    else:
                        signs[code][2] += 1
        codes = sorted(hits, key=lambda c: (-round(totals[c], 4), -hits[c], c))
        filename = f"leaderboard_{window}d.csv"
        section = len(doc)
        if codes:
            if all(signs[c][2] == hits[c] for c in codes):
                doc.extend(["本期逐則分數全數為零。名次僅依提及數、代號排列。", ""])
            doc.extend(["| 排名 | 代碼 | 簡稱 | 分數 | 提及 | 正 | 負 | 零 |",
                        "|---:|---:|---|---:|---:|---:|---:|---:|"])
        else:
            doc.append("期間內沒有可辨識的公司。")
        with (directory / filename).open("w", newline="", encoding="utf-8-sig") as target:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(["rank", "code", "score", "hits", "name", "start", "as_of",
                             "last_article_tw", "days_with_news", "positive_hits", "negative_hits", "zero_hits"])
            for i, code in enumerate(codes, 1):
                score = round(totals[code], 4)
                name = names.get(code, "")
                writer.writerow([i, code, score, hits[code], name, start, as_of, through, covered, *signs[code]])
                if i <= 15:
                    pos, neg, zero = signs[code]
                    doc.append(f"| {i} | {code} | {name} | {score:g} | {hits[code]} | {pos} | {neg} | {zero} |")
        # Version links by content because a static host may cache CSVs longer than JSON.
        version = hashlib.sha256((directory / filename).read_bytes()).hexdigest()[:12]
        doc[section:section] = [f"## {window} 天", "", f"{start} 至 {end}，有新聞的日期共 {covered} 天。"
                                f"[下載全部 {len(codes)} 家]({filename}?v={version})", ""]
        doc.append("")
    (directory / "leaderboards.md").write_text("\n".join(doc), encoding="utf-8")
    return end
