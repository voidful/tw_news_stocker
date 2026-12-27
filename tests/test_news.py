import csv
import hashlib
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import feedparser
import requests

from scripts.company_sources import load_symbols, read_symbols
from scripts.fetch_and_rank import entry_time, fetch_rows, score_headline
from scripts.rankings import Matcher, day_of, publish


class TestNews(unittest.TestCase):
    names = {"2330": "台積電", "2454": "聯發科", "1459": "聯發", "2317": "鴻海",
             "5007": "三星", "2327": "國巨*"}
    words = {"pos": ["成長"], "neg": ["下修"]}

    def row(self, title, ts="2026-12-25T16:10:00Z"):
        row = {"title": title, "ts": ts}
        score_headline(row, Matcher(self.names), self.words)
        return row

    def test_neutral_mentions_and_publisher(self):
        self.assertEqual(self.row("臺積電與聯發科 - 鴻海")["per_company"], {"2330": 0, "2454": 0})
        self.assertEqual(self.row("三星手機售價2330元")["codes"], [])
        self.assertEqual(self.row("國巨法說會")["codes"], ["2327"])

    def test_codes_and_names_do_not_double_count(self):
        self.assertEqual(self.row("台積電（2330）成長")["per_company"], {"2330": 1})
        self.assertEqual(self.row("2330.TW成長")["per_company"], {"2330": 1})
        self.assertEqual(self.row("TSMC成長")["codes"], ["2330"])
        self.assertEqual(self.row("NOTSMC 成長")["codes"], [])

    def test_independent_scores(self):
        row = self.row("台積電成長。鴻海下修")
        self.assertEqual(row["sent_score"], 0)
        self.assertEqual(row["per_company"], {"2330": 1, "2317": -1})

    def test_feed_time_and_taiwan_midnight(self):
        entry = feedparser.parse(b"<rss><channel><item><pubDate>Fri, 25 Dec 2026 16:10:00 GMT</pubDate>"
                                 b"</item></channel></rss>").entries[0]
        self.assertEqual(entry_time(entry).isoformat(), "2026-12-25T16:10:00+00:00")
        self.assertEqual(day_of({"ts": "2026-12-25T15:59:59Z"}), date(2026, 12, 25))
        self.assertEqual(day_of(self.row("台積電")), date(2026, 12, 26))

    def test_failed_refresh_retains_company_snapshot(self):
        csv_data = "公司代號,公司簡稱,出表日期\n910322,康師傅-DR,1151226\n"
        self.assertEqual(read_symbols(csv_data.encode("utf-8-sig"))[1], {"910322": "康師傅-DR"})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "companies.json"
            snapshot = {"names": self.names, "dates": {"listed": "1151226"}}
            path.write_text(json.dumps(snapshot))
            with patch("scripts.company_sources.requests.get", side_effect=requests.Timeout):
                self.assertEqual(load_symbols(path, refresh=True), snapshot)
            self.assertEqual(json.loads(path.read_text()), snapshot)

    def test_rollups(self):
        rows = [self.row("台積電成長。鴻海下修"), self.row("台積電"),
                self.row("鴻海成長", "2026-12-25T15:59:59Z")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish(root, rows, self.names)
            for window in (1, 3, 5, 10, 30, 60):
                file = root / f"leaderboard_{window}d.csv"
                version = hashlib.sha256(file.read_bytes()).hexdigest()[:12]
                self.assertIn(file.name + "?v=" + version, (root / "leaderboards.md").read_text(encoding="utf-8"))
                with file.open(encoding="utf-8-sig") as f:
                    first, second = list(csv.DictReader(f))
                self.assertEqual(first["as_of"], "2026-12-26")
                self.assertEqual((first["code"], first["hits"]), ("2330", "2"))
                self.assertEqual(float(second["score"]), -1 if window == 1 else 0)

    def test_cancelled_scores_and_zero_mentions(self):
        rows = [self.row("台積電成長"), self.row("台積電下修"), self.row("台積電")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish(root, rows, self.names)
            path = root / "leaderboard_1d.csv"
            with path.open(encoding="utf-8-sig") as f:
                item = next(csv.DictReader(f))
            self.assertEqual(float(item["score"]), 0.0)
            self.assertEqual([item[k] for k in ("positive_hits", "negative_hits", "zero_hits")], ["1"] * 3)
            self.assertNotIn("全數為零", (root / "leaderboards.md").read_text(encoding="utf-8"))
            publish(root, rows[-1:], self.names)
            self.assertIn("全數為零", (root / "leaderboards.md").read_text(encoding="utf-8"))
            prior = path.read_bytes()
            rows[-1]["per_company"].clear()
            with self.assertRaisesRegex(ValueError, "2330"):
                publish(root, rows, self.names)
            self.assertEqual(path.read_bytes(), prior)

    def test_duplicate_rss_and_source(self):
        item = ("<item><title>台積電</title><link>https://example.org/a</link>"
                '<source url="https://publisher.example/">報社</source></item>')
        xml = f"<rss><channel>{item}{item}</channel></rss>"
        with patch("scripts.fetch_and_rank.requests.get") as http:
            http.return_value.content = xml.encode()
            rows = list(fetch_rows(["https://example.org"], set()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source_host"], "publisher.example")
