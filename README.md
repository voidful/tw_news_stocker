# 台股新聞查詢與標題統計

從 [新聞日期索引](docs/data/news_index.json) 和 [最新統計](docs/data/leaderboards.md)
核對收錄時間。網頁可指定截止日、期間、股票代號、公司簡稱或標題關鍵字，也能追蹤公司及匯出篩選結果。分數只用來整理新聞，不能當作報酬預測或投資建議。

[文件](docs) · [相依套件](requirements.txt) · [測試](tests)

## 查一天的新聞

1. 在這份專案的根目錄執行 `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs`，開啟 [本機查詢頁](http://127.0.0.1:8000/)。
2. 將「含截止日」改成「當日」，選擇日期，輸入 `2330`。用代號找已辨識的公司，輸入「台積電」也會搜尋原始標題。
3. 點「跳至新聞」查看報導時間、來源和原連結。沒有命中情緒詞的公司仍可出現在「合計零分」。匯出 CSV 會保留未標代號的新聞，多家公司各有一列。指定代號時只匯出該公司。

網頁按台灣時間（UTC+8）計算日曆日，預設截止日為最後收錄日。最後一天可能未收齊。日檔仍以 **UTC 日期** 分桶，手動查某個台灣日期時請讀前一天和當天的檔案，再換算 `ts`。早期擷取程式可能把 RSS 的 UTC 時間當成本機時間。歷史記錄保留原時間戳，精確的發稿時間請查原報導。

## 專案裡有哪些資料

| 檔案 | 用途 |
| --- | --- |
| [每日新聞](docs/data/news/) | `id`、`ts`、`title`、`link`、`source_host`、命中的 `codes` 和各公司的 `per_company` 分數。舊檔的主機可能是 Google News，網頁用標題後綴輔助顯示媒體名稱。 |
| [公司簡稱](docs/data/company_names.json) | 上市與上櫃代號、簡稱、各市場出表日期與來源。 |
| [期間統計](docs/data/leaderboards.md) | 1、3、5、10、30、60 個日曆日的前 15 名及完整 CSV。確認 `start`、`as_of`、`last_article_tw` 和 `days_with_news` 後再比較。 |
| [每日分數](docs/data/daily_sentiment.json) | 按公司與台灣日期加總。 |

## 怎麼看零分和來源

- 總表的 `positive_hits`、`negative_hits`、`zero_hits` 是每家公司分別得到正分、負分、零分的新聞則數，三者相加等於 `hits`。例如兩則新聞各得 +1 和 −1，合計是零，零分則數也是零。只看總分或排名看不出這項差別。
- 網頁可選擇套用來源權重，則數依畫面分數分類。缺少公司分數的新聞仍會顯示「未計分」，匯出時分數留白。生成總表時若發現缺分，會列出代號與時間並停止更新。
- 匯出新聞的 `publisher_basis` 區分 RSS 提供的媒體名（`rss`）、標題推測（`title_suffix`）、收錄主機（`host`）及未知（`unknown`）。`link_host` 是新聞連結的主機，`host` 是收錄時的主機欄位。舊資料可能兩者都是 `news.google.com`，無法據此證實原始網站。

一則新聞由標題與連結去重，每家公司每則只計一次提及。不同來源轉載同一事件仍可能分開計數。網頁的正負榜分開排序，下載的總表依分數、提及數和代號排序。觀察名單只保存在目前瀏覽器中。

## 本機重算與更新

```sh
python3 -m pip install -r requirements-news.txt
python3 -m unittest discover -s tests
python3 scripts/fetch_and_rank.py --rebuild
```

`--rebuild` 使用專案裡的公司簡稱與新聞標題，更新最近 60 個台灣日曆日的代號與分數、重寫統計檔。它不連線，也不更動新聞的識別碼、原始時間、標題或連結。更舊的日檔可能缺少代號或使用舊規則。請在獨立副本上重算並檢查差異。

- 移除 `--rebuild` 會抓取 RSS 並更新公司表。依序讀取 `RSS_URL`、`config/feeds.json` 和 [rss_sources.txt](config/rss_sources.txt)。兩個市場均取得完整資料才更新快取。來源異常時使用上一份公司表。
- [公司比對規則](scripts/rankings.py) 優先採用較長的簡稱。容易撞到普通詞的兩字簡稱只納入經檢視的部分，也可辨識 `（2330）` 和 `2330.TW`。額外別名可放在 `config/company_alias.json`，例如 `{"自訂別名":["2330"]}`。簡稱仍可能誤配或漏配。
- 預設使用 [標題關鍵字規則](scripts/fetch_and_rank.py)。同子句內距公司名稱起點不超過 12 個字元才加減分，附近有否定提示時降低權重。每篇每家公司上限為正負 6 分。標題不代表全文立場，也沒有人工校正。
- 舊的模型模式可安裝 `requirements.txt` 後另加 `--ml`，會下載模型並對新標題計分。模型分數與規則分數口徑不同。預設每小時執行的工作使用標題規則，產生新提交，遇到分支已更新就停止推送。

公司資料取自臺灣證券交易所 [上市公司基本資料](https://data.gov.tw/dataset/18419)
及證券櫃檯買賣中心 [上櫃公司基本資料](https://data.gov.tw/dataset/25036)，
依政府資料開放授權條款第 1 版整理代號與簡稱。新聞標題及連結來自 RSS，文章內容與權利歸各來源所有。

## 另行研究的工具

`data/news_log.jsonl` 是擷取時才會在本機追加的紀錄，不在版本庫內。
下列工具需要另備歷史紀錄、市價與設定。產物在 `outputs/`，與網頁統計分開。

## 來源權重自動學習 & 半衰期尋優
- `scripts/optimize.py`：半衰期網格（3,5,7,10,14,21,30）+ 來源權重坐標搜尋（0.8/1.0/1.2/1.4）。
- 目標：以 Top-5、隔日持有的 Sharpe 為目標。
- 輸出到 `outputs/optimize_report.md` 並更新 `config/*.json`。

## 風控回測（增強版）
- 參數：`config/risk.json`。
- 支援 **交易成本/滑價**、**多日持有**、**持倉上限**、**最大回撤停交易**。
- 產出 `outputs/backtest_enhanced.csv` 與 `outputs/backtest_enhanced_report.md`。

