# ML4T 期末專題：台股前 300 大的波動狀態與 ML 排序策略

依《ML4T Final Report Guide 期末報告指南》整理。驗證期 2019–2023 為逐年 walk-forward；**Holdout 2024-01-01 至 2026-11-26 已於 2026-12-18 執行一次**（模型固定，設定凍結於 commit `3f73f17`）。

## 主要結果（淨 Sharpe）

| 策略 | 驗證期 2019–2023 | Holdout 2024–2026/11 |
|---|---|---|
| 1B+ ML 主模型（Ridge，K=20） | 1.52 [0.59, 2.45] | −0.27 [−1.41, 0.88] |
| 1A 非 ML 基準（波動狀態規則，K=20） | 1.41 [0.47, 2.35] | −0.38 [−1.52, 0.77] |
| 被動等權前 300 大（季調整） | 1.07 [0.13, 2.00] | 0.38 [−0.81, 1.57] |
| 台股報酬指數 Y9997（不扣成本） | 1.07 [0.17, 1.98] | 1.28 [0.08, 2.48] |

診斷：**flips sign**。策略在 holdout 三年都虧損；1B+ 的分數在 holdout 的月均 rank IC 為 0.130 [0.032, 0.228]，但 1A 的候選股整體不賺錢，成本又吃掉剩下的毛利。詳見 `reports/v10/期末報告_v10_驗證期.md` 第 7 節。

## 資料夾

- `setup.yaml`：事前登記的實驗設定（選股池、成本、模型、holdout 規則）
- `research_log.md`：研究紀錄，依時間列出每個影響結果的決定
- `code/holdout_run.py`：holdout 程式，只能執行一次；`setup.yaml` 的 `holdout.model_update` 定案前會拒絕執行

- `strategy_md/`：策略文件 v01–v10（依撰寫順序，v10 = 改良版）
- `reports/`：依指南格式產生的各版報告（`vN/期末報告_vN_驗證期.md`、圖、表）、`總覽.md`、全專案 trial ledger 與 DSR
- `code/`：程式。`01_prepare.py` 讀資料並在讀檔當下捨棄 2024 以後；`fix_adj.py` 修補 TEJ 還原因子缺漏；`core.py` 回測引擎；`run_v1.py`…`run_v10.py` 各版實驗；`gen_md.py` 產生報告
- `results/`：程式輸出（csv、圖、凍結模型參數 `v10/frozen_model_1Bplus.json`）

## 重現方式

TEJ 資料為學校授權，不放在 repo。請自行從 TEJ 下載後放到 `data/`：

- `data/300檔開高低收/raw_daily_part*.csv`：未調整股價(日)，含市值、市場別
- `data/300檔開高低收/adj_daily_part*.csv`：調整股價(日)-除權息調整
- `data/300檔籌碼面/institutional_daily.csv`、`margin_daily.csv`、`daytrade_daily_all.csv`
- 台股報酬指數 Y9997：調整股價(日)，代碼 Y9997

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib pyarrow
cd code
python 01_prepare.py      # 產生 cache/，2024 以後在讀檔時丟棄
python run_v10.py         # 主報告版本
python gen_md.py ../reports
```

## 已知資料問題

TEJ 調整股價在 2018/11/30–12/27 對 15 檔股票的還原因子短暫變成 1.0（2026-12-18 重新下載仍相同）。`fix_adj.py` 以前後一致的因子乘回，修補紀錄在 `results/adj_fix_log.csv`。
