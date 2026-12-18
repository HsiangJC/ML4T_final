# ML4T 期末專題：台股前 300 大的波動狀態與 ML 排序策略

依《ML4T Final Report Guide 期末報告指南》整理。**Holdout（2024-01-01 之後）尚未執行**，所有數字都是驗證期 2019–2023 的 walk-forward 結果。

## 主要結果（驗證期 2019–2023，淨值）

| 策略 | 淨 Sharpe [95% CI] | MDD |
|---|---|---|
| 1B+ ML 主模型（Ridge，K=20） | 1.52 [0.59, 2.45] | −14.7% |
| 1A 非 ML 基準（波動狀態規則，K=20） | 1.41 [0.47, 2.35] | −15.9% |
| 被動等權前 300 大（季調整） | 1.07 [0.13, 2.00] | −31.7% |
| 台股報酬指數 Y9997（不扣成本） | 1.07 [0.17, 1.98] | −28.6% |

ML 相對非 ML 的增益在驗證期不顯著；全專案試驗數 N=117 已用於 Deflated Sharpe。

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
