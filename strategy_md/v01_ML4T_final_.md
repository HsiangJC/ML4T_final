# ML4T 期末報告：執行清單與實驗架構設計（台股 PIT 前 300 大）

本文件完全對齊《ML4T Final Report Guide》評分標準，結合**台股 2015–2026 每季 PIT 市值前 300 大（還原價、含已下市股票）**資料集，以「**創新高動能＋波動率狀態（$\mu, \sigma$）＋機器學習濾網**」為核心研究主題，提供從開發到交件的完整待辦清單與程式碼架構。

---

## 一、 照著做就能交差的執行清單（Actionable Checklist）

### 階段 1：資料清理與規格定案（對應報告第 1～3 節）
- [ ] **整理期中修改表**：列出相對於期中報告改了什麼、為什麼改（寫進 `research_ledger.csv` 與第 1 節表格）。
- [ ] **建立 `setup.yaml`**：寫死資料範圍、切分日期、標籤定義、手續費與證交稅率。
- [ ] **封印 Holdout 資料**：切分 **驗證期（Validation：2015–2023）** 與 **封印測試期（Holdout：2024–2026）**；在規格凍結前，程式嚴格禁止讀取 2024 年後的資料。
- [ ] **完成 PIT 與資料品質檢查**：確認每季前 300 大名單無未來資料、已下市股票保留至最後交易日、無異常缺值或錯誤價格。

### 階段 2：特徵篩選、模型訓練與記帳（對應報告第 4～5 節，僅限驗證期）
- [ ] **定義標籤（Label）**：確保標籤的買賣價格慣例（例如 $T+1$ 日開盤買入、出場日開盤賣出）與回測引擎完全一致。
- [ ] **特徵工程與 Triage（篩選）**：計算波動率（$\mu, \sigma$）、動能、乖離、量能等特徵；**保留被淘汰的失敗特徵紀錄**（第 4 節必寫）。
- [ ] **建立公平基準階梯（Baseline Ladder）**：在驗證期（Walk-Forward 滾動視窗）跑出三組結果：
  1. 被動基準（Passive Benchmark）：PIT 前 300 大等權重（或市值加權）持有。
  2. 非 ML 基準（Non-ML Baseline）：創 20 日新高 ＋ $\mu, \sigma$ 波動濾網。
  3. ML 主模型（Main Model）：成本敏感隨機森林（或 LightGBM），所有 Scaler 與門檻只在 Training Fold 內擬合。
- [ ] **誠實記錄試驗次數**：每次改參數、換特徵、換模型都在 `research_ledger.csv` 記一筆，累積真實的 `Trial Count` 供後續計算 DSR。

### 階段 3：凍結規格與單次 Holdout 測試（對應報告第 6～7 節）
- [ ] **凍結 `setup.yaml`**：確認不再修改任何特徵、超參數或交易規則，並在 Git 打上版本標籤（例如 `v1.0-freeze`）。
- [ ] **執行一次 Holdout**：一鍵執行 `main.py`，將凍結後的 ML 主模型、Non-ML 基準與被動基準在 2024–2026 **只跑一次**。
- [ ] **產出 5 大必備成果**：
  - [ ] **總表（Headline Table）**：含 Validation / Holdout / Benchmark 三欄，與 IC（Newey-West 95% CI）、Sharpe（95% CI）、MDD、Turnover、Net Sharpe、Break-even cost、Risk overlay。
  - [ ] **DSR 計算**：代入真實試驗次數計算 Deflated Sharpe Ratio。
  - [ ] **5 張必備圖表**：淨值曲線（標記 Holdout 起點）、Rolling IC/Sharpe、Gross vs Net Sharpe（含 Break-even cost）、回檔圖、模型特徵歸因圖（SHAP）。
  - [ ] **誠實診斷**：將結果歸類（`holds` / `decays` / `flips sign` / `never resolves` / `survives only after costs`），說明價值在哪裡流失，並**只提一個**下一步研究方向。

### 階段 4：撰寫報告與交件檢查（Deliverables）
- [ ] **PDF 報告（正文 12–15 頁＋附錄不限）**：確認第 1～7 節**每一節結尾都有寫一段「What could break this?」**。
- [ ] **Git Repo 整理**：確認 `README.md` 寫明如何從根目錄一鍵重建資料與整張 Headline Table。
- [ ] **投影片製作**：最多 12 頁，配合 10 分鐘口頭報告＋5 分鐘 Q&A。

---

## 二、 實驗規格設計（`setup.yaml` 核心內容）

### 1. 研究假說（2 句話機制說明）
> 在台股 PIT 市值前 300 大個股中，創 20 日新高的標的會因波動率狀態（$\mu, \sigma$）不同，分化為「小動能假突破」與「大動能中段」。透過機器學習整合波動、動能與量價特徵，預期能在扣除台股交易成本後，有效篩選出具趨勢延續性的突破訊號，並提升風險調整後報酬。

### 2. 時間切分與驗證協議
* **全期間**：2015-01-01 ～ 2026-12-31（日 K 還原權息價）
* **驗證期（Walk-Forward Expanding Window）**：2015–2023
  * Fold 1：Train `2015–2018` $\to$ Val `2019`
  * Fold 2：Train `2015–2019` $\to$ Val `2020`
  * Fold 3：Train `2015–2020` $\to$ Val `2021`
  * Fold 4：Train `2015–2021` $\to$ Val `2022`
  * Fold 5：Train `2015–2022` $\to$ Val `2023`
* **封印測試期（Sealed Holdout）**：`2024–2026`（凍結後僅執行一次，以 2015–2023 訓練之模型或滾動模型推論）

### 3. 交易規則與成本協議（所有策略一致）
* **進場與出場慣例**：$T$ 日收盤後計算所有特徵與訊號，$T+1$ 日開盤價成交（杜絕未來資料）。
* **已下市股票處理**：若持有期間遇到下市，於該股最後交易日收盤價強制結算。
* **基準交易成本（台股真實費率）**：買進手續費 $0.1425\%$（可設電子折讓），賣出手續費 $0.1425\%$ ＋ 證交稅 $0.3\%$。
* **成本掃描（Cost Sweep）**：測試單邊成本從 $0 \text{ bps}$ 至 $50 \text{ bps}$，找出策略的**損益兩平成本（Break-even Cost）**。

---

## 三、 Git 專案程式碼架構（Repository Map）

為了滿足老師「報告中的每一個數字都必須來自同一支 end-to-end 程式」的要求，建議採用以下目錄結構：

```text
ml4t_tw_momentum/
├── README.md                  # 說明如何從根目錄一鍵重建資料、模型與 Headline Table
├── config/
│   └── setup.yaml             # 凍結後的最終實驗規格（日期、特徵清單、成本、超參數）
├── ledger/
│   └── research_ledger.csv    # 研究日誌：記錄每次試驗版本、改動原因、驗證期指標與累計試驗次數
├── data/
│   ├── raw/                   # 原始台股 PIT 前 300 大日 K 還原價與每季成分股名單
│   └── processed/             # 清洗與 PIT 檢查後的面板資料 (.parquet)
├── src/
│   ├── 01_data_pit.py         # 讀取原始資料、建立 PIT 遮罩、執行資料品質檢查
│   ├── 02_labels_features.py  # 計算標籤（對齊開盤成交）與候選特徵（含失敗特徵紀錄）
│   ├── 03_models_wf.py        # Walk-Forward 訓練、Fold 內標準化、輸出預測分數與 SHAP 歸因
│   ├── 04_backtest_costs.py   # 統一回測引擎（被動 / Non-ML / ML）、成本掃描與風險控管
│   ├── 05_inference_dsr.py    # 計算 IC (Newey-West CI)、Sharpe (CI)、DSR 與 Headline Table
│   └── 06_plots.py            # 自動產出 5 張必備圖表並存至 outputs/figures/
├── outputs/
│   ├── headline_table.csv     # 總表數值
│   ├── run_log.txt            # 完整執行紀錄（供附錄使用）
│   └── figures/               # 5 張報告必備圖表 (.png)
└── main.py                    # 一鍵執行完整 Pipeline（支援 --mode validation 或 --mode holdout）
```

---

## 四、 報告 7 章節寫作藍圖（正文 12–15 頁）

> **寫作鐵律**：第 1～7 節的每一節結尾，都必須加上一小段 **「What could break this?（什麼情況會讓這個結論失效？）」**。

| 章節 | 預計頁數 | 必放內容與對應產出 |
| :--- | :---: | :--- |
| **1. Hypothesis and changes since midterm** | 1 頁 | 2 句話說明創新高＋波動分化的經濟機制；表格列出「相對期中改了什麼＆為什麼改」。 |
| **2. Setup and protocol** | 1–2 頁 | 最終凍結版 `setup.yaml` 摘要、Walk-Forward 切分示意、Holdout 封印日期與防洩漏規則。 |
| **3. Data** | 1–2 頁 | 台股 2015–2026 PIT 前 300 大來源、PIT 除偏檢查（含已下市股統計）、資料缺值與品質摘要。 |
| **4. Labels and features** | 2 頁 | 標籤定義（對齊 $T+1$ 開盤成交）、特徵總表、特徵篩選（Triage）結果（**務必包含淘汰的失敗特徵**）。 |
| **5. Models and validation** | 2 頁 | 基準階梯（被動 vs. Non-ML vs. ML）在驗證期的 IC 與信賴區間比較、模型解釋。 |
| **6. Backtest, costs and risk** | 2–3 頁 | 統一回測協議、**Cost Sweep 圖（Gross vs. Net Sharpe 與 Break-even Cost）**、策略報酬的風險指標與 Risk Overlay 效果。 |
| **7. Holdout results and diagnosis** | 2–3 頁 | **Headline Table（Val vs. Holdout vs. Benchmark）**、**DSR（含真實試驗次數）**、5 張必備圖表、誠實診斷（分類結果＋指出價值流失處＋**只提一個下一步**）。 |
| **Appendix（附錄）** | 不限 | 完整 `research_ledger.csv`、`run_log.txt`、Repository Map 與參數敏感度補充（如 20 日非魔術數字的參數高原圖）。 |

---

## 五、 交件前 7 項紅線自我檢查表（Before You Submit）

只要違反任何一項且未在該節的「What could break this?」誠實揭露，報告將面臨嚴重扣分（資料洩漏或重複跑 Holdout 總分上限 60 分）：

1. [ ] **無未來特徵**：每一個特徵在 $T$ 日決策當下都只使用 $T$ 日收盤前可取得的資訊。
2. [ ] **標籤與回測對齊**：標籤計算報酬的價格慣例，與回測引擎實際進出場成交價完全一致。
3. [ ] **無統計洩漏**：所有 Scaler、標準化參數（$\mu, \sigma$）與分類門檻都只在 Training Fold 內擬合。
4. [ ] **Holdout 只跑一次**：在規格完全凍結後，Holdout 資料僅執行過一次。
5. [ ] **DSR 真實記帳**：Deflated Sharpe Ratio 代入的是 `research_ledger.csv` 中真實的試驗總次數。
6. [ ] **風險指標正確**：所有 MDD、波動率、Sharpe 皆計算於「實際策略報酬」之上。
7. [ ] **完全可重現**：報告中出現的每一個數字與圖表，都來自 Git Repo 的單次 end-to-end 執行結果。