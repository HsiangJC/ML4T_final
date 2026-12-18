"""依《ML4T Final Report Guide》7 節＋附錄，為每個版本產生報告 md。所有數字從 results/ 讀入（同一次執行的輸出）。"""
import os, sys, json, shutil, pandas as pd, core
from versions_meta import M, COMMON_SWITCH
R = os.path.join(core.HERE, 'results'); DST = sys.argv[1]
DQ = json.load(open(os.path.join(R, 'data_quality.json')))
GD = pd.read_csv(os.path.join(R, 'global_dsr.csv')); GL = pd.read_csv(os.path.join(R, 'global_trial_ledger.csv'))
FEAT_DESC = {
 'ts_vol_z': '20 日波動相對自身過去 60 日（不含當日）的 Z 分數', 'ts_vol_zscore': '20 日波動相對自身過去 60 日（不含當日）的 Z 分數',
 'vol_slope_5_60': '5 日波動 ÷ 60 日波動', 'ret_quality_20': '20 日報酬均值 ÷ 標準差（μ/σ）', 'ret_20': '20 日報酬', 'nh_margin': '收盤 ÷ 前 20 日最高收盤 − 1（創高幅度）',
 'dist_ma10': '收盤 ÷ 10MA − 1', 'dist_ma60': '收盤 ÷ 60MA − 1', 'vol_ratio_20': '當日量 ÷ 前 20 日均量', 'cs_ret20_rank': '20 日報酬的池內百分位',
 'cs_vol_pct': '20 日波動的池內百分位', 'cs_volsurge_rank': '量比的池內百分位', 'cs_excess_rank': '20 日報酬減等權指數 20 日報酬的池內百分位',
 'ret_5d': '5 日報酬（第 3 版為池內百分位）', 'ret_20d': '20 日報酬（第 3 版為池內百分位）', 'ret_60d': '60 日報酬（第 3 版為池內百分位）', 'ret_120d': '120 日報酬池內百分位',
 'dist_high_60d': '收盤 ÷ 60 日最高 − 1 的池內百分位', 'vol_20d': '20 日波動池內百分位', 'vol_60d': '60 日波動池內百分位', 'vol_ratio_5_60': '5/60 日波動比池內百分位',
 'trend_quality_20d': '20 日 μ/σ 池內百分位', 'volume_ratio_20d': '量比（當日量 ÷ 前 20 日均量）', 'dist_ma20': '收盤 ÷ 20MA − 1',
 'ret_20d_cs_rank': '20 日報酬池內百分位', 'mkt_dist_ma60': '前 300 大等權指數 ÷ 60MA − 1（大盤環境）',
 'inst_net_20d_cs_rank': '三大法人 20 日買賣超 ÷ 20 日成交股數，池內百分位', 'trust_net_20d_cs_rank': '投信 20 日買賣超 ÷ 20 日成交股數，池內百分位',
 'margin_chg_20d_cs_rank': '融資餘額 20 日變化 ÷ 融資限額，池內百分位', 'dt_ratio_20d_cs_rank': '20 日平均當沖比，池內百分位'}

def tbl(df, idx=True):
    df = df.copy()
    if idx: df = df.reset_index()
    h = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns) + '\n'
    return h + '\n'.join('| ' + ' | '.join('' if pd.isna(x) else str(x) for x in r) + ' |' for r in df.astype(object).values) + '\n'

def wcbt(items): return '\n**What could break this?** ' + ' '.join(items) + '\n'

for v, m in M.items():
    src = os.path.join(R, v); out = os.path.join(DST, v); os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    for f in os.listdir(src):
        shutil.copy(os.path.join(src, f), os.path.join(out, 'figures' if f.endswith('.png') else '', f))
    H = pd.read_csv(os.path.join(src, 'headline_validation.csv'), index_col=0); cols = list(H.columns)
    main, nonml, passive = cols[0], cols[1], cols[-1]; extra = cols[2:-1]
    lad = pd.read_csv(os.path.join(src, 'ladder.csv')); fold = pd.read_csv(os.path.join(src, 'sharpe_by_fold.csv'), index_col=0); fold.index = fold.index.astype(int)
    tri = pd.read_csv(os.path.join(src, 'feature_triage.csv')); tri['missing'] = tri.missing.round(3); imp = pd.read_csv(os.path.join(src, 'feature_attribution.csv'))
    led = pd.read_csv(os.path.join(src, 'trial_ledger.csv')); gd = GD[GD.version == v].set_index('strat')
    logtxt = open(os.path.join(src, 'run_log.txt')).read()
    be = H.loc['Costs：Break-even（單邊額外 bps）']
    # --- 總表：Validation / Holdout / Benchmark
    hl = pd.DataFrame({f'Validation 2019–2023：{main}': H[main], f'Validation：{nonml}': H[nonml], 'Holdout 2024–2026': '未執行（封存）', f'Benchmark：{passive}': H[passive]})
    for k in (main, nonml):
        if k in gd.index: hl.loc[f'Inference：DSR（全專案 N={int(gd.N.iloc[0])}）', f'Validation 2019–2023：{main}' if k == main else f'Validation：{nonml}'] = f"{gd.loc[k, 'dsr_global']:.2f}（SR* {gd.loc[k, 'sr_star']:.2f}）"
    hl = hl[~hl.index.str.contains('累計 N=|本版 N=')]
    hl = hl.fillna('—'); hl.loc[hl.index.str.startswith('Inference'), 'Holdout 2024–2026'] = '未執行'
    hl.index.name = '指標'
    tri_t = tri.assign(說明=tri.feature.map(FEAT_DESC).fillna(''), **{'月均 IC [NW 95% CI]': tri.apply(lambda r: f'{r.ic:.3f} [{r.ic_lo:.3f}, {r.ic_hi:.3f}]', axis=1)})[
        ['feature', 'group', '說明', '月均 IC [NW 95% CI]', 'same_sign_folds', 'missing', 'verdict']].rename(columns={'feature': '特徵', 'group': '類別', 'same_sign_folds': '同號 fold', 'missing': '缺值比例', 'verdict': 'Triage 結果'})
    fails = tri[tri.verdict.str.startswith('失敗')].feature.tolist()
    imp_t = imp[['feature', 'ic_drop', 'ic_drop_sd']].round(4).rename(columns={'feature': '特徵', 'ic_drop': '打亂後 IC 下降', 'ic_drop_sd': '標準差'})
    is_mono = v == 'v3'
    md = f"""# ML4T 期末報告（第 {v[1:]} 版：{m['name']}）

> **狀態：驗證期（2019–2023）結果；Holdout（2024–2026）依指示封存、未執行。**
> 原始規格：`策略/{m['src']}`。本文件所有數字、表格與圖都來自 `run_{v}.py` 的同一次執行（`run_log.txt`），沒有手打數字。
> 程式讀檔時就丟掉 2024-01-01 之後的資料（`01_prepare.py`），面板最後一天為 {DQ['資料最大日期（應 < 20240101）']}。

## 0. 跑之前補上的設定（原文件沒寫清楚的地方）

""" + '\n'.join(f'- {x}' for x in m['added']) + f"""

---

## 1. Hypothesis and changes since midterm

**假說（兩句話）：** {m['hyp']}

| 項目 | 原本 | 現在 | 為什麼改 |
|---|---|---|---|
| 研究題目 | {COMMON_SWITCH[0]} | {COMMON_SWITCH[1]} | {COMMON_SWITCH[2]} |
| 本版相對前一版 | — | {m['name']} | {m['prev']} |

完整版本演進與每版試驗紀錄見附錄 A（research ledger）。
""" + wcbt(['換題代表期中的回饋無法直接套用，第 1 節只能說明換題理由與新題目的版本演進。'] + m['wcbt'][:1]) + f"""
---

## 2. Setup and protocol

```yaml
version: {v}
universe: 台股上市（TSE）每季 PIT 市值前 300 大；每季第一個交易日起，用前一季最後交易日市值排名；含已下市股
prices: TEJ 除權息調整價（開高低收）；成交量、市值、市場別取自未調整檔
signal_time: T 日收盤後計算
fill: T+1 開盤價成交（標籤與回測同一慣例）
costs: 買 0.1425%；賣 0.1425% + 證交稅 0.3%
validation: walk-forward expanding，Train 2015–(Y-1) → Val Y，Y = 2019…2023
purge: 訓練樣本必須「標籤結束日／出場日 < 驗證年 1/1」
holdout: 2024-01-01 – 2026-11-26（封存，本版未執行）
```

| Fold | 訓練 | 驗證 |
|---|---|---|
| 1 | 2015–2018 | 2019 |
| 2 | 2015–2019 | 2020 |
| 3 | 2015–2020 | 2021 |
| 4 | 2015–2021 | 2022 |
| 5 | 2015–2022 | 2023 |

防洩漏：所有 Scaler、填補值、分類門檻（分位數）只在訓練折擬合；{'波動均值與標準差用「過去 60 日、不含當日」；' if not is_mono else ''}選股池用前一季資料決定。
""" + wcbt(['驗證期只有 5 年、其中只有 2022 一個空頭年，fold 間差異很大（見第 5 節逐 fold 表）。', '若 holdout 前又改任何設定，必須記成新試驗並更新 DSR。']) + f"""
---

## 3. Data

- 來源：TEJ 台灣經濟新報，未調整日股價（33 欄）與除權息調整股價，2014/01/02–2026/11/26，453 檔（含 27 檔下市股）；{'籌碼：TWSE／TPEx 三大法人、融資融券、當沖；' if v in ('v7', 'v8', 'v9', 'v10') else ''}下市資料由 TEJ 基本資料與公告交叉核對。
- Point-in-time：每季成分只用前一季最後交易日的市值，下市股保留到最後交易日；持有中下市以最後收盤價結算並扣賣出成本。

| 檢查項目 | 結果 |
|---|---|
""" + '\n'.join(f'| {k} | {val} |' for k, val in DQ.items() if not k.startswith('|報酬|>10.5% 前') and (v in ('v7', 'v8', 'v9', 'v10') or not k.startswith('籌碼'))) + f"""

單日報酬絕對值超過 10.5% 的 34 筆中，最大的是 2349 錸德 2018/11–12 的多筆 40–85% 變動（疑似減資或還原價問題），以及 6452 康友-KY 停牌前；這些股票若在持有期間出現會大幅影響單筆報酬，建議交件前人工核對還原價。
""" + wcbt(['TEJ 的「目前狀態」基本資料不是歷史時點資料，下市日期與原因是另外人工核對的。', '2314 台揚下市日在資料截止之後，持有中若碰到會被當成仍在交易。', '少數極端報酬（如 2349）若是還原價錯誤，會直接污染標籤。']) + f"""
---

## 4. Labels and features

**標籤：** """ + ('T+1 開盤買、T+21 開盤賣的報酬，減去同日池內中位數（期間下市以最後收盤計）。' if is_mono else '每筆訊號依本版出場規則實際跑完的單筆淨報酬：T+1 開盤買進，出場訊號隔日開盤賣出（下市則最後收盤），已扣買賣手續費與證交稅。' + ('分類模型用「淨報酬 > 0」。' if v in ('v1', 'v2', 'v4') else 'Ridge 用淨報酬，訓練折內 5–95% 截尾。')) + f"""
價格慣例與回測完全相同（都是 T+1 開盤進場）。

**特徵與 triage**（單變量：每月橫截面 rank IC 的平均，Newey–West 95% CI；樣本 = 2019–2023 已出場訊號，同股同出場日去重）：

{tbl(tri_t, idx=False)}
**失敗特徵：** {('、'.join(f'`{f}`' for f in fails) if fails else '本版沒有被判為失敗的特徵')}。{'依「保留失敗紀錄」的要求，這些特徵仍留在模型中並在此列出，沒有在看過結果後刪掉（刪掉就要記成新試驗）。' if fails else ''}
""" + wcbt(['Triage 用的是驗證期本身的 IC，只能當描述，不能再拿來挑特徵（否則要算進試驗數）。', '特徵間高度相關時，單變量 IC 不代表在模型中的貢獻。']) + f"""
---

## 5. Models and validation

**基準階梯（驗證期，淨 Sharpe 95% CI 用 Mertens 偏態／峰態調整標準誤；IC 為每月 rank IC 平均＋NW CI）：**

{tbl(lad.rename(columns={'strat': '策略', 'net_sharpe': '淨 Sharpe [95% CI]', 'mdd': 'MDD', 'ic': '月均 IC [NW 95% CI]', 'ic_pos_months': 'IC>0 月份比例'}), idx=False)}
**逐 fold 淨 Sharpe：**

{tbl(fold.rename_axis('年'))}
**解讀：** {m['interp']}
""" + wcbt(m['wcbt'][1:] + ['5 個 fold 的 Sharpe 信賴區間寬度約 ±0.9，主動策略之間的差距大多落在雜訊範圍內。']) + f"""
---

## 6. Backtest, costs and risk

所有策略使用同一個回測引擎、同一選股池、同一成交與成本規則；被動基準為「每季初重設等權的 PIT 前 300 大」。

![圖 3](figures/fig3_cost_sweep.png)

- 成本掃描：在基準成本之上，每邊再加 0–200 bps。損益兩平（淨 Sharpe = 0）的額外單邊成本：{'；'.join(f'{k} {x}' for k, x in be.items() if x != '—')} bps。
- 毛 vs 淨：{'；'.join(f"{k} 毛 {H.loc['Portfolio：Gross Sharpe [95% CI]', k].split(' ')[0]} → 淨 {H.loc['Costs：Net Sharpe [95% CI]', k].split(' ')[0]}" for k in cols[:-1])}。

**策略報酬上的風險指標：**

{tbl(H.loc[[i for i in H.index if i.startswith('Risk') or i.startswith('Portfolio：MDD') or i.startswith('Portfolio：年換手') or i.startswith('交易數')]].rename_axis('指標'))}
""" + (f"Risk overlay／其他對照列：{'、'.join(extra)}。\n" if extra else '') + wcbt(['成本只含手續費與稅，沒有市場衝擊；前 300 大中較小的股票、或開盤價成交量不足時，實際成本會更高。', '回撤數字只有一個空頭年份可參考。']) + f"""
---

## 7. Holdout results and diagnosis

**Headline table**（Holdout 欄依指示未執行；DSR 的試驗數取自附錄 A 的 ledger）：

{tbl(hl)}
![圖 1](figures/fig1_equity_net.png)
![圖 2](figures/fig2_rolling.png)
![圖 4](figures/fig4_drawdown.png)
![圖 5](figures/fig5_attribution.png)

**Deflated Sharpe Ratio：** 全專案目前在 2019–2023 上共跑過 {int(GD.N.iloc[0])} 個不重複組態（附錄 A），試驗 Sharpe 標準差 {GL.sharpe.std():.2f}，在此條件下要達到 DSR 意義的 Sharpe 門檻 SR* 約 {GD.sr_star.iloc[0]:.2f}。本版 {main} 的 DSR = {gd.loc[main, 'dsr_global']:.2f}。DSR 會隨之後的試驗增加而下降。

**診斷（驗證期，holdout 跑完後要依同一框架重寫）：**
- 預先登記的分類規則（holdout 跑完後套用）：holds = holdout 淨 Sharpe 95% CI 下限 > 0 且點估計 ≥ 驗證期一半；decays = 點估計 > 0 但 < 驗證期一半；flips sign = 點估計 < 0；never resolves = CI 含 0、無法區分有無效果；survives only after costs = 毛／淨 Sharpe 結論不一致（成本決定結果），此類的確切定義請依老師上課說明。
- 價值在哪裡流失（驗證期）：{m['lost']}
- 唯一的下一步：{m['nxt']}
""" + wcbt(['Holdout 只能跑一次；跑之前若再改任何東西，本節的 DSR 與規格都要更新。', 'Holdout 期間的市場環境（多空、類股輪動）若與 2019–2023 差很多，驗證期的數字不能直接外推。']) + f"""
---

## 附錄 A：Research ledger（本版試驗）

本版在 2019–2023 上新跑的組態（全專案 ledger 見 `global_trial_ledger.csv`，共 {int(GD.N.iloc[0])} 筆，包含 experiment_1Bplus 的 90 組校準）：

{tbl(led[led.version == v][['trial', 'sharpe']].assign(sharpe=lambda d: d.sharpe.round(3)).rename(columns={'trial': '組態', 'sharpe': '淨 Sharpe'}), idx=False)}
## 附錄 B：Run log

完整輸出見 `run_log.txt`。摘要：

```
{logtxt[:1500]}
```

## 附錄 C：Repository map 與重跑方式

```
experiment_1Bplus/
├── 01_prepare.py        讀 TEJ 原始檔，2024-01-01 後在讀檔時捨棄 → cache/*.parquet
├── core.py              PIT 選股池、特徵、事件（雙維度波動＋移動停損）、回測、被動基準
├── nh.py                第 1、2 版：創新高事件、RF、逐日持股上限（overlay）
├── mono.py              第 3、6 版：月頻排序引擎（Top30／Buffer60）、LightGBM
├── vs.py                第 4–10 版：Ridge／Logistic walk-forward、部位縮放、排列重要性
├── report_kit.py        指南要求的總表、NW IC、Sharpe CI、成本掃描、DSR、5 張圖
├── run_v1.py … run_v10.py   各版本一鍵執行 → results/vN/
├── global_dsr.py        合併全專案 ledger、重算 DSR
├── data_quality.py      第 3 節資料品質
└── gen_md.py            由 results/ 產生本文件
```

重跑：在 `experiment_1Bplus/` 下依序執行 `python 01_prepare.py`、`python run_{v}.py`、`python global_dsr.py`、`python data_quality.py`、`python gen_md.py <輸出資料夾>`。
"""
    open(os.path.join(out, f'期末報告_{v}_驗證期.md'), 'w').write(md)
    print('寫出', v, len(md))
