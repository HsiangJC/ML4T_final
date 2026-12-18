"""Holdout 執行後的圖：驗證期＋holdout 接續的淨值、回撤、滾動 Sharpe、毛/淨 Sharpe。只讀已產生的結果，不重新挑任何參數。"""
import os, glob, zipfile, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import logging; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
plt.rcParams['font.family'] = ['WenQuanYi Zen Hei']; plt.rcParams['axes.unicode_minus'] = False
import core
H = core.HERE; ROOT = os.path.dirname(H); OUT = os.path.join(H, 'results', 'holdout')
p = core.load(cache=os.path.join(H, 'cache_holdout'), max_date=20261127)
hp = pd.Series(core.passive(p, start=20240101, end=20261126)['ret'], index=p.days[(p.days >= 20240101) & (p.days <= 20261126)])
z = glob.glob(os.path.join(ROOT, 'data', 'taiex_index_Y9997_Y9999*.zip'))[0]
with zipfile.ZipFile(z) as f: x = pd.read_csv(f.open(f.namelist()[0]), encoding='utf-8-sig', na_values=['-'], usecols=['證券代碼', '年月日', '收盤價(元)'])
x.columns = ['code', 'date', 'close']; ix = x[x.code.str.startswith('Y9997')].set_index('date').close.sort_index().pct_change()
V = pd.read_csv(os.path.join(ROOT, 'results', 'v10', 'daily_returns_net.csv'), index_col=0); V.index = V.index.astype(int)
Hd = pd.read_csv(os.path.join(OUT, 'daily_returns_net.csv'), index_col=0); Hd.index = Hd.index.astype(int); Hd['被動等權300'] = hp
A = pd.concat([V, Hd]).sort_index(); A['台股報酬指數 Y9997（不扣成本）'] = ix.reindex(A.index).fillna(0)
A.to_csv(os.path.join(OUT, 'daily_returns_val_plus_holdout.csv'))
dt = pd.to_datetime(A.index.astype(str)); PAL = {'1B+ ML 主模型（K=20）': '#1f5fa8', '1A 非 ML 基準（K=20）': '#d9822b', '被動等權300': '#7a7a7a', '台股報酬指數 Y9997（不扣成本）': '#3a9a5b'}
def hl(ax): ax.axvline(pd.Timestamp('2024-01-01'), color='k', ls='--', lw=1); ax.text(pd.Timestamp('2024-01-15'), ax.get_ylim()[1], 'Holdout 起點', va='top', fontsize=9)
fig, ax = plt.subplots(figsize=(10, 4.5))
for c, col in PAL.items(): ax.plot(dt, (1 + A[c]).cumprod(), label=c, color=col, lw=1.6 if 'ML' in c else 1.1)
ax.set_yscale('log'); hl(ax); ax.set_title('圖 1 扣成本淨值：驗證期 2019–2023 接 holdout 2024–2026/11'); ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_equity_val_holdout.png'), dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 3.8))
for c, col in PAL.items():
    e = (1 + A[c]).cumprod(); ax.plot(dt, e / e.cummax() - 1, label=c, color=col, lw=1.2)
hl(ax); ax.set_title('圖 4 回撤（驗證期＋holdout）'); ax.legend(fontsize=8, loc='lower left'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_drawdown_val_holdout.png'), dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 3.8))
for c in ['1B+ ML 主模型（K=20）', '1A 非 ML 基準（K=20）', '被動等權300']:
    r = A[c]; ax.plot(dt, r.rolling(252).mean() / r.rolling(252).std() * np.sqrt(252), label=c, color=PAL[c], lw=1.2)
ax.axhline(0, color='k', lw=.6); hl(ax); ax.set_title('圖 2 滾動 252 日淨 Sharpe'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_rolling_sharpe_val_holdout.png'), dpi=130); plt.close(fig)
sw_v = pd.read_csv(os.path.join(ROOT, 'results', 'v10', 'cost_sweep.csv')); sw_h = pd.read_csv(os.path.join(OUT, 'cost_sweep.csv'))
fig, ax = plt.subplots(figsize=(8, 4))
for c in ['1B+ ML 主模型（K=20）', '1A 非 ML 基準（K=20）']:
    ax.plot(sw_h.bps, sw_h[c], marker='o', color=PAL[c], label=c + '（holdout）')
ax.axhline(0, color='k', lw=.6); ax.set_xlabel('每邊額外成本（bps，基準成本之上）'); ax.set_ylabel('淨 Sharpe'); ax.set_title('圖 3 成本掃描（holdout）：基準成本下已為負，break-even = 0')
ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_cost_sweep_holdout.png'), dpi=130); plt.close(fig)
print('ok', A.index.min(), A.index.max(), len(A)); print(sw_v.head(3).to_string())
