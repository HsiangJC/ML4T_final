import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['PingFang TC', 'Heiti TC', 'Arial Unicode MS']; plt.rcParams['axes.unicode_minus'] = False
r = pd.read_csv('results/daily_returns.csv', index_col=0); r.index = pd.to_datetime(r.index.astype(str)); e = (1 + r).cumprod(); z = np.load('results/placebo.npz'); m = pd.read_csv('results/main.csv', index_col=0)
C = {'被動等權': '#9a9a9a', '1A': '#d08a2e', '1B': '#3a7ca5', '1B+': '#b3364b'}
f, a = plt.subplots(3, 1, figsize=(10, 11), height_ratios=[3, 1.5, 1.8])
for k in r: a[0].plot(e[k], color=C[k], lw=2 if k == '1B+' else 1.3, label=f"{k}（Sharpe {m.sharpe[k]:.2f}，MDD {m.mdd[k]:.0%}）"); a[1].plot((e[k] / e[k].cummax().clip(lower=1) - 1) * 100, color=C[k], lw=1.1)
a[0].legend(frameon=False); a[0].set_title('2019–2023 驗證期淨值（扣成本，起始 = 1）', loc='left'); a[1].set_title('回撤（%）', loc='left')
for k, c in (('1B+ 標籤打亂', '#9a9a9a'), ('1B+ 只打亂籌碼特徵', '#3a7ca5')): a[2].hist(z[k][:, 0], bins=25, alpha=.6, color=c, label=k)
a[2].axvline(m.sharpe['1B+'], color=C['1B+'], lw=2, label='1B+ 實際'); a[2].legend(frameon=False); a[2].set_title('安慰劑檢定：淨 Sharpe 分布（各 200 次）', loc='left')
for x in a: x.spines[['top', 'right']].set_visible(False); x.grid(alpha=.2)
plt.tight_layout(); plt.savefig('results/summary.png', dpi=140)
