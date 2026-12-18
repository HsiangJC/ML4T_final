import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['PingFang TC', 'Heiti TC', 'Arial Unicode MS']; plt.rcParams['axes.unicode_minus'] = False
C = {'被動等權': '#9a9a9a', '1A': '#d08a2e', '1B': '#3a7ca5', '1B+': '#b3364b'}; m = pd.read_csv('results/routeB_main.csv', index_col=0); z = pd.read_csv('results/routeB_placebo.csv', index_col=0, header=[0, 1, 2])
f, a = plt.subplots(2, 2, figsize=(13, 8), height_ratios=[1.5, 1])
for j, (b, t) in enumerate((('B1', 'B1：最多 20 檔'), ('B2', 'B2：不限檔數、不排序'))):
    r = pd.read_csv(f'results/routeB_{b}_returns.csv', index_col=0); r.index = pd.to_datetime(r.index.astype(str)); s = m[m.grp == b].sharpe
    for k, c in C.items(): a[0, j].plot((1 + r[k]).cumprod(), color=c, lw=1.5, label=f'{k}（Sharpe {s[k]:.2f}）')
    a[0, j].set_title(t + '，淨值（扣成本）', loc='left'); a[0, j].legend(frameon=False)
    a[1, j].hist(z[b, '1B+', 'sharpe'], bins=25, color='#bbbbbb', label='1B+ 標籤打亂 200 次')
    for k in ('1A', '1B+'): a[1, j].axvline(s[k], color=C[k], lw=2, label=k + ' 實際')
    a[1, j].set_xlim(1.0, 1.8); a[1, j].set_title('淨 Sharpe 安慰劑分布', loc='left'); a[1, j].legend(frameon=False)
for x in a.ravel(): x.spines[['top', 'right']].set_visible(False); x.grid(alpha=.2)
plt.tight_layout(); plt.savefig('results/routeB_summary.png', dpi=130)
