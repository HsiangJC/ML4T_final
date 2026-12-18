"""路線 B：B1 = K 20 檔；B2 = 不限槽位、不排序、當日平分現金、單檔上限 5%。其餘設定與 03_run.py 相同。"""
import numpy as np, pandas as pd, core
from model import fit_scores
N = 200; S, B = core.stats, core.backtest; F9 = core.F5 + core.F4
pd.set_option('display.width', 250, 'display.max_columns', 40)
p = core.load(); ev = core.events(p, .05, (60,)); ALL = np.ones(len(ev), bool)
old = pd.read_csv('results/main.csv', index_col=0); chk = S(B(p, ev, ev.ret20)); assert abs(chk['sharpe'] - old.sharpe['1A']) < 1e-12 and chk['trades'] == old.trades['1A']; print('K=10 的 1A 與前次一致')
lowvol = -p.sig.values[ev.t, ev.s]
bt = {'B1': lambda ok, pri: B(p, ev[ok], np.asarray(pri)[ok], K=20), 'B2': lambda ok, pri: B(p, ev[ok], np.zeros(ok.sum()), split_cap=.05)}
arms = {'1B': core.F5, '1B+': F9}; fit = {k: fit_scores(ev, f, dedup=True) for k, f in arms.items()}
e2 = ev.copy()
for k in core.F4: e2[k] = p.f[k].shift(1).values[ev.t, ev.s]
lag = fit_scores(e2, F9, dedup=True)
print('\n[1] 1A 隨機排序 200 次')
rs = {}
for K in (10, 20):
    g = np.random.default_rng(0); x = pd.DataFrame([S(B(p, ev, g.random(len(ev)), K=K)) for _ in range(N)]); rs[K] = x
    print(f'K={K} Sharpe 最小 {x.sharpe.min():.2f} 中位 {x.sharpe.median():.2f} 最大 {x.sharpe.max():.2f} 標準差 {x.sharpe.std():.3f} | 年化中位 {x.cagr.median():.1%} MDD 中位 {x.mdd.median():.1%}')
med = rs[20].median()
# 標籤打亂：兩組共用同一批隨機模型
lab = {}
for k, f in arms.items():
    g = np.random.default_rng(7); lab[k] = [fit_scores(ev, f, rng=g, dedup=True)[:2] for _ in range(N)]
rows = []; rets = {}; plac = {}
for b, run in bt.items():
    R = {'被動等權': core.passive(p), '1A': run(ALL, lowvol)}; R.update({k: run(ok, sc) for k, (sc, ok, _) in fit.items()}); R['1B+ 籌碼延後一日'] = run(lag[1], lag[0])
    T = pd.DataFrame({k: S(v) for k, v in R.items()}).T
    if b == 'B1': T.loc['1A 隨機排序中位數'] = med
    T.insert(0, 'grp', b); rows.append(T); print(f'\n[2] {b}\n', T.drop(columns='grp').astype(float).round(3).to_string())
    if b == 'B2':
        for k in ('1A', '1B', '1B+'): w = R[k]['wts']; print(k, '進場', len(w), '平均部位 %.2f%%' % (w.mean()*100), '拿到滿 5%% 的比例 %.0f%%' % ((w > .0499).mean()*100), '部位 <0.5%% 的比例 %.0f%%' % ((w < .005).mean()*100))
    d = pd.DataFrame({k: v['ret'] for k, v in R.items()}, index=R['1A']['eq'].index); rets[b] = d; d.to_csv(f'results/routeB_{b}_returns.csv')
    print('年報酬\n', d.groupby(d.index // 10000).apply(lambda x: (1+x).prod()-1).round(3).to_string())
    rng = np.random.default_rng(42); n = len(d); ix = [(rng.integers(0, n, n // 20 + 1)[:, None] + np.arange(20)).ravel()[:n] % n for _ in range(3000)]
    for x, y in (('1B', '1A'), ('1B+', '1A'), ('1B+', '1B')):
        ds = [core.sharpe(d[x].values[i]) - core.sharpe(d[y].values[i]) for i in ix]; print(f'{x} − {y}: ΔSharpe {core.sharpe(d[x])-core.sharpe(d[y]):+.2f} 95% CI', np.quantile(ds, [.025, .975]).round(2))
    print(f'[3] {b} 標籤打亂 200 次')
    for k in arms:
        x = pd.DataFrame([S(run(ok, sc)) for sc, ok in lab[k]])[['sharpe', 'mdd', 'cagr']].astype(float); plac[b, k] = x; t = T.loc[k]
        print(k, f"實際 {t.sharpe:.2f}/{t.mdd:.1%} | 隨機中位 {x.sharpe.median():.2f}/{x.mdd.median():.1%} (1A {T.sharpe['1A']:.2f}) | p(Sharpe)={(1+(x.sharpe>=t.sharpe).sum())/(N+1):.3f} p(MDD)={(1+(x.mdd>=t.mdd).sum())/(N+1):.3f}")
    print(f"[4] {b} 籌碼延後一日 1B+ {T.sharpe['1B+ 籌碼延後一日']:.2f}/{T.mdd['1B+ 籌碼延後一日']:.1%}；原 1B+ {T.sharpe['1B+']:.2f}；1B {T.sharpe['1B']:.2f}")
pd.concat(rows).to_csv('results/routeB_main.csv'); pd.concat(plac, axis=1).to_csv('results/routeB_placebo.csv'); rs[20].to_csv('results/routeB_random_sort.csv')
# 補充：完全不經過資金排擠的訊號層級比較
v = ((ev.date >= 20190101) & (ev.eout >= 0)).values.copy(); i_ = np.flatnonzero(v); v[i_[ev.iloc[i_].duplicated(['s', 'eout']).values]] = False; net = ev.net.values
gap = lambda ok: net[v & ok].mean() - net[v & ~ok].mean()
print('\n[補充] 訊號層級：保留 − 剔除 的平均淨報酬 (n=%d)' % v.sum())
for k in arms:
    a = gap(fit[k][1]); x = np.array([gap(ok) for _, ok in lab[k]]); print(k, f'{a:+.2%} | 隨機中位 {np.nanmedian(x):+.2%} | p={(1+(x>=a).sum())/(N+1):.3f}')
print('1B+ 籌碼延後一日', f'{gap(lag[1]):+.2%}', '| 延後後改變決定的訊號比例 %.1f%%' % ((lag[1] != fit['1B+'][1])[v].mean()*100))
