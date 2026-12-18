"""主實驗。設定在看 1B+ 之前已依文件的 1A/1B 數字鎖定：r=5%、60MA、K=10；1A 同日取 20 日報酬高者；1B/1B+ 重疊事件去重、同日依分數。"""
import json, numpy as np, pandas as pd, core
from model import fit_scores
N = 200; F9 = core.F5 + core.F4; p = core.load(); ev = core.events(p, .05, (60,)); S = core.stats; B = core.backtest
pd.set_option('display.width', 250, 'display.max_columns', 40)
arms = {'1B': core.F5, '1B+': F9}; fit = {k: fit_scores(ev, f, dedup=True) for k, f in arms.items()}
run = {'被動等權': core.passive(p), '1A': B(p, ev, ev.ret20)}; run.update({k: B(p, ev[ok], sc[ok]) for k, (sc, ok, _) in fit.items()})
T = pd.DataFrame({k: S(v) for k, v in run.items()}).T; T['gross_sharpe'] = np.nan
T.loc['1A', 'gross_sharpe'] = core.sharpe(B(p, ev, ev.ret20, costs=False)['ret'])
for k, (sc, ok, _) in fit.items(): T.loc[k, 'gross_sharpe'] = core.sharpe(B(p, ev[ok], sc[ok], costs=False)['ret'])
T.to_csv('results/main.csv'); print(T.astype(float).round(3).to_string())
days = run['1A']['eq'].index; rets = pd.DataFrame({k: v['ret'] for k, v in run.items()}, index=days); rets.to_csv('results/daily_returns.csv')
g = rets.groupby(rets.index // 10000); print('\n年報酬\n', g.apply(lambda x: (1+x).prod()-1).round(3).to_string(), '\n年 Sharpe\n', g.apply(lambda x: x.apply(core.sharpe)).round(2).to_string())
print('\n各種 1B 設定（穩健性）')
for dd in (True, False):
    for od in ('score', 'ret20'):
        o = {}
        for k, f in arms.items():
            sc, ok, _ = fit_scores(ev, f, dedup=dd); s = S(B(p, ev[ok], (sc if od == 'score' else ev.ret20.values)[ok])); o[k] = f"{s['sharpe']:.2f}/{s['cagr']:.1%}/{s['mdd']:.1%}"
        print(f'dedup={dd} order={od}', o)
# 訊號層級：驗證期全部候選(去重)的樣本外預測力
v = ev[(ev.date >= 20190101) & (ev.eout >= 0)]; v = v[~v.duplicated(['s', 'eout'])]
print('\n訊號層級 n=', len(v))
for k, (sc, ok, info) in fit.items():
    a, b = v.net[ok[v.index]], v.net[~ok[v.index]]
    print(k, 'rank IC %.3f' % pd.Series(sc[v.index]).corr(v.net.reset_index(drop=True), method='spearman'), '保留 %d 筆 平均 %.2f%%' % (len(a), a.mean()*100), '剔除 %d 筆 平均 %.2f%%' % (len(b), b.mean()*100))
print(pd.DataFrame({i['year']: i['coef'] for i in fit['1B+'][2]}).round(4).to_string()); print([(i['year'], i['n_train'], round(i['kept'], 2)) for i in fit['1B+'][2]])
# 配對區塊拔靴
rng = np.random.default_rng(42); n = len(rets); L = 20; out = {}
ix = [(rng.integers(0, n, n // L + 1)[:, None] + np.arange(L)).ravel()[:n] % n for _ in range(5000)]
for a, b in (('1B', '1A'), ('1B+', '1A'), ('1B+', '1B')):
    A, Z = rets[a].values, rets[b].values
    ds = np.array([core.sharpe(A[i]) - core.sharpe(Z[i]) for i in ix]); dm = np.array([core.mdd(A[i]) - core.mdd(Z[i]) for i in ix])
    print(f'{a} − {b}: ΔSharpe {core.sharpe(A)-core.sharpe(Z):+.2f} CI', np.quantile(ds, [.025, .975]).round(2), 'P(>0)=%.2f' % (ds > 0).mean(), '| ΔMDD CI', np.quantile(dm, [.025, .975]).round(3))
# 安慰劑
P = {}
for k, f in arms.items():
    r_ = np.random.default_rng(7); x = []
    for _ in range(N): sc, ok, _i = fit_scores(ev, f, rng=r_, dedup=True); s = S(B(p, ev[ok], sc[ok])); x.append((s['sharpe'], s['mdd'], s['cagr']))
    P[k + ' 標籤打亂'] = np.array(x)
r_ = np.random.default_rng(8); x = []
for _ in range(N): sc, ok, _i = fit_scores(ev, F9, rng=r_, perm_cols=core.F4, dedup=True); s = S(B(p, ev[ok], sc[ok])); x.append((s['sharpe'], s['mdd'], s['cagr']))
P['1B+ 只打亂籌碼特徵'] = np.array(x); print('\n安慰劑 N=200')
for k, x in P.items():
    t = T.loc[k.split()[0]]; print(k, '實際 Sharpe %.2f MDD %.1f%%' % (t.sharpe, t.mdd*100), '| 隨機中位 %.2f / %.1f%%' % (np.median(x[:, 0]), np.median(x[:, 1])*100), '| p(Sharpe)=%.3f p(MDD)=%.3f' % ((1 + (x[:, 0] >= t.sharpe).sum()) / (N+1), (1 + (x[:, 1] >= t.mdd).sum()) / (N+1)))
# 路徑敏感度：隨機拿掉 10% 訊號，各組拿掉同一批
r_ = np.random.default_rng(9); x = []
for _ in range(N):
    keep = r_.random(len(ev)) > .1; row = {}
    for k, (sc, ok, _i) in [('1A', (ev.ret20.values, np.ones(len(ev), bool), 0))] + list(fit.items()):
        m = ok & keep; s = S(B(p, ev[m], sc[m])); row[k, 'sharpe'], row[k, 'mdd'] = s['sharpe'], s['mdd']
    x.append(row)
x = pd.DataFrame(x); x.columns = pd.MultiIndex.from_tuples(x.columns); print('\n隨機拿掉 10% 訊號\n', x.describe(percentiles=[.05, .5, .95]).round(3).to_string())
for a, b in (('1B', '1A'), ('1B+', '1A'), ('1B+', '1B')): print(a, '勝', b, 'Sharpe %.0f%% MDD %.0f%%' % ((x[a]['sharpe'] > x[b]['sharpe']).mean()*100, (x[a]['mdd'] > x[b]['mdd']).mean()*100))
np.savez('results/placebo.npz', **{k: v for k, v in P.items()}); x.to_csv('results/path.csv')
