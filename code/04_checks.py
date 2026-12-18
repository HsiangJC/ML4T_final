"""檢查：未來資料洩漏(截斷重算)、籌碼延後一日、開盤漲停買不到、成本加倍。"""
import numpy as np, pandas as pd, core
from model import fit_scores
F9 = core.F5 + core.F4; p = core.load(); ev = core.events(p, .05, (60,))
def show(n, ev, pn=p, mask=None):
    o = {}; m = np.ones(len(ev), bool) if mask is None else mask
    o['1A'] = core.stats(core.backtest(pn, ev[m], ev.ret20[m]))
    for k, f in (('1B', core.F5), ('1B+', F9)):
        sc, ok, _ = fit_scores(ev, f, dedup=True); o[k] = core.stats(core.backtest(pn, ev[ok & m], sc[ok & m]))
    print(n, {k: f"{s['sharpe']:.2f}/{s['cagr']:.1%}/{s['mdd']:.1%}" for k, s in o.items()})
show('主設定', ev)
# 1 截斷：只給到 20210630 的資料重算，特徵與進場條件須完全相同
rp = pd.read_parquet; pd.read_parquet = lambda f, **k: (lambda d: d[d['date' if 'date' in d else '日期'] <= 20210630])(rp(f, **k))
q = core.load(); pd.read_parquet = rp; D = [d for d in q.days if d >= 20210101]
bad = {k: int((~np.isclose(p.f[k].loc[D, q.codes], q.f[k].loc[D], equal_nan=True)).sum()) for k in F9}; bad['cond'] = int((p.cond.loc[D, q.codes] != q.cond.loc[D]).sum().sum())
print('截斷重算不一致數', bad)
# 2 籌碼特徵延後一日
e2 = ev.copy()
for k in core.F4: e2[k] = p.f[k].shift(1).values[ev.t, ev.s]
show('籌碼延後一日', e2)
# 3 開盤漲停買不到
prev = p.cf.shift(1).values[ev.ein, ev.s]; lim = (ev.pin.values / prev - 1) >= .095; print('開盤近漲停的訊號', int(lim.sum()), '/', len(ev)); show('排除開盤漲停', ev, mask=~lim)
# 4 另加單邊 0.1% 滑價
core.BUY += .001; core.SELL += .001; e4 = core.events(p, .05, (60,)); show('單邊加 0.1% 滑價', e4)
