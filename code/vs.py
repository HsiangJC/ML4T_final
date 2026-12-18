"""v4–v10：雙維度波動（1A 系列）共用。事件、出場、成本全部沿用 core.py（r=5%、收盤>60MA、移動停損、T+1 開盤）。"""
import numpy as np, pandas as pd
import core
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
YEARS = range(2019, 2024)

def setup(**kw):
    p = core.load(**kw); ev = core.events(p, .05, (60,))
    cf, ret = p.cf, p.ret
    extra = {'ret_5d': cf.pct_change(5), 'ret_20d': cf.pct_change(20), 'ret_60d': cf.pct_change(60), 'dist_ma20': cf / cf.rolling(20).mean() - 1,
             'volume_ratio_20d': p.vol.fillna(0) / p.vol.fillna(0).shift(1).rolling(20).mean()}
    for k, v in extra.items(): ev[k] = v.values[ev.t, ev.s]
    ev['lowvol'] = -p.sig.values[ev.t, ev.s]
    return p, ev

def walk(ev, feats, kind='ridge', dedup=True, q=.25):
    """逐年擴張視窗；訓練只用 exit_date < 驗證年起始日。ridge：預測淨報酬（5–95% 截尾），門檻 = 訓練預測的 q 分位；
    logit：預測 P(淨報酬>0)，門檻固定 0.5。回傳 score、ok、models。"""
    X = ev[feats].fillna(.5).values; y = ev.net.values; d = ev.date.values; x = ev.exit_date.values
    score = np.full(len(ev), np.nan); ok = np.zeros(len(ev), bool); med = np.zeros(len(ev), bool); models = {}
    for Y in YEARS:
        s0 = Y * 10000 + 101; tr = np.flatnonzero(x < s0); te = np.flatnonzero((x >= 0) & (d // 10000 == Y))
        if Y == 2019: te = np.r_[np.flatnonzero((d < s0) & (d >= 20181201)), te]
        if dedup: tr = tr[~ev.iloc[tr].duplicated(['s', 'eout']).values]
        if kind == 'ridge':
            yt = np.clip(y[tr], *np.quantile(y[tr], [.05, .95])); m = make_pipeline(StandardScaler(), Ridge(alpha=100.)).fit(X[tr], yt)
            score[te] = m.predict(X[te]); ptr = m.predict(X[tr]); ok[te] = score[te] >= np.quantile(ptr, q); med[te] = score[te] >= np.median(ptr)
        else:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(X[tr], (y[tr] > 0).astype(int))
            score[te] = m.predict_proba(X[te])[:, 1]; ok[te] = score[te] > .5; med[te] = score[te] >= np.median(m.predict_proba(X[tr])[:, 1])
        models[Y] = m
    return score, ok, med, models

def perm(ev, feats, models, v, kind='ridge', n=50, seed=11):
    rng = np.random.default_rng(seed); X = ev[feats].fillna(.5).values; ix = v.index.values; y = ev.net.values[ix]; yr = ev.date.values[ix] // 10000
    yr = np.where(yr < 2019, 2019, yr)
    def sc(Xm):
        s = np.full(len(ix), np.nan)
        for Y, m in models.items():
            k = yr == Y; s[k] = m.predict(Xm[ix[k]]) if kind == 'ridge' else m.predict_proba(Xm[ix[k]])[:, 1]
        return s
    base = pd.Series(sc(X)).corr(pd.Series(y), method='spearman'); out = []
    for j, f in enumerate(feats):
        dr = []
        for _ in range(n):
            Xp = X.copy(); Xp[ix, j] = X[rng.permutation(ix), j]; dr.append(base - pd.Series(sc(Xp)).corr(pd.Series(y), method='spearman'))
        coef = np.mean([m[-1].coef_.ravel()[j] for m in models.values()])
        out.append(dict(feature=f, ic_drop=np.mean(dr), ic_drop_sd=np.std(dr), std_coef=coef))
    return pd.DataFrame(out).sort_values('ic_drop', ascending=False).assign(base_ic=base)

def sized(p, ev, pri, mult, K=10, start=20190101, end=20231231, costs=True):
    """部位縮放版：每筆進場金額 = 基準 1/K × mult（mult ∈ {1, 0.5}）。其餘與 core.backtest 相同。"""
    buy, sell = (core.BUY, core.SELL) if costs else (0, 0)
    D = p.days.values; a, b = np.searchsorted(D, start), np.searchsorted(D, end, 'right'); CF = p.cf.values
    o = ev.assign(pri=np.asarray(pri), mu=np.asarray(mult)); o = o[(o.ein >= a) & (o.ein < b)].sort_values(['ein', 'pri'], ascending=[True, False], kind='stable')
    by = {k: g for k, g in zip(*np.unique(o.ein, return_index=True))}; A = o[['ein', 's', 'eout', 'delist', 'pin', 'pout', 'net', 't', 'mu']].values
    cash, pos, eq, prev, traded, cost, ex, tl = 1., {}, [], 1., 0., 0., [], []
    def close_(s):
        nonlocal cash, traded, cost
        sh, x = pos.pop(s); v = sh * x[5]; cash += v * (1 - sell); traded += v / prev; cost += v * sell / prev; tl.append(x[:8])
    for d in range(a, b):
        held = set(pos)
        for s in [s for s, (sh, x) in pos.items() if x[2] == d and not x[3]]: close_(s)
        i = by.get(d)
        while i is not None and i < len(A) and A[i, 0] == d and len(pos) < K:
            x = A[i]; i += 1
            if x[1] in held or x[1] in pos: continue
            amt = min(prev / K * x[8], cash / (1 + buy))
            if amt <= 1e-9: break
            pos[x[1]] = (amt / x[4], x); cash -= amt * (1 + buy); traded += amt / prev; cost += amt * buy / prev
        val = sum(sh * CF[d, int(s)] for s, (sh, x) in pos.items())
        for s in [s for s, (sh, x) in pos.items() if x[2] == d and x[3]]:
            val -= pos[s][0] * CF[d, int(s)]; close_(s)
        e = cash + val; eq.append(e); ex.append(val / e); prev = e
    eq = np.array(eq); return dict(eq=pd.Series(eq, index=D[a:b]), ret=np.diff(np.r_[1., eq]) / np.r_[1., eq[:-1]], turn=traded, cost=cost, ex=np.mean(ex), tl=np.array(tl))
