"""v1 / v2：創 20 日新高 + 波動濾網 + 樹模型。共用 core.load() 的 PIT 選股池、價格與成本。
出場（兩版一致，原文件未給參數，以下為補上的設定）：收盤跌破 20MA、或收盤較進場價跌 10%、或持有滿 20 個交易日，
三者先到者於下一交易日開盤賣出；持有期間下市 → 最後交易日收盤結算。"""
import numpy as np, pandas as pd
import core

H, STOP, MA_EXIT = 20, .10, 20

def features(p):
    U = p.uni & p.close.notna(); rk = lambda x: x.where(U).rank(axis=1, pct=True)
    cf, ret = p.cf, p.ret
    sig = p.sig; mu60, sd60 = sig.shift(1).rolling(60).mean(), sig.shift(1).rolling(60).std()
    prev_hi = cf.shift(1).rolling(20, min_periods=20).max()
    vk = p.vol.fillna(0); vr = vk / vk.shift(1).rolling(20).mean()
    idx = (1 + ret.where(p.uni.shift(1, fill_value=False)).mean(axis=1).fillna(0)).cumprod()
    r20 = cf.pct_change(20); m20 = ret.rolling(20).mean(); s20 = ret.rolling(20).std()
    ts = {'ts_vol_z': (sig - mu60) / sd60, 'vol_slope_5_60': ret.rolling(5).std() / ret.rolling(60).std(),
          'ret_quality_20': m20 / s20, 'ret_20': r20, 'nh_margin': cf / prev_hi - 1,
          'dist_ma10': cf / cf.rolling(10).mean() - 1, 'dist_ma60': cf / cf.rolling(60).mean() - 1, 'vol_ratio_20': vr}
    exc = r20.sub(idx.pct_change(20), axis=0)
    cs = {'cs_ret20_rank': rk(r20), 'cs_vol_pct': rk(sig), 'cs_volsurge_rank': rk(vr), 'cs_excess_rank': rk(exc)}
    newhigh = U & (cf > prev_hi) & p.close.notna()
    ma_exit = p.close < cf.rolling(MA_EXIT).mean()
    mkt_bull = pd.Series(idx / idx.rolling(60).mean() - 1 >= 0, index=p.days)
    return ts, cs, newhigh, ma_exit, mkt_bull

def events(p, cond, ma_exit, feats):
    t, s = np.nonzero(cond.values & (p.days.values >= 20150101)[:, None])
    O, C, MX = p.open.values, p.close.values, ma_exit.values; tr = (~np.isnan(O)) & (p.vol.fillna(0).values > 0); N = len(p.days)
    rows, traded = [], {}
    for a, b in zip(t, s):
        if a + 1 >= N or not tr[a+1, b]: continue
        if b not in traded: traded[b] = np.flatnonzero(tr[:, b])
        d = traded[b]; i = np.searchsorted(d, a + 1); pin = O[d[i], b]; w = d[i:i+H]
        trig = np.flatnonzero(MX[w, b] | (C[w, b] <= pin * (1 - STOP)))
        j = i + (trig[0] + 1 if len(trig) else H)                 # 出場日在 d 中的位置
        gone = d[-1] < N - 20
        if j < len(d): e = d[j]; xp = O[e, b]; k = 0
        elif gone: e = d[-1]; xp = C[e, b]; k = 1
        else: e, xp, k = -1, np.nan, 0
        rows.append((a, b, a + 1, e, k, pin, xp))
    ev = pd.DataFrame(rows, columns=['t', 's', 'ein', 'eout', 'delist', 'pin', 'pout'])
    ev['net'] = ev.pout * (1 - core.SELL) / (ev.pin * (1 + core.BUY)) - 1
    for k, v in feats.items(): ev[k] = v.values[ev.t, ev.s]
    ev['date'] = p.days.values[ev.t]; ev['exit_date'] = np.where(ev.eout >= 0, p.days.values[ev.eout], 99999999)
    return ev

def fit_tree(ev, feats, kind='rf', seed=0, years=range(2019, 2024)):
    """逐年擴張視窗。標籤 = 淨報酬 > 0；成本敏感：樣本權重 = |淨報酬|。訓練只用 exit_date < 驗證年起始日。
    回傳 score（樣本外機率）、ok（score ≥ 訓練集預測的中位數）、info。"""
    from sklearn.ensemble import RandomForestClassifier
    X = ev[feats].values.astype(float); y = (ev.net.values > 0).astype(int); w = np.abs(ev.net.values); d = ev.date.values; x = ev.exit_date.values
    score = np.full(len(ev), np.nan); ok = np.zeros(len(ev), bool); info = []
    for Y in years:
        s0 = Y * 10000 + 101; trn = np.flatnonzero(x < s0); te = np.flatnonzero(d // 10000 == Y)
        if Y == years[0]: te = np.r_[np.flatnonzero((d < s0) & (d >= s0 - 9000) & (x >= s0)), te]
        med = np.nanmedian(X[trn], axis=0); Xt = np.where(np.isnan(X[trn]), med, X[trn]); Xv = np.where(np.isnan(X[te]), med, X[te])
        m = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=200, max_features='sqrt', n_jobs=-1, random_state=seed)
        m.fit(Xt, y[trn], sample_weight=w[trn] / w[trn].mean())
        score[te] = m.predict_proba(Xv)[:, 1]; thr = np.median(m.predict_proba(Xt)[:, 1]); ok[te] = score[te] >= thr
        info.append(dict(year=Y, n_train=len(trn), kept=ok[te].mean(), imp=dict(zip(feats, m.feature_importances_)), model=m, med=med))
    return score, ok, info

def backtest(p, ev, pri, K=10, kday=None, **kw):
    """core.backtest 的包裝；kday：每日新開倉後的持股上限（risk overlay 用）。"""
    if kday is None: return core.backtest(p, ev, pri, K=K, **kw)
    # 逐日上限：把不允許的進場事件剔除，近似「當日持股數超過上限時不開新倉」
    return _bt_kday(p, ev, pri, K, kday, **kw)

def _bt_kday(p, ev, pri, K, kday, start=20190101, end=20231231, costs=True):
    buy, sell = (core.BUY, core.SELL) if costs else (0, 0)
    D = p.days.values; a, b = np.searchsorted(D, start), np.searchsorted(D, end, 'right'); CF = p.cf.values; KD = np.asarray(kday)
    o = ev.assign(pri=np.asarray(pri)); o = o[(o.ein >= a) & (o.ein < b)].sort_values(['ein', 'pri'], ascending=[True, False], kind='stable')
    by = {k: g for k, g in zip(*np.unique(o.ein, return_index=True))}; A = o[['ein', 's', 'eout', 'delist', 'pin', 'pout', 'net', 't']].values
    cash, pos, eq, prev, traded, cost, ex, tl = 1., {}, [], 1., 0., 0., [], []
    def close_(s):
        nonlocal cash, traded, cost
        sh, x = pos.pop(s); v = sh * x[5]; cash += v * (1 - sell); traded += v / prev; cost += v * sell / prev; tl.append(x)
    for d in range(a, b):
        held = set(pos)
        for s in [s for s, (sh, x) in pos.items() if x[2] == d and not x[3]]: close_(s)
        i = by.get(d); lim = int(KD[d - 1]) if d >= 1 else K       # 上限依 T 日（訊號日）大盤狀態
        while i is not None and i < len(A) and A[i, 0] == d and len(pos) < lim:
            x = A[i]; i += 1
            if x[1] in held or x[1] in pos: continue
            amt = min(prev / K, cash / (1 + buy))
            if amt <= 1e-9: break
            pos[x[1]] = (amt / x[4], x); cash -= amt * (1 + buy); traded += amt / prev; cost += amt * buy / prev
        val = sum(sh * CF[d, int(s)] for s, (sh, x) in pos.items())
        for s in [s for s, (sh, x) in pos.items() if x[2] == d and x[3]]:
            val -= pos[s][0] * CF[d, int(s)]; close_(s)
        e = cash + val; eq.append(e); ex.append(val / e); prev = e
    eq = np.array(eq); return dict(eq=pd.Series(eq, index=D[a:b]), ret=np.diff(np.r_[1., eq]) / np.r_[1., eq[:-1]],
                                  turn=traded, cost=cost, ex=np.mean(ex), tl=np.array(tl), wts=np.array([]))

def perm_importance(ev, feats, info, v, n=20, seed=11):
    """在每個 fold 的樣本外事件上打亂單一特徵，看 pooled rank IC 下降多少（模型不重訓）。"""
    rng = np.random.default_rng(seed); X = ev[feats].values.astype(float); idx = v.index.values; y = ev.net.values[idx]; yrs = ev.date.values[idx] // 10000
    def sc(Xm):
        s = np.full(len(idx), np.nan)
        for i in info:
            m_ = yrs == i['year']; Z = Xm[idx[m_]]; Z = np.where(np.isnan(Z), i['med'], Z); s[m_] = i['model'].predict_proba(Z)[:, 1]
        return s
    base = pd.Series(sc(X)).corr(pd.Series(y), method='spearman'); out = []
    for j, f in enumerate(feats):
        dr = []
        for _ in range(n):
            Xp = X.copy(); Xp[idx, j] = X[rng.permutation(idx), j]; dr.append(base - pd.Series(sc(Xp)).corr(pd.Series(y), method='spearman'))
        out.append(dict(feature=f, ic_drop=np.mean(dr), ic_drop_sd=np.std(dr), gini_imp=np.mean([i['imp'][f] for i in info])))
    return pd.DataFrame(out).sort_values('ic_drop', ascending=False).assign(base_ic=base)
