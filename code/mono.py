"""v3 / v6：月頻（每 20 交易日）橫截面排序引擎。T 日收盤後排序，T+1 開盤成交；買前 N 名、已持股留在前 B 名內續抱；入選者等權。
報酬拆成「前收→今開」與「今開→今收」，換股日的舊持股吃前段、新持股吃後段。持股若下市：最後交易日收盤以收盤價賣出。"""
import numpy as np, pandas as pd
import core

FREQ = 20

def panel(p):
    U = p.uni & p.close.notna(); rk = lambda x: x.where(U).rank(axis=1, pct=True)
    cf, ret = p.cf, p.ret; hi60 = cf.rolling(60).max(); vk = p.vol.fillna(0)
    raw = {'ret_5d': cf.pct_change(5), 'ret_20d': cf.pct_change(20), 'ret_60d': cf.pct_change(60), 'ret_120d': cf.pct_change(120),
           'dist_high_60d': cf / hi60 - 1, 'vol_20d': ret.rolling(20).std(), 'vol_60d': ret.rolling(60).std(),
           'vol_ratio_5_60': ret.rolling(5).std() / ret.rolling(60).std(), 'trend_quality_20d': ret.rolling(20).mean() / ret.rolling(20).std(),
           'volume_ratio_20d': vk / vk.shift(1).rolling(20).mean()}
    feats = {k: rk(v) for k, v in raw.items()}
    # 標籤：T+1 開盤 → T+21 開盤 報酬，減去同日池內中位數
    O = p.open.ffill(); fwd = O.shift(-(FREQ + 1)) / O.shift(-1) - 1
    gone = p.close.shift(-(FREQ + 1)).isna() & p.close.notna()           # 期間內下市：以最後收盤近似
    lastc = p.cf.shift(-(FREQ)); fwd = fwd.where(~gone, lastc / O.shift(-1) - 1)
    fwd = fwd.where(U); lab = fwd.sub(fwd.median(axis=1), axis=0)
    return U, feats, raw, fwd, lab

def rebal_days(p, start=20150101):
    D = p.days.values; i0 = np.searchsorted(D, start); return list(range(i0, len(D) - 1, FREQ))

def make_rows(p, U, feats, fwd, lab, days_idx):
    """每個排序日 × 池內股票 一列。exit_date = 標籤結束日（T+21），供 purge 用。"""
    rows = []; F = list(feats); D = p.days.values; N = len(D)
    for t in days_idx:
        s = np.flatnonzero(U.values[t])
        e = min(t + FREQ + 1, N - 1)
        d = pd.DataFrame({'t': t, 's': s, 'date': D[t], 'exit_date': D[e] if t + FREQ + 1 < N else 99999999, 'eout': e if t + FREQ + 1 < N else -1,
                          'net': lab.values[t, s], 'fwd': fwd.values[t, s]})
        for k in F: d[k] = feats[k].values[t, s]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

def fit_lgbm(df, F, years=range(2019, 2024), seed=0):
    import lightgbm as lgb
    sc = np.full(len(df), np.nan); info = []
    for Y in years:
        s0 = Y * 10000 + 101; tr = np.flatnonzero((df.exit_date.values < s0) & ~np.isnan(df.net.values)); te = np.flatnonzero(df.date.values // 10000 == Y)
        m = lgb.LGBMRegressor(max_depth=3, num_leaves=7, min_child_samples=100, n_estimators=300, learning_rate=0.03, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(df[F].values[tr], df.net.values[tr]); sc[te] = m.predict(df[F].values[te])
        info.append(dict(year=Y, n_train=len(tr), model=m, imp=dict(zip(F, m.feature_importances_ / m.feature_importances_.sum()))))
    return sc, info

def backtest(p, score_by_t, top=30, buf=60, overlay=None, start=20190101, end=20231231, costs=True):
    """score_by_t：{t: pd.Series(score, index=s)}；overlay：bool 陣列（True=空頭，目標曝險 50%），依排序日 T 判斷。"""
    buy, sell = (core.BUY, core.SELL) if costs else (0., 0.)
    D = p.days.values; N = len(D); a, b = np.searchsorted(D, start), np.searchsorted(D, end, 'right')
    O, C = p.open.values, p.cf.values; Craw = p.close.values; nS = len(p.codes)
    lastv = np.array([np.flatnonzero(~np.isnan(Craw[:, s]))[-1] if (~np.isnan(Craw[:, s])).any() else -1 for s in range(nS)])
    dead_on = {}
    for s in np.flatnonzero(lastv < N - 20): dead_on.setdefault(lastv[s], []).append(s)
    pos = np.zeros(nS); cash = 1.; nav = 1.; rets, T, Cc, ex = [], 0., 0., []
    trade_on = {t + 1: t for t in score_by_t}
    rr = lambda x, y: np.where(np.isnan(x / y), 1., x / y)
    for d in range(a, b):
        if d in trade_on:
            pos = pos * rr(O[d], C[d-1]); nav_o = cash + pos.sum(); t = trade_on[d]
            sc = score_by_t[t].dropna().sort_values(ascending=False); rank = pd.Series(np.arange(1, len(sc) + 1), index=sc.index)
            ok = ~np.isnan(Craw[d]) & ~np.isnan(p.open.values[d]); held = np.flatnonzero(pos > 0)
            keep = [s for s in held if s in rank.index and rank[s] <= buf and ok[s]]
            new = [s for s in sc.index if s not in keep and ok[s] and s not in held][:max(top - len(keep), 0)]
            sel = keep + new; tgt = np.zeros(nS); stuck = [s for s in held if not ok[s]]; tgt[stuck] = pos[stuck]
            if sel: tgt[sel] = (nav_o - tgt.sum()) * (0.5 if (overlay is not None and overlay[t]) else 1.) / len(sel)
            dv = tgt - pos; bb, ss = dv.clip(0).sum(), (-dv).clip(0).sum(); c = bb * buy + ss * sell
            T += (bb + ss) / nav_o; Cc += c / nav_o; cash = nav_o - tgt.sum() - c; pos = tgt * rr(C[d], O[d])
        else:
            pos = pos * rr(C[d], C[d-1])
        for s in dead_on.get(d, []):
            if pos[s] > 0: v = pos[s]; cash += v * (1 - sell); Cc += v * sell / nav; T += v / nav; pos[s] = 0.
        new_nav = cash + pos.sum(); rets.append(new_nav / nav - 1); ex.append(pos.sum() / new_nav); nav = new_nav
    r = np.array(rets); return dict(eq=pd.Series(np.cumprod(1 + r), index=D[a:b]), ret=r, turn=T, cost=Cc, ex=np.mean(ex), tl=())
