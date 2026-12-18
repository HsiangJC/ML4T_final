"""共用：PIT 選股池、特徵、事件(含移動停損出場)、組合回測、指標。所有訊號用 T 日收盤後資料，T+1 開盤成交。"""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.join(HERE, 'cache')
BUY, SELL = 0.001425, 0.001425 + 0.003
F5 = ['ts_vol_zscore', 'cs_vol_pct', 'vol_slope_5_60', 'ret_20d_cs_rank', 'mkt_dist_ma60']
F4 = ['inst_net_20d_cs_rank', 'trust_net_20d_cs_rank', 'margin_chg_20d_cs_rank', 'dt_ratio_20d_cs_rank']

class Panel: pass

def load(cache=CACHE, max_date=20240101):
    """預設只讀驗證期 cache；holdout_run.py 才會傳 holdout cache 與較晚的 max_date。"""
    p = Panel(); px = pd.read_parquet(os.path.join(cache, 'px.parquet')); assert px.date.max() < max_date
    w = lambda c: px.pivot(index='date', columns='code', values=c)
    p.close, p.open, p.vol, p.mcap, p.mkt = w('close'), w('open'), w('vol_k'), w('mcap'), w('mkt')
    p.days, p.codes = p.close.index, p.close.columns
    # 選股池：每季第一個交易日起，用「前一季最後交易日」的市值，取上市(TSE)前 300 大
    q = pd.Series((p.days // 10000) * 10 + ((p.days // 100 % 100) - 1) // 3, index=p.days)
    p.uni = pd.DataFrame(False, index=p.days, columns=p.codes)
    starts = np.flatnonzero(q.values[1:] != q.values[:-1]) + 1; p.qstart = [p.days[i] for i in starts if p.days[i] > 20150101]
    for n, i in enumerate(starts):
        m = p.mcap.iloc[i-1].where(p.mkt.iloc[i-1] == 'TSE').nlargest(300).index
        j = starts[n+1] if n+1 < len(starts) else len(p.days)
        p.uni.iloc[i:j, p.codes.get_indexer(m)] = True
    U = p.uni & p.close.notna(); rk = lambda x: x.where(U).rank(axis=1, pct=True)
    ret = p.close.ffill().pct_change(fill_method=None).where(p.close.notna())
    p.ret = ret; sig = ret.rolling(20, min_periods=20).std(); mu, sd = sig.shift(1).rolling(60).mean(), sig.shift(1).rolling(60).std()   # 「過去」60 日，不含當日
   
    p.sig = sig; z = (sig - mu) / sd; pct = rk(sig)
    idx = (1 + ret.where(p.uni.shift(1, fill_value=False)).mean(axis=1).fillna(0)).cumprod()
    p.cond = U & (z >= -0.5) & (z < 0) & (pct >= .35) & (pct <= .50) & sig.lt(sig.where(U).mean(axis=1), axis=0)
    cf = p.close.ffill(); p.cf = cf
    p.ma = {n: p.close > cf.rolling(n).mean() for n in (20, 60)}
    bc = lambda s: pd.DataFrame(np.repeat(s.values[:, None], len(p.codes), 1), index=p.days, columns=p.codes)
    f = {'ts_vol_zscore': z, 'cs_vol_pct': pct, 'vol_slope_5_60': ret.rolling(5).std() / ret.rolling(60).std(),
         'ret_20d_cs_rank': rk(cf.pct_change(20)), 'mkt_dist_ma60': bc(idx / idx.rolling(60).mean() - 1)}
    p.ret20, p.ret60 = cf.pct_change(20), cf.pct_change(60)
    # 籌碼
    def ch(n, c):
        d = pd.read_parquet(os.path.join(cache, n + '.parquet')).rename(columns={'代碼': 'code', '日期': 'date'}); assert d.date.max() < max_date
        return d.pivot(index='date', columns='code', values=c).reindex(index=p.days, columns=p.codes)
    listed = p.mkt.isin(['TSE'])                                     # 上市但 T86 沒列 = 當日無法人買賣 → 0；其餘保留缺值
    v20 = p.vol.fillna(0).rolling(20).sum() * 1000
    for k, c in (('inst_net_20d_cs_rank', '三大法人買賣超'), ('trust_net_20d_cs_rank', '投信買賣超')):
        x = ch('inst', c); x = x.mask(x.isna() & (listed | p.close.isna()), 0)
        f[k] = rk(x.rolling(20, min_periods=20).sum() / v20.where(v20 > 0))
    bal, lim = ch('mar', '融資餘額'), ch('mar', '融資限額')
    f['margin_chg_20d_cs_rank'] = rk((bal - bal.shift(20)) / lim.where(lim > 0))
    dr = ch('dt', 'dt_vol_k') / p.vol.where(p.vol > 0); f['dt_ratio_20d_cs_rank'] = rk(dr.rolling(20, min_periods=10).mean())
    p.f = f
    return p

def events(p, r, ma):
    """每個 (T, 股票) 進場訊號 → 一列事件，含特徵、進出場日與淨報酬。未平倉者 exit=-1。"""
    c = p.cond.copy()
    for n in ma: c &= p.ma[n]
    t, s = np.nonzero(c.values & (p.days.values >= 20150101)[:, None])
    O, C = p.open.values, p.close.values; tr = (~np.isnan(O)) & (p.vol.fillna(0).values > 0); N = len(p.days)
    rows = []; traded = {}
    for a, b in zip(t, s):
        if a + 1 >= N or not tr[a+1, b]: continue                    # T+1 沒有成交 → 放棄
        if b not in traded: traded[b] = np.flatnonzero(tr[:, b])
        d = traded[b]; i = np.searchsorted(d, a + 1); cl = C[d[i:], b]
        hit = np.flatnonzero(cl <= np.maximum.accumulate(cl) * (1 - r)); gone = d[-1] < N - 20
        if len(hit) and i + hit[0] + 1 < len(d): e = d[i + hit[0] + 1]; xp = O[e, b]; k = 0
        elif gone: e = d[-1]; xp = C[e, b]; k = 1                      # 下市：最後交易日收盤
        else: e, xp, k = -1, np.nan, 0
        rows.append((a, b, a + 1, e, k, O[a+1, b], xp, hit[0] + d[i] if len(hit) else -1))
    ev = pd.DataFrame(rows, columns=['t', 's', 'ein', 'eout', 'delist', 'pin', 'pout', '_']).drop(columns='_')
    ev['net'] = ev.pout * (1 - SELL) / (ev.pin * (1 + BUY)) - 1
    for k, v in p.f.items(): ev[k] = v.values[ev.t, ev.s]
    ev['ret60'] = p.ret60.values[ev.t, ev.s]; ev['ret20'] = p.ret20.values[ev.t, ev.s]
    ev['date'] = p.days.values[ev.t]; ev['exit_date'] = np.where(ev.eout >= 0, p.days.values[ev.eout], 99999999)
    return ev

def backtest(p, ev, pri, K=10, start=20190101, end=20231231, costs=True, split_cap=None):
    """ev：允許進場的事件；pri：同日競爭空位時的優先序(大者先)。
    split_cap：不限槽位、不排序；當日全部訊號平分可用現金，單檔上限 split_cap。"""
    buy, sell = (BUY, SELL) if costs else (0, 0)
    D = p.days.values; a, b = np.searchsorted(D, start), np.searchsorted(D, end, 'right'); CF = p.cf.values
    o = ev.assign(pri=np.asarray(pri)); o = o[(o.ein >= a) & (o.ein < b)].sort_values(['ein', 'pri'], ascending=[True, False], kind='stable')
    by = {k: g for k, g in zip(*np.unique(o.ein, return_index=True))}; A = o[['ein', 's', 'eout', 'delist', 'pin', 'pout', 'net', 't']].values
    cash, pos, eq, prev, traded, cost, ex, tl = 1., {}, [], 1., 0., 0., [], []; wts = []
    def close_(s):
        nonlocal cash, traded, cost
        sh, x = pos.pop(s); v = sh * x[5]; cash += v * (1 - sell); traded += v / prev; cost += v * sell / prev; tl.append(x)
    for d in range(a, b):
        held = set(pos)
        for s in [s for s, (sh, x) in pos.items() if x[2] == d and not x[3]]: close_(s)
        i = by.get(d)
        if split_cap and i is not None:
            xs = []
            while i < len(A) and A[i, 0] == d:
                if A[i, 1] not in held: xs.append(A[i])
                i += 1
            amt = min(prev * split_cap, cash / (1 + buy) / len(xs)) if xs else 0
            if amt > 1e-9:
                for x in xs: pos[x[1]] = (amt / x[4], x); wts.append(amt / prev)
                cash -= len(xs) * amt * (1 + buy); traded += len(xs) * amt / prev; cost += len(xs) * amt * buy / prev
            i = None
        while i is not None and i < len(A) and A[i, 0] == d and len(pos) < K:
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
                                  turn=traded, cost=cost, ex=np.mean(ex), tl=np.array(tl), wts=np.array(wts))

def sharpe(r): return r.mean() / r.std(ddof=1) * np.sqrt(252)
def mdd(r): e = np.r_[1., np.cumprod(1 + r)]; return (e / np.maximum.accumulate(e) - 1).min()
def stats(b):
    r = b['ret']; y = len(r) / 252; o = dict(sharpe=sharpe(r), cagr=np.prod(1 + r) ** (1 / y) - 1, mdd=mdd(r), vol=r.std(ddof=1) * 252 ** .5, turn=b['turn'] / y, cost=b['cost'] / y, expo=b['ex'])
    if len(b.get('tl', ())):
        n = b['tl'][:, 6].astype(float); h = (b['tl'][:, 2] - b['tl'][:, 0]).astype(float)
        o.update(trades=len(n), win=(n > 0).mean(), payoff=n[n > 0].mean() / -n[n <= 0].mean(), avg=n.mean(), hold=h.mean())
    return o

def passive(p, start=20190101, end=None):
    """每季初重設為等權 300 檔；下市者當季剩餘期間留現金。"""
    D = p.days.values; a = np.searchsorted(D, start); R = p.cf.pct_change(fill_method=None).fillna(0).values; U = p.uni.values
    w = np.zeros(len(p.codes)); e, pr, rets, T, Cc = 1., 1., [], 0., 0.
    b_ = len(D) if end is None else np.searchsorted(D, end, 'right')
    for d in range(a, b_):
        g = (w * R[d]).sum(); w = w * (1 + R[d]); c = 0
        tot = 1 + g; w /= tot
        if D[d] in p.qstart or d == a:
            n = U[d] / U[d].sum(); dn = n - w; b, s = dn.clip(0).sum(), (-dn).clip(0).sum(); c = b * BUY + s * SELL; T += b + s; Cc += c; w = n
        rets.append(tot * (1 - c) - 1)
    return dict(ret=np.array(rets), turn=T, cost=Cc, ex=1., tl=())
