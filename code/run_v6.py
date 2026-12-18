"""版本 6（ML4T 希望是最後一版.md）：主推 1A＋1B（Ridge 濾網, K=10），備選方案 2 月頻動能＋低波規則。不跑 holdout。"""
import os, numpy as np, pandas as pd, core, vs, mono, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v6'); K = 10
p, ev = vs.setup(); F = core.F5
sc, ok, med, models = vs.walk(ev, F); v = rk.signal_sample(ev); B = core.backtest
U, feats, raw, fwd, lab = mono.panel(p); df = mono.make_rows(p, U, feats, fwd, lab, mono.rebal_days(p))
rule = pd.Series((0.5 * df.ret_60d + 0.5 * (1 - df.vol_60d)).values, index=df.index)
S_rule = {t: pd.Series(rule[g.index].values, index=g.s.values) for t, g in df.groupby('t') if p.days[t] >= 20181201}
fns = {'被動等權300': lambda c: core.passive(p),
       '1B：雙維度波動＋Ridge 濾網': lambda c: B(p, ev[ok], sc[ok], K=K, costs=c),
       '1A：雙維度波動純規則': lambda c: B(p, ev, ev.ret20.values, K=K, costs=c),
       '方案 2：月頻動能＋低波規則': lambda c: mono.backtest(p, S_rule, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
rk.analyze('v6', '主推 1A＋1B，備選月頻動能＋低波', p, fns, '1B：雙維度波動＋Ridge 濾網', '1A：雙維度波動純規則',
           {'1B：雙維度波動＋Ridge 濾網': sc, '1A：雙維度波動純規則': ev.ret20.values}, v, ev, F, lambda f: '量價', lambda: vs.perm(ev, F, models, v), OUT, trials, overlay='方案 2：月頻動能＋低波規則')
