"""版本 7（ML4T希望真的是最最後一版.md）：1A / 1B（量價 5 特徵）/ 1B+（＋籌碼 4 特徵），K=10，Ridge 剔除最差 25%。不跑 holdout。"""
import os, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v7'); K = 10
p, ev = vs.setup(); F9 = core.F5 + core.F4
s1, o1, _, m1 = vs.walk(ev, core.F5); s9, o9, _, m9 = vs.walk(ev, F9); v = rk.signal_sample(ev); B = core.backtest
fns = {'被動等權300': lambda c: core.passive(p),
       '1B+：量價＋籌碼 Ridge': lambda c: B(p, ev[o9], s9[o9], K=K, costs=c),
       '1A：純規則': lambda c: B(p, ev, ev.ret20.values, K=K, costs=c),
       '1B：量價 Ridge': lambda c: B(p, ev[o1], s1[o1], K=K, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
rk.analyze('v7', '1A / 1B / 1B+ 籌碼增量（K=10）', p, fns, '1B+：量價＋籌碼 Ridge', '1A：純規則',
           {'1B+：量價＋籌碼 Ridge': s9, '1A：純規則': ev.ret20.values, '1B：量價 Ridge': s1}, v, ev, F9, lambda f: '籌碼' if f in core.F4 else '量價',
           lambda: vs.perm(ev, F9, m9, v), OUT, trials, overlay='1B：量價 Ridge')
