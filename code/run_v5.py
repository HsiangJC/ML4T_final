"""版本 5（ML4T 到底還要幾版.md）：A 純規則 / B Ridge 剔除最差 25% / C Ridge 部位縮放 1.0x/0.5x。K=10。不跑 holdout。"""
import os, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v5'); K = 10
p, ev = vs.setup(); F = core.F5
sc, ok, med, models = vs.walk(ev, F, kind='ridge')
v = rk.signal_sample(ev); B = core.backtest
mult = np.where(med, 1., .5)
fns = {'被動等權300': lambda c: core.passive(p),
       'B：Ridge 濾網（剔除最差 25%）': lambda c: B(p, ev[ok], sc[ok], K=K, costs=c),
       'A：純規則 1A': lambda c: B(p, ev, ev.ret20.values, K=K, costs=c),
       'C：Ridge 部位縮放 1.0x/0.5x': lambda c: vs.sized(p, ev, ev.ret20.values, mult, K=K, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v5', '雙維度波動：A 規則 / B Ridge 濾網 / C 部位縮放', p, fns, 'B：Ridge 濾網（剔除最差 25%）', 'A：純規則 1A',
                 {'B：Ridge 濾網（剔除最差 25%）': sc, 'A：純規則 1A': ev.ret20.values}, v, ev, F, lambda f: '量價', lambda: vs.perm(ev, F, models, v), OUT, trials, overlay='C：Ridge 部位縮放 1.0x/0.5x')
for k in ['B：Ridge 濾網（剔除最差 25%）', 'C：Ridge 部位縮放 1.0x/0.5x']: print(k, {a: round(float(b), 3) for a, b in core.stats(res['R'][k]).items()})
