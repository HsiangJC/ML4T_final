"""版本 8（到底要幾個.md，路線 B）：B1 = K=20（1A 低波優先 / 1B / 1B+ 依分數）；B2 = 不限槽位、當日平分、單檔上限 5%。不跑 holdout。"""
import os, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v8')
p, ev = vs.setup(); F9 = core.F5 + core.F4
s1, o1, _, m1 = vs.walk(ev, core.F5); s9, o9, _, m9 = vs.walk(ev, F9); v = rk.signal_sample(ev); B = core.backtest; lv = ev.lowvol.values
fns = {'被動等權300': lambda c: core.passive(p),
       'B1 1B+（K=20）': lambda c: B(p, ev[o9], s9[o9], K=20, costs=c),
       'B1 1A 低波優先（K=20）': lambda c: B(p, ev, lv, K=20, costs=c),
       'B1 1B（K=20）': lambda c: B(p, ev[o1], s1[o1], K=20, costs=c),
       'B2 1A（不限槽位）': lambda c: B(p, ev, np.zeros(len(ev)), split_cap=.05, costs=c),
       'B2 1B+（不限槽位）': lambda c: B(p, ev[o9], np.zeros(o9.sum()), split_cap=.05, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
rk.analyze('v8', '路線 B：K=20 與不限槽位', p, fns, 'B1 1B+（K=20）', 'B1 1A 低波優先（K=20）',
           {'B1 1B+（K=20）': s9, 'B1 1A 低波優先（K=20）': lv, 'B1 1B（K=20）': s1}, v, ev, F9, lambda f: '籌碼' if f in core.F4 else '量價',
           lambda: vs.perm(ev, F9, m9, v), OUT, trials, overlay='B2 1B+（不限槽位）')
