"""版本 9（ML4T希望真真是最後了.md）：定案 1A 純規則（K=20, 低波優先）。holdout 不跑，只做 2019–2023 的重現、成本/滑價敏感度與指南要求的驗證期產出；
1B+（K=20）依文件列為附錄 ML 對照。"""
import os, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v9')
p, ev = vs.setup(); F9 = core.F5 + core.F4
s9, o9, _, m9 = vs.walk(ev, F9); v = rk.signal_sample(ev); B = core.backtest; lv = ev.lowvol.values
def slip(c):
    b0, s0 = core.BUY, core.SELL; core.BUY, core.SELL = b0 + .001, s0 + .001
    try: return B(p, ev, lv, K=20, costs=c)
    finally: core.BUY, core.SELL = b0, s0
fns = {'被動等權300': lambda c: core.passive(p),
       '1A 純規則（K=20，定案）': lambda c: B(p, ev, lv, K=20, costs=c),
       '1B+（K=20，附錄 ML 對照）': lambda c: B(p, ev[o9], s9[o9], K=20, costs=c),
       '1A＋單邊 0.1% 滑價': slip}
r = fns['1A 純規則（K=20，定案）'](True); assert abs(core.sharpe(r['ret']) - 1.4105340876866201) < 1e-9; print('重現檢查通過：1A K=20 淨 Sharpe 1.41 與路線 B 一致')
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k not in ('被動等權300', '1A＋單邊 0.1% 滑價')]
rk.analyze('v9', '定案 1A（K=20）驗證期產出', p, fns, '1A 純規則（K=20，定案）', '1B+（K=20，附錄 ML 對照）',
           {'1A 純規則（K=20，定案）': lv, '1B+（K=20，附錄 ML 對照）': s9}, v, ev, F9, lambda f: '籌碼' if f in core.F4 else '量價',
           lambda: vs.perm(ev, F9, m9, v), OUT, trials, overlay='1A＋單邊 0.1% 滑價')
