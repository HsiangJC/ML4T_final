"""版本 2（ML4T final project.md）：創 20 日新高候選池 → RF 依時間序列＋橫截面特徵排序取前 K；另測 Risk Overlay。驗證期 2019–2023，不跑 holdout。"""
import os, numpy as np, pandas as pd
import core, nh, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v2'); K = 10
p = core.load(); ts, cs, cond, mx, bull = nh.features(p)
TS = ['ts_vol_z', 'vol_slope_5_60', 'ret_quality_20', 'nh_margin', 'dist_ma10', 'dist_ma60', 'vol_ratio_20']
CS = ['cs_ret20_rank', 'cs_vol_pct', 'cs_volsurge_rank', 'cs_excess_rank']
F = TS + CS
ev = nh.events(p, cond, mx, {**ts, **cs})
calm = (ev.ts_vol_z < 0).values
sc, ok, info = nh.fit_tree(ev, F)
v = rk.signal_sample(ev)
kday = np.where(bull.values, K, K // 2)                        # Risk overlay：EW 300 指數 < 60MA 時，持股上限降為一半
fns = {'被動等權300': lambda c: core.passive(p),
       'ML 主模型（RF 排序 Top-K）': lambda c: nh.backtest(p, ev, sc, K=K, costs=c),
       '非 ML（新高＋波動濾網）': lambda c: nh.backtest(p, ev[calm], ev.ret_20.values[calm], K=K, costs=c),
       'ML＋Risk overlay': lambda c: nh.backtest(p, ev, sc, K=K, kday=kday, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v2', '創新高候選池 + RF 時間序列＋橫截面排序 + Risk overlay', p, fns, 'ML 主模型（RF 排序 Top-K）', '非 ML（新高＋波動濾網）',
                 {'ML 主模型（RF 排序 Top-K）': sc, '非 ML（新高＋波動濾網）': np.where(calm, ev.ret_20.values, np.nan)}, v, ev, F,
                 lambda f: '時間序列' if f in TS else '橫截面', lambda: nh.perm_importance(ev, F, info, v), OUT, trials, overlay='ML＋Risk overlay')
print('空頭日比例', 1 - bull[p.days >= 20190101].mean())
