"""版本 1（ML4T_final .md）：創 20 日新高 + 波動率狀態 (μ,σ) + ML 濾網。驗證期 2019–2023，不跑 holdout。"""
import os, sys, numpy as np, pandas as pd
import core, nh, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v1'); K = 10
p = core.load(); ts, cs, cond, mx, bull = nh.features(p)
TS = ['ts_vol_z', 'vol_slope_5_60', 'ret_quality_20', 'ret_20', 'nh_margin', 'dist_ma10', 'dist_ma60', 'vol_ratio_20']
ev = nh.events(p, cond, mx, {**ts, **cs})
calm = (ev.ts_vol_z < 0).values                                   # 非 ML：新高且波動低於自身過去 60 日平均（μ,σ 濾網）
sc, ok, info = nh.fit_tree(ev, TS)
v = rk.signal_sample(ev)
fns = {'被動等權300': lambda c: core.passive(p),
       'ML 主模型（RF 濾網）': lambda c: nh.backtest(p, ev[ok], sc[ok], K=K, costs=c),
       '非 ML（新高＋波動濾網）': lambda c: nh.backtest(p, ev[calm], ev.ret_20.values[calm], K=K, costs=c),
       '只有新高（無濾網）': lambda c: nh.backtest(p, ev, ev.ret_20.values, K=K, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v1', '創 20 日新高 + 波動濾網 + RF 濾網', p, fns, 'ML 主模型（RF 濾網）', '非 ML（新高＋波動濾網）',
                 {'ML 主模型（RF 濾網）': sc, '非 ML（新高＋波動濾網）': np.where(calm, ev.ret_20.values, np.nan)}, v, ev, TS, lambda f: '時間序列',
                 lambda: nh.perm_importance(ev, TS, info, v), OUT, trials)
print('保留比例', [(i['year'], i['n_train'], round(i['kept'], 2)) for i in info])
