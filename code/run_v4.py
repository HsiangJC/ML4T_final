"""版本 4（ML4T不知道第幾版.md）：雙維度波動進場＋移動停損；ML = Logistic 分類濾網（P(淨獲利) > 0.5，Meta-labeling）。K=10。不跑 holdout。"""
import os, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v4'); K = 10
p, ev = vs.setup()
F = ['ts_vol_zscore', 'cs_vol_pct', 'vol_slope_5_60', 'ret_5d', 'ret_20d', 'ret_60d', 'dist_ma20', 'volume_ratio_20d', 'mkt_dist_ma60']
sc, ok, med, models = vs.walk(ev, F, kind='logit')
v = rk.signal_sample(ev); B = core.backtest
fns = {'被動等權300': lambda c: core.passive(p),
       'ML 濾網（Logistic, P>0.5）': lambda c: B(p, ev[ok], sc[ok], K=K, costs=c),
       '非 ML（純規則 1A）': lambda c: B(p, ev, ev.ret20.values, K=K, costs=c)}
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v4', '雙維度波動 + Logistic 分類濾網 (P>0.5)', p, fns, 'ML 濾網（Logistic, P>0.5）', '非 ML（純規則 1A）',
                 {'ML 濾網（Logistic, P>0.5）': sc, '非 ML（純規則 1A）': ev.ret20.values}, v, ev, F, lambda f: '量價', lambda: vs.perm(ev, F, models, v, 'logit'), OUT, trials)
print('通過濾網比例（驗證期候選）', ok[v.index].mean().round(3))
