"""用文件公布的 1A 指標反推未寫明的設定 (r, 均線, K, 同日排序)。準則 = 與文件最接近，不看績效高低。"""
import itertools, pandas as pd, numpy as np, core
p = core.load(); print('每日池內檔數', p.uni[p.days >= 20150101].sum(axis=1).describe()[['min', 'max']].to_dict(), '2015–2023 聯集', int(p.uni.any().sum()))
print('passive', {k: round(v, 4) for k, v in core.stats(core.passive(p)).items()})
DOC = dict(sharpe=(1.10, .1), cagr=(.149, .015), mdd=(-.22, .02), turn=(16.4, .8), expo=(.88, .03), win=(.42, .015), payoff=(2.3, .15), avg=(.019, .002), hold=(26, 2), trades=(398, 15))
R = []
for r, ma in itertools.product((.05, .08, .10, .12, .15), ((20,), (60,), (20, 60))):
    ev = core.events(p, r, ma)
    for K, tie in itertools.product((10, 20), ('z', 'ret20', 'ret60')):
        s = core.stats(core.backtest(p, ev, ev.ts_vol_zscore if tie == 'z' else ev[tie], K))
        R.append(dict(r=r, ma=str(ma), K=K, tie=tie, dist=np.mean([min(abs(s[k] - v) / w, 10) for k, (v, w) in DOC.items()]), **s))
d = pd.DataFrame(R).sort_values('dist'); d.to_csv('cache/calibration.csv', index=False)
pd.set_option('display.width', 250, 'display.max_columns', 30); print(d.head(15).round(3).to_string())
