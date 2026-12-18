"""版本 10（改良版.md）：ML 主模型 1B+（K=20）vs 非 ML 1A（K=20，低波優先）vs 被動等權 300。只跑 2019–2023 驗證期，holdout 不跑。"""
import os, json, numpy as np, core, vs, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v10')
p, ev = vs.setup(); F9 = core.F5 + core.F4
s9, o9, _, m9 = vs.walk(ev, F9); v = rk.signal_sample(ev); B = core.backtest; lv = ev.lowvol.values
fns = {'被動等權300': lambda c: core.passive(p),
       '1B+ ML 主模型（K=20）': lambda c: B(p, ev[o9], s9[o9], K=20, costs=c),
       '1A 非 ML 基準（K=20）': lambda c: B(p, ev, lv, K=20, costs=c)}
r = fns['1B+ ML 主模型（K=20）'](True); print('1B+ K=20 淨 Sharpe（修補還原價後）%.4f，修補前 1.5144' % core.sharpe(r['ret']))
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v10', '1B+ ML 主模型 vs 1A vs 被動（驗證期）', p, fns, '1B+ ML 主模型（K=20）', '1A 非 ML 基準（K=20）',
                 {'1B+ ML 主模型（K=20）': s9, '1A 非 ML 基準（K=20）': lv}, v, ev, F9, lambda f: '籌碼' if f in core.F4 else '量價',
                 lambda: vs.perm(ev, F9, m9, v), OUT, trials)
# 凍結給 holdout 用的模型：用 exit_date < 2024-01-01 的全部事件重訓一次（只存參數，不做任何 2024+ 推論）
from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
X = ev[F9].fillna(.5).values; tr = np.flatnonzero(ev.exit_date.values < 20240101); tr = tr[~ev.iloc[tr].duplicated(['s', 'eout']).values]
yt = np.clip(ev.net.values[tr], *np.quantile(ev.net.values[tr], [.05, .95])); m = make_pipeline(StandardScaler(), Ridge(alpha=100.)).fit(X[tr], yt)
json.dump(dict(features=F9, n_train=int(len(tr)), mean=m[0].mean_.tolist(), scale=m[0].scale_.tolist(), coef=m[-1].coef_.tolist(), intercept=float(m[-1].intercept_),
               keep_threshold=float(np.quantile(m.predict(X[tr]), .25))), open(os.path.join(OUT, 'frozen_model_1Bplus.json'), 'w'), ensure_ascii=False, indent=1)
print('凍結模型已存（未對 holdout 推論），訓練事件', len(tr))
