"""版本 3（ML4T.md）：月頻橫截面多因子。LightGBM 回歸 vs 等權規則（60 日動能＋60 日低波）；Top30 / Buffer60；Risk overlay。不跑 holdout。"""
import os, numpy as np, pandas as pd
import core, mono, report_kit as rk
OUT = os.path.join(core.HERE, 'results', 'v3')
p = core.load(); U, feats, raw, fwd, lab = mono.panel(p); F = list(feats)
idx = mono.rebal_days(p)                                    # 2015 起每 20 交易日
df = mono.make_rows(p, U, feats, fwd, lab, idx)
sc, info = mono.fit_lgbm(df, F)
rule = (0.5 * df.ret_60d + 0.5 * (1 - df.vol_60d)).values   # vol_60d 已是橫截面百分位 → 1-rank = 低波排名
idx_ = (1 + p.ret.where(p.uni.shift(1, fill_value=False)).mean(axis=1).fillna(0)).cumprod(); bear = (idx_ < idx_.rolling(60).mean()).values
def by_t(score):
    s = pd.Series(score, index=df.index); return {t: pd.Series(s[g.index].values, index=g.s.values) for t, g in df.groupby('t') if p.days[t] >= 20181201}
S_ml, S_rule = by_t(sc), by_t(rule)
fns = {'被動等權300': lambda c: core.passive(p),
       'ML 主模型（LightGBM 月頻）': lambda c: mono.backtest(p, S_ml, costs=c),
       '非 ML（動能＋低波規則）': lambda c: mono.backtest(p, S_rule, costs=c),
       'ML＋Risk overlay': lambda c: mono.backtest(p, S_ml, overlay=bear, costs=c)}
v = df[(df.date >= 20190101) & (df.exit_date < 20240101) & df.net.notna()].copy()
def attribution():
    rng = np.random.default_rng(11); X = df[F].values; ix = v.index.values; y = df.net.values[ix]; yrs = df.date.values[ix] // 10000
    def scr(Xm):
        s = np.full(len(ix), np.nan)
        for i in info: m_ = yrs == i['year']; s[m_] = i['model'].predict(Xm[ix[m_]])
        return s
    base = pd.Series(scr(X)).corr(pd.Series(y), method='spearman'); out = []
    for j, f in enumerate(F):
        dr = []
        for _ in range(10):
            Xp = X.copy(); Xp[ix, j] = X[rng.permutation(ix), j]; dr.append(base - pd.Series(scr(Xp)).corr(pd.Series(y), method='spearman'))
        out.append(dict(feature=f, ic_drop=np.mean(dr), ic_drop_sd=np.std(dr), gain_share=np.mean([i['imp'][f] for i in info])))
    return pd.DataFrame(out).sort_values('ic_drop', ascending=False).assign(base_ic=base)
trials = [(k, core.sharpe(f(True)['ret'])) for k, f in fns.items() if k != '被動等權300']
res = rk.analyze('v3', '月頻橫截面多因子（LightGBM vs 動能＋低波規則）', p, fns, 'ML 主模型（LightGBM 月頻）', '非 ML（動能＋低波規則）',
                 {'ML 主模型（LightGBM 月頻）': sc, '非 ML（動能＋低波規則）': rule}, v, df, F, lambda f: '橫截面', attribution, OUT, trials, overlay='ML＋Risk overlay')
