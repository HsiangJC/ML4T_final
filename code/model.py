"""Ridge 濾網：逐年擴張視窗，訓練只用 exit_date < 驗證年起始日 的事件。"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
YEARS = range(2019, 2024)
def fit_scores(ev, feats, rng=None, perm_cols=None, dedup=False):
    """回傳每個 2019+ 事件的 (分數, 是否通過)。rng：打亂訓練標籤；perm_cols：在訓練與驗證折內各自打亂這些特徵(整列一起)。"""
    X = ev[feats].fillna(.5).values.copy(); y = ev.net.values; d = ev.date.values; x = ev.exit_date.values
    score = np.full(len(ev), np.nan); ok = np.zeros(len(ev), bool); info = []
    for Y in YEARS:
        s0 = Y * 10000 + 101; tr = np.flatnonzero(x < s0); te = np.flatnonzero((x >= 0) & (d // 10000 == Y)) 
        if Y == 2019: te = np.r_[np.flatnonzero((d < s0) & (d >= 20181201)), te]   # 2018 最後一日訊號於 2019 首日成交
        if dedup: tr = tr[~ev.iloc[tr].duplicated(['s', 'eout']).values]
        Xt, Xv = X[tr].copy(), X[te].copy(); yt = np.clip(y[tr], *np.quantile(y[tr], [.05, .95]))
        if perm_cols is not None:
            j = [feats.index(c) for c in perm_cols]
            Xt[:, j] = Xt[rng.permutation(len(tr))][:, j]; Xv[:, j] = Xv[rng.permutation(len(te))][:, j]
        elif rng is not None: yt = rng.permutation(yt)
        m = make_pipeline(StandardScaler(), Ridge(alpha=100.)).fit(Xt, yt)
        score[te] = m.predict(Xv); ok[te] = score[te] >= np.quantile(m.predict(Xt), .25)
        info.append(dict(year=Y, n_train=len(tr), kept=ok[te].mean(), coef=dict(zip(feats, m[-1].coef_))))
    return score, ok, info
