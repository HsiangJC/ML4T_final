"""Holdout（2024-01-01 至 2026-11-26）—— 整個專案只能執行一次。

執行前：
  1. setup.yaml 的 holdout.model_update 改成 fixed 或 annual_retrain（目前是 UNDECIDED，會直接拒絕）。
  2. 確認 git 工作區乾淨，並先 commit（鎖定檔會記下當時的 commit）。
執行：
  python holdout_run.py --i-understand-this-is-the-only-holdout-run
一開始就寫入 results/holdout/HOLDOUT_LOCK.json；之後再執行會直接拒絕，即使中途失敗也一樣（失敗要在研究紀錄寫明原因）。
"""
import os, sys, json, glob, zipfile, subprocess, datetime
import numpy as np, pandas as pd, yaml
import core, vs, report_kit as rk
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = core.HERE; ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'results', 'holdout'); LOCK = os.path.join(OUT, 'HOLDOUT_LOCK.json')
H0, H1 = 20240101, 20261126
FLAG = '--i-understand-this-is-the-only-holdout-run'


def guard():
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'setup.yaml'), encoding='utf-8'))
    mode = cfg['holdout']['model_update']
    if mode not in ('fixed', 'annual_retrain'):
        sys.exit(f'拒絕執行：setup.yaml holdout.model_update = {mode!r}，必須先定案為 fixed 或 annual_retrain。')
    if FLAG not in sys.argv:
        sys.exit(f'拒絕執行：holdout 只能跑一次。確定要跑請加上 {FLAG}')
    if os.path.exists(LOCK):
        sys.exit(f'拒絕執行：holdout 已經執行過（{LOCK}）。')
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    except Exception:
        commit, dirty = 'unknown', True
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(started=datetime.datetime.now().isoformat(timespec='seconds'), model_update=mode, git_commit=commit,
                   git_dirty=dirty, setup=cfg), open(LOCK, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    return cfg, mode


def prepare():
    """用同一支 01_prepare.py 產生含 holdout 的 cache（另放 cache_holdout/，不覆蓋驗證期 cache）。"""
    cache = os.path.join(HERE, 'cache_holdout')
    env = dict(os.environ, ML4T_SEAL=str(H1 + 1), ML4T_CACHE=cache)
    subprocess.run([sys.executable, os.path.join(HERE, '01_prepare.py')], env=env, check=True)
    return cache


def fit(ev, X, tr):
    tr = tr[~ev.iloc[tr].duplicated(['s', 'eout']).values]
    yt = np.clip(ev.net.values[tr], *np.quantile(ev.net.values[tr], [.05, .95]))
    m = make_pipeline(StandardScaler(), Ridge(alpha=100.)).fit(X[tr], yt)
    return m, float(np.quantile(m.predict(X[tr]), .25)), len(tr)


def score_holdout(ev, feats, mode):
    """回傳 holdout 事件的分數、是否通過濾網、每次訓練的紀錄。訓練永遠只用 exit_date < 測試起始日 的事件。"""
    X = ev[feats].fillna(.5).values; d = ev.date.values; x = ev.exit_date.values
    score = np.full(len(ev), np.nan); ok = np.zeros(len(ev), bool); log = []
    years = [2024] if mode == 'fixed' else [2024, 2025, 2026]
    for Y in years:
        s0 = Y * 10000 + 101
        te = np.flatnonzero(d >= s0) if mode == 'fixed' else np.flatnonzero(d // 10000 == Y)
        if Y == 2024: te = np.r_[np.flatnonzero((d < s0) & (d >= 20231201)), te]   # 2023 最後一日訊號於 2024 首日成交
        m, thr, n = fit(ev, X, np.flatnonzero(x < s0))
        score[te] = m.predict(X[te]); ok[te] = score[te] >= thr
        log.append(dict(train_until=s0, n_train=n, threshold=thr, n_test=len(te), kept=float(ok[te].mean()),
                        coef=dict(zip(feats, m[-1].coef_.round(6).tolist()))))
    return score, ok, log


def load_index():
    z = glob.glob(os.path.join(ROOT, 'data', 'taiex_index_Y9997_Y9999*.zip'))[0]
    with zipfile.ZipFile(z) as f:
        x = pd.read_csv(f.open(f.namelist()[0]), encoding='utf-8-sig', na_values=['-'], usecols=['證券代碼', '年月日', '收盤價(元)'])
    x.columns = ['code', 'date', 'close']; x = x[x.code.str.startswith('Y9997')]
    s = x.set_index('date').close.sort_index(); r = s.pct_change()
    return r[(r.index >= H0) & (r.index <= H1)].dropna()


def metrics(r, b=None, passive_r=None):
    r = np.asarray(r); sr, lo, hi = rk.sharpe_ci(r); y = len(r) / 252
    m = pd.Series(np.r_[1., np.cumprod(1 + r)][1:])
    dn = r[r < 0]; mo = None
    o = {'Net Sharpe [95% CI]': f'{sr:.2f} [{lo:.2f}, {hi:.2f}]', 'MDD': f'{core.mdd(r):.1%}',
         '年化報酬': f'{np.prod(1 + r) ** (1 / y) - 1:.1%}', '年化波動': f'{r.std(ddof=1) * 252 ** .5:.1%}',
         'Sortino': f'{r.mean() / np.sqrt((np.minimum(r, 0) ** 2).mean()) * 252 ** .5:.2f}',
         '日 CVaR95': f'{r[r <= np.quantile(r, .05)].mean():.2%}'}
    if b is not None:
        o['年換手（倍）'] = f"{b['turn'] / y:.1f}"; o['平均曝險'] = f"{b['ex']:.0%}"
    if passive_r is not None:
        n = min(len(r), len(passive_r)); o['對被動 beta'] = f'{np.cov(r[:n], passive_r[:n])[0, 1] / np.var(passive_r[:n], ddof=1):.2f}'
    return o


def main():
    cfg, mode = guard()
    print('holdout 模式：', mode)
    cache = prepare()
    p, ev = vs.setup(cache=cache, max_date=H1 + 1)
    F9 = core.F5 + core.F4
    s9, o9, log = score_holdout(ev, F9, mode)
    json.dump(log, open(os.path.join(OUT, 'model_log.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    sel = o9 & ~np.isnan(s9)
    run = {'被動等權300': lambda c: core.passive(p, start=H0, end=H1),
           '1B+ ML 主模型（K=20）': lambda c: core.backtest(p, ev[sel], s9[sel], K=20, start=H0, end=H1, costs=c),
           '1A 非 ML 基準（K=20）': lambda c: core.backtest(p, ev, ev.lowvol.values, K=20, start=H0, end=H1, costs=c)}
    rk.set_cost(0.)
    R = {k: f(True) for k, f in run.items()}; G = {k: f(False) for k, f in run.items() if k != '被動等權300'}
    pr = R['被動等權300']['ret']
    tab = {k: metrics(R[k]['ret'], R[k], pr) for k in run}
    for k in G: tab[k]['Gross Sharpe'] = f"{core.sharpe(G[k]['ret']):.2f}"
    idx = load_index(); tab['台股報酬指數 Y9997（不扣成本）'] = metrics(idx.values)
    # 訊號 IC：holdout 內已平倉、去重的事件
    v = ev[(ev.date >= H0) & (ev.exit_date <= H1) & (ev.eout >= 0)]; v = v[~v.duplicated(['s', 'eout'])]
    for k, sc in (('1B+ ML 主模型（K=20）', s9), ('1A 非 ML 基準（K=20）', ev.lowvol.values)):
        ic = rk.monthly_ic(sc, v); m, lo, hi, n, _ = rk.nw_mean_ci(ic.values)
        tab[k]['月均 rank IC [NW 95% CI]'] = f'{m:.3f} [{lo:.3f}, {hi:.3f}]（{n} 個月）'
    # 成本掃描與損益兩平
    sweep = []
    for bp in cfg['inference']['cost_sweep_bps']:
        rk.set_cost(bp / 1e4)
        sweep.append({'bps': bp, **{k: core.sharpe(run[k](True)['ret']) for k in G}})
    rk.set_cost(0.); sweep = pd.DataFrame(sweep); sweep.to_csv(os.path.join(OUT, 'cost_sweep.csv'), index=False)
    for k in G:
        y = sweep[k].values; xs = sweep.bps.values; j = np.flatnonzero(y <= 0)
        tab[k]['Break-even（單邊額外 bps）'] = f'{np.interp(0, y[::-1], xs[::-1]):.0f}' if len(j) else f'>{xs[-1]}'
    # DSR：用全專案試驗數，不因 holdout 增加
    N = cfg['inference']['dsr_trials']; gl = pd.read_csv(os.path.join(ROOT, 'reports', 'global_trial_ledger.csv'))
    var = np.var(gl.sharpe.values, ddof=1)
    for k in G:
        pr_, sr0 = rk.dsr(R[k]['ret'], N, var); tab[k][f'DSR（N={N}）'] = f'{pr_:.2f}（SR* {sr0:.2f}）'
    H = pd.DataFrame(tab); H.to_csv(os.path.join(OUT, 'headline_holdout.csv'), encoding='utf-8-sig')
    pd.DataFrame({k: pd.Series(R[k]['ret'], index=R[k]['eq'].index if 'eq' in R[k] else None) for k in G}).to_csv(os.path.join(OUT, 'daily_returns_net.csv'))
    print('\nHeadline（holdout 2024-01-01 至 2026-11-26，只執行這一次）\n' + H.to_string())
    lock = json.load(open(LOCK, encoding='utf-8')); lock['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    json.dump(lock, open(LOCK, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
