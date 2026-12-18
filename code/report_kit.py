"""各版本共用：依《ML4T Final Report Guide》產出驗證期（2019–2023）的總表、基準階梯、triage、成本掃描、DSR、5 張圖。
不讀、不跑 holdout。"""
import os, json, numpy as np, pandas as pd
from scipy import stats as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import core
import logging; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR); plt.rcParams['font.family'] = ['WenQuanYi Zen Hei']; plt.rcParams['axes.unicode_minus'] = False
VAL0, HOLD0 = 20190101, 20240101
BASE_BUY, BASE_SELL = core.BUY, core.SELL
PAL = ['#1f5fa8', '#d9822b', '#7a7a7a', '#8e44ad', '#3a9a5b']

def set_cost(slip=0.): core.BUY, core.SELL = BASE_BUY + slip, BASE_SELL + slip

def sharpe_ci(r, a=.05):
    r = np.asarray(r); T = len(r); sr = r.mean() / r.std(ddof=1); g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (T - 1)); z = st.norm.ppf(1 - a / 2)
    return sr * 252 ** .5, (sr - z * se) * 252 ** .5, (sr + z * se) * 252 ** .5

def nw_mean_ci(x, lag=None, a=.05):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x); m = x.mean(); e = x - m
    lag = lag if lag is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = (e @ e) / n
    for l in range(1, lag + 1): v += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    se = np.sqrt(v / n); z = st.norm.ppf(1 - a / 2); return m, m - z * se, m + z * se, n, lag

def dsr(r, n_trials, sr_var_annual):
    r = np.asarray(r); T = len(r); sr = r.mean() / r.std(ddof=1); g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    v = sr_var_annual / 252; em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * st.norm.ppf(1 - 1 / n_trials) + em * st.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return st.norm.cdf(z), sr0 * 252 ** .5

def monthly_ic(score, v, min_n=5):
    d = v.assign(sc=np.asarray(score)[v.index], month=v.date // 100)
    return d.groupby('month').apply(lambda x: x.sc.corr(x.net, method='spearman') if len(x) >= min_n and x.sc.nunique() > 1 else np.nan).dropna()

def signal_sample(ev):
    v = ev[(ev.date >= VAL0) & (ev.exit_date < HOLD0) & (ev.eout >= 0)]
    return v[~v.duplicated(['s', 'eout'])].copy()

def prior_trials():
    """experiment_1Bplus 已在同一份 2019–2023 資料上跑過的試驗（ledger 可查者）。"""
    H = core.HERE; cal = pd.read_csv(os.path.join(H, 'cache', 'calibration.csv'))
    mn = pd.read_csv(os.path.join(H, 'results', 'main.csv'), index_col=0); rb = pd.read_csv(os.path.join(H, 'results', 'routeB_main.csv'), index_col=0)
    rows = [dict(version='1Bplus-calibrate', trial=f"1A r={r.r} ma={r.ma} K={r.K} tie={r.tie}", sharpe=r.sharpe) for r in cal.itertuples()]
    rows += [dict(version='1Bplus-03_run', trial=k, sharpe=mn.sharpe[k]) for k in ('1B', '1B+')]
    rows += [dict(version='1Bplus-03_run', trial=t, sharpe=s) for t, s in [('1B dedup ret20', 1.05), ('1B+ dedup ret20', 1.35), ('1B nodedup score', 1.24), ('1B+ nodedup score', 1.48), ('1B nodedup ret20', 1.22), ('1B+ nodedup ret20', 1.27), ('1B+ chip lag', 1.26)]]
    for b in ('B1', 'B2'):
        d = rb[rb.grp == b]; rows += [dict(version='1Bplus-routeB', trial=f'{b} {k}', sharpe=d.sharpe[k]) for k in ('1A', '1B', '1B+', '1B+ 籌碼延後一日')]
    return pd.DataFrame(rows)

def analyze(tag, title, p, strat_fns, main, nonml, scores, v, ev, feats, feat_group, attribution, out, new_trials, extra_note=None, overlay=None):
    """strat_fns: {名稱: f(costs) -> backtest dict}；第一個鍵須為被動基準。scores: {名稱: ev 上的分數}。
    attribution: f(X_perm_fn) 用；new_trials: 本版本自己的試驗 [(名稱, sharpe)]（含本次跑的全部組態）。"""
    os.makedirs(out, exist_ok=True); L = open(os.path.join(out, 'run_log.txt'), 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s); L.write(s + '\n'); L.flush()
    say(f'=== {tag}：{title} ===')
    names = list(strat_fns); passive = names[0]
    set_cost(0.); R = {k: f(True) for k, f in strat_fns.items()}; G = {k: f(False) for k, f in strat_fns.items() if k != passive}
    days = R[main]['eq'].index; dt = pd.to_datetime(days.astype(str))
    rets = pd.DataFrame({k: R[k]['ret'] for k in names}, index=days); rets.to_csv(os.path.join(out, 'daily_returns_net.csv'))
    grets = pd.DataFrame({k: G[k]['ret'] for k in G}, index=days)
    say('驗證期', days[0], '–', days[-1], '交易日', len(days), '| 訊號層級事件', len(v))
    IC = {k: monthly_ic(s, v) for k, s in scores.items()}

    # 成本掃描
    SL = np.arange(0, 0.0201, 0.0005); sw = []
    for k in [main, nonml] + ([overlay] if overlay else []) + [passive]:
        for s in SL:
            set_cost(s); sw.append(dict(strat=k, slip_bps=s * 1e4, sharpe=core.sharpe(strat_fns[k](True)['ret'])))
    set_cost(0.); sw = pd.DataFrame(sw); sw.to_csv(os.path.join(out, 'cost_sweep.csv'), index=False)
    def be(k, target=0.):
        d = sw[sw.strat == k]; y = d.sharpe.values - target; x = d.slip_bps.values
        if y[0] <= 0: return 0.
        i = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
        return x[i[0]] + (x[i[0]+1] - x[i[0]]) * y[i[0]] / (y[i[0]] - y[i[0]+1]) if len(i) else np.inf
    BE = {k: be(k) for k in sw.strat.unique() if k != passive}
    say('損益兩平：單邊額外成本 bps（淨 Sharpe=0；基準成本之上）', {k: round(x, 1) for k, x in BE.items()})

    # trials / DSR
    pt = prior_trials(); nt = pd.DataFrame([dict(version=tag, trial=t, sharpe=s) for t, s in new_trials])
    ledger = pd.concat([pt, nt], ignore_index=True); ledger.to_csv(os.path.join(out, 'trial_ledger.csv'), index=False)
    N_ALL, N_OWN = len(ledger), len(nt); SRV = ledger.sharpe.var(ddof=1)
    say(f'DSR 試驗數：本版 {N_OWN}、全專案累計 {N_ALL}；試驗 Sharpe 標準差 {np.sqrt(SRV):.3f}')

    def risk(k):
        r = rets[k].values; q = np.quantile(r, .05); m = rets[k].groupby(days // 100).apply(lambda x: (1 + x).prod() - 1)
        return dict(vol=r.std(ddof=1) * 252 ** .5, sortino=r.mean() / np.sqrt((np.minimum(r, 0) ** 2).mean()) * 252 ** .5, cvar=r[r <= q].mean(), wm=m.min(),
                    beta=np.cov(r, rets[passive])[0, 1] / rets[passive].var())
    cols = [main, nonml] + ([overlay] if overlay else []) + [passive]; Hd = {}
    for k in cols:
        s = core.stats(R[k]); r = rets[k].values; row = {}
        if k in IC: m, lo, hi, n, lag = nw_mean_ci(IC[k].values); row['Signal：月均 rank IC [NW 95% CI]'] = f'{m:.3f} [{lo:.3f}, {hi:.3f}]'
        else: row['Signal：月均 rank IC [NW 95% CI]'] = '—'
        g = grets[k].values if k in grets else r
        a, lo, hi = sharpe_ci(g); row['Portfolio：Gross Sharpe [95% CI]'] = f'{a:.2f} [{lo:.2f}, {hi:.2f}]'
        row['Portfolio：MDD'] = f"{s['mdd']:.1%}"; row['Portfolio：年換手（倍）'] = f"{s['turn']:.1f}"
        a, lo, hi = sharpe_ci(r); row['Costs：Net Sharpe [95% CI]'] = f'{a:.2f} [{lo:.2f}, {hi:.2f}]'
        row['Costs：年化報酬（淨）／年成本'] = f"{s['cagr']:.1%} / {s['cost']:.1%}"
        row['Costs：Break-even（單邊額外 bps）'] = ('—' if k == passive else ('>200' if np.isinf(BE[k]) else f'{BE[k]:.0f}'))
        rk = risk(k); row['Risk：年化波動／Sortino'] = f"{rk['vol']:.1%} / {rk['sortino']:.2f}"; row['Risk：日 CVaR95／最差單月'] = f"{rk['cvar']:.2%} / {rk['wm']:.1%}"
        row['Risk：平均曝險／對被動 beta'] = f"{s['expo']:.0%} / {rk['beta']:.2f}"
        if k != passive:
            d1, sr0 = dsr(r, N_ALL, SRV); d2, _ = dsr(r, max(N_OWN, 2), SRV)
            row[f'Inference：DSR（累計 N={N_ALL}）'] = f'{d1:.2f}（SR* {sr0:.2f}）'; row[f'Inference：DSR（本版 N={N_OWN}）'] = f'{d2:.2f}'
        if 'trades' in s: row['交易數／勝率／賺賠比'] = f"{s['trades']} / {s['win']:.1%} / {s['payoff']:.2f}"
        Hd[k] = row
    Hd = pd.DataFrame(Hd); Hd.to_csv(os.path.join(out, 'headline_validation.csv'))
    say('\nHeadline（驗證期 2019–2023）\n' + Hd.to_string())

    # 階梯
    lad = []
    for k in names:
        a, lo, hi = sharpe_ci(rets[k]); row = dict(strat=k, net_sharpe=f'{a:.2f} [{lo:.2f}, {hi:.2f}]', mdd=f"{core.mdd(rets[k].values):.1%}")
        if k in IC: m, l2, h2, n, _ = nw_mean_ci(IC[k].values); row['ic'] = f'{m:.3f} [{l2:.3f}, {h2:.3f}]'; row['ic_pos_months'] = f"{(IC[k] > 0).mean():.0%}"
        lad.append(row)
    lad = pd.DataFrame(lad); lad.to_csv(os.path.join(out, 'ladder.csv'), index=False); say('\n基準階梯\n' + lad.to_string(index=False))
    yr = rets.groupby(rets.index // 10000).apply(lambda x: x.apply(core.sharpe)).round(2); yr.to_csv(os.path.join(out, 'sharpe_by_fold.csv')); say('逐 fold 淨 Sharpe\n' + yr.to_string())
    yi = pd.DataFrame({k: x.groupby(x.index // 100).mean() for k, x in IC.items()}).round(3); yi.to_csv(os.path.join(out, 'ic_by_fold.csv')); say('逐 fold 平均 IC\n' + yi.to_string())

    # triage
    tri = []
    for f in feats:
        ic = monthly_ic(ev[f].values, v); m, lo, hi, n, _ = nw_mean_ci(ic.values)
        byy = ic.groupby(ic.index // 100).mean(); stable = (np.sign(byy) == np.sign(m)).mean()
        tri.append(dict(feature=f, group=feat_group(f), ic=m, ic_lo=lo, ic_hi=hi, same_sign_folds=f'{int(round(stable * len(byy)))}/{len(byy)}', missing=float(np.isnan(ev[f].values[v.index]).mean())))
    tri = pd.DataFrame(tri)
    tri['verdict'] = np.where((tri.ic_lo > 0) | (tri.ic_hi < 0), '通過：IC 顯著', np.where(tri.same_sign_folds.str[0].astype(int) >= 4, '邊緣：不顯著但方向穩定', '失敗：不顯著且方向不穩'))
    tri.to_csv(os.path.join(out, 'feature_triage.csv'), index=False); say('\n特徵 triage（單變量月 rank IC，2019–2023 樣本外）\n' + tri.round(4).to_string(index=False))

    imp = attribution(); imp.to_csv(os.path.join(out, 'feature_attribution.csv'), index=False); say('\n特徵歸因\n' + imp.round(4).to_string(index=False))

    # 圖
    C = {k: PAL[i % len(PAL)] for i, k in enumerate([main, nonml] + [k for k in names if k not in (main, nonml, passive)])}; C[passive] = '#3a9a5b'
    show = [main, nonml] + ([overlay] if overlay else []) + [passive]
    def hl(ax):
        ax.set_xlim(dt[0], pd.Timestamp('2024-06-30')); ax.axvline(pd.Timestamp('2024-01-01'), color='k', ls='--', lw=1)
        ax.text(pd.Timestamp('2024-01-03'), ax.get_ylim()[1], 'Holdout 起點\n（尚未執行）', va='top', fontsize=8)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in show: ax.plot(dt, (1 + rets[k]).cumprod(), label=k, color=C[k], lw=1.5)
    hl(ax); ax.set_ylabel('累積淨值（扣成本）'); ax.set_title(f'圖 1 扣成本淨值曲線（{tag}，驗證期 2019–2023）'); ax.legend(loc='upper left'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig1_equity_net.png'), dpi=150); plt.close(fig)
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for k in show: axs[0].plot(dt, rets[k].rolling(252).apply(core.sharpe, raw=True), label=k, color=C[k])
    axs[0].axhline(0, color='k', lw=.6); axs[0].set_ylabel('滾動 252 日淨 Sharpe'); axs[0].legend(loc='lower left', fontsize=8); axs[0].grid(alpha=.3)
    for k in IC:
        ic = IC[k]; ix = pd.to_datetime((ic.index * 100 + 15).astype(str)); axs[1].plot(ix, ic.rolling(12, min_periods=6).mean(), label=k, color=C.get(k, '#555'))
    axs[1].axhline(0, color='k', lw=.6); axs[1].set_ylabel('滾動 12 個月平均 rank IC'); axs[1].legend(loc='lower left', fontsize=8); axs[1].grid(alpha=.3)
    for a in axs: hl(a)
    axs[0].set_title(f'圖 2 滾動 Sharpe 與滾動 IC（{tag}）'); fig.tight_layout(); fig.savefig(os.path.join(out, 'fig2_rolling.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for k in sw.strat.unique():
        d = sw[sw.strat == k]; ax.plot(d.slip_bps, d.sharpe, color=C[k], label=f'{k}')
        if k in G: ax.scatter([-8], [core.sharpe(grets[k])], color=C[k], marker='D', zorder=3)
        if k in BE and np.isfinite(BE[k]) and BE[k] > 0: ax.axvline(BE[k], color=C[k], ls=':', lw=1); ax.text(BE[k], ax.get_ylim()[0] + .05, f' {BE[k]:.0f} bps', color=C[k], fontsize=8)
    ax.axhline(0, color='k', lw=.6); ax.set_xlabel('單邊額外成本 bps（0 = 基準手續費＋證交稅）；◆ = 零成本 Gross Sharpe；點線 = 損益兩平')
    ax.set_ylabel('Sharpe'); ax.set_title(f'圖 3 Gross vs Net Sharpe 成本掃描（{tag}）'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig3_cost_sweep.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k in show: e = (1 + rets[k]).cumprod(); ax.plot(dt, e / e.cummax() - 1, color=C[k], label=k, lw=1.1)
    hl(ax); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.set_ylabel('回撤'); ax.set_title(f'圖 4 回撤（扣成本，{tag}）'); ax.legend(loc='lower left', fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig4_drawdown.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.5)); o = imp.iloc[::-1]
    ax.barh(o.feature, o.ic_drop, xerr=o.ic_drop_sd, color=['#b5651d' if feat_group(f) != '時間序列' and feat_group(f) != '量價' else '#1f5fa8' for f in o.feature])
    ax.axvline(0, color='k', lw=.6); ax.set_xlabel('打亂該特徵後，樣本外 pooled rank IC 的下降'); ax.set_title(f'圖 5 {main} 特徵歸因（排列重要性）\n藍 = 時間序列／量價，棕 = 橫截面／籌碼', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig5_attribution.png'), dpi=150); plt.close(fig)
    say('\n輸出：', out); L.close()
    return dict(R=R, rets=rets, IC=IC, BE=BE, headline=Hd, ladder=lad, triage=tri, imp=imp, N_ALL=N_ALL, N_OWN=N_OWN)
