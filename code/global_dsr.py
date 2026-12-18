"""把 v1–v10 本次各版本的試驗與 experiment_1Bplus 既有試驗合併成全專案 ledger（同一策略在多版重複出現只算一次），重算 DSR。"""
import os, glob, numpy as np, pandas as pd, core, report_kit as rk
R = os.path.join(core.HERE, 'results'); vs_ = [f'v{i}' for i in range(1, 11)]
L = pd.concat([pd.read_csv(os.path.join(R, v, 'trial_ledger.csv')) for v in vs_], ignore_index=True)
L['key'] = L.sharpe.round(6)
G = L.drop_duplicates('key').reset_index(drop=True); G.drop(columns='key').to_csv(os.path.join(R, 'global_trial_ledger.csv'), index=False)
N, V = len(G), G.sharpe.var(ddof=1); print('全專案不重複試驗數', N, 'Sharpe 標準差 %.3f' % np.sqrt(V))
rows = []
for v in vs_:
    H = pd.read_csv(os.path.join(R, v, 'headline_validation.csv'), index_col=0); d = pd.read_csv(os.path.join(R, v, 'daily_returns_net.csv'), index_col=0)
    for k in H.columns:
        if k == '被動等權300': continue
        r = d[k].values; ds, sr0 = rk.dsr(r, N, V); rows.append(dict(version=v, strat=k, net_sharpe=round(core.sharpe(r), 2), mdd=round(core.mdd(r), 3), dsr_global=round(ds, 3), sr_star=round(sr0, 2), N=N))
S = pd.DataFrame(rows); S.to_csv(os.path.join(R, 'global_dsr.csv'), index=False); print(S.to_string(index=False))
