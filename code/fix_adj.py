"""修補 TEJ 還原因子短暫缺漏：還原價/原始價 突然變 1.0，前後因子相同 → 用前後因子乘回。
TEJ 2026-12-18 重新下載的調整股價與原檔完全相同（錯誤在 TEJ 端），所以只能自己修。"""
import numpy as np, pandas as pd
MAXLEN = 25

def fix_adj(px, log=None):
    px = px.sort_values(['code', 'date']).copy()
    f = (px.close / px.raw_close).round(4)
    is1 = (f - 1).abs() < 1e-4
    fixed = []
    for code, idx in px.groupby('code').groups.items():
        ff, one = f.loc[idx].values, is1.loc[idx].values
        i, n = 0, len(idx)
        while i < n:
            if one[i]:
                j = i
                while j + 1 < n and one[j + 1]: j += 1
                if i > 0 and j < n - 1 and j - i + 1 <= MAXLEN:
                    a, b = ff[i - 1], ff[j + 1]
                    if abs(a - 1) > 0.005 and abs(a / b - 1) < 1e-3:
                        rows = idx[i:j + 1]
                        px.loc[rows, ['open', 'high', 'low', 'close']] *= a
                        fixed.append((code, int(px.date.loc[rows[0]]), int(px.date.loc[rows[-1]]), j - i + 1, a))
                i = j + 1
            else:
                i += 1
    rep = pd.DataFrame(fixed, columns=['code', 'start', 'end', 'n_days', 'factor'])
    if log: rep.to_csv(log, index=False)
    return px, rep
