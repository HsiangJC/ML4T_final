"""第 3 節資料品質摘要（只用 2014–2023 面板，holdout 資料在 01_prepare 讀檔時已捨棄）。"""
import os, json, numpy as np, pandas as pd, core
p = core.load(); D = p.days; m = D >= 20150101; U = p.uni.loc[m]; codes = U.columns[U.any()]
N = len(D); lastv = p.close.apply(lambda c: c.last_valid_index())
gone = set(lastv[lastv < D[-20]].index)
r = p.ret.loc[m, codes].where(U[codes])
q = [len(set(p.uni.columns[p.uni.loc[d]]) ^ set(p.uni.columns[p.uni.loc[D[np.searchsorted(D, d) - 1]]])) // 2 for d in p.qstart]
dq = {'面板期間': f'{D[0]}–{D[-1]}', '資料最大日期（應 < 20240101）': int(D.max()), '原始代碼數（含下市）': int(p.close.shape[1]),
      '2015–2023 曾入池檔數': int(len(codes)), '每日池內檔數 最小/最大': f'{int(U.sum(axis=1).min())}/{int(U.sum(axis=1).max())}',
      '曾入池且在 2023 年前下市': int(len(gone & set(codes))), '每季成分平均更替檔數': round(float(np.mean(q)), 1),
      '池內缺收盤價比例': round(float((p.close.loc[m, codes].isna() & U[codes]).sum().sum() / U.sum().sum()), 5),
      '池內零成交量日比例': round(float(((p.vol.loc[m, codes] == 0) & U[codes]).sum().sum() / U.sum().sum()), 5),
      '池內單日報酬絕對值 > 10.5%（漲跌停 10% 以外）次數': int((r.abs() > .105).sum().sum()),
      '池內缺市值（無法排名）比例': round(float(p.mcap.loc[m].isna().where(U).sum().sum() / U.sum().sum()), 5)}
for k in core.F4: dq[f'籌碼特徵缺值比例 {k}'] = round(float(p.f[k].loc[m].isna().where(U).sum().sum() / U.sum().sum()), 4)
big = r.stack(); big = big[big.abs() > .105]
dq['|報酬|>10.5% 前 5 例（代碼, 日期, 報酬）'] = [(str(p.codes[int(c)]) if isinstance(c, (int, np.integer)) else str(c), int(d), round(float(x), 3)) for (d, c), x in big.abs().sort_values(ascending=False).head(5).items()]
json.dump(dq, open(os.path.join(core.HERE, 'results', 'data_quality.json'), 'w'), ensure_ascii=False, indent=1); print(json.dumps(dq, ensure_ascii=False, indent=1))
