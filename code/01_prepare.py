"""讀取原始檔，列出 2024-01-01 以後的資料並在讀取當下捨棄，輸出 2014–2023 面板。"""
import glob, os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
SEAL = int(os.environ.get('ML4T_SEAL', 20240101))        # 驗證期：2024-01-01 以後在讀檔時丟棄；只有 holdout_run.py 會改這個值
CACHE = os.environ.get('ML4T_CACHE', os.path.join(HERE, 'cache'))
os.makedirs(CACHE, exist_ok=True); os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)

def read(files, cols, date, chunks=300_000, **kw):
    out = []
    for f in files:
        for c in pd.read_csv(f, usecols=cols, encoding='utf-8-sig', chunksize=chunks, na_values=['-'], low_memory=False, **kw):
            d = pd.to_numeric(c[date].astype(str).str.replace(r'[/-]', '', regex=True).str[:8]).astype(int)
            c = c.assign(**{date: d})
            out.append(c[d < SEAL])                       # holdout 在此捨棄，之後的程式看不到
    return pd.concat(out, ignore_index=True)

P = os.path.join(DATA, '300檔開高低收')
raw = read(sorted(glob.glob(P + '/raw_daily_part*.csv')), ['證券代碼', '年月日', '開盤價(元)', '收盤價(元)', '成交量(千股)', '市值(百萬元)', '市場別'], '年月日')
adj = read(sorted(glob.glob(P + '/adj_daily_part*.csv')), ['證券代碼', '年月日', '開盤價(元)', '最高價(元)', '最低價(元)', '收盤價(元)'], '年月日')
for d in (raw, adj): d['code'] = d.pop('證券代碼').str.split('-').str[0]
raw = raw.rename(columns={'年月日': 'date', '開盤價(元)': 'raw_open', '收盤價(元)': 'raw_close', '成交量(千股)': 'vol_k', '市值(百萬元)': 'mcap', '市場別': 'mkt'})
adj = adj.rename(columns={'年月日': 'date', '開盤價(元)': 'open', '最高價(元)': 'high', '最低價(元)': 'low', '收盤價(元)': 'close'})
px = raw.merge(adj, on=['code', 'date'], how='outer', validate='1:1')
from fix_adj import fix_adj                      # 修補 TEJ 還原因子短暫缺漏（見 fix_adj.py）
px, _rep = fix_adj(px, os.path.join(CACHE, 'adj_fix_log.csv'))
C = os.path.join(DATA, '300檔籌碼面')
inst = read([C + '/institutional_daily.csv'], ['代碼', '日期', '三大法人買賣超', '投信買賣超'], '日期', dtype={'代碼': str})
mar = read([C + '/margin_daily.csv'], ['代碼', '日期', '融資餘額', '融資限額'], '日期', dtype={'代碼': str})
dt = read([C + '/daytrade_daily_all.csv'], ['代碼', '日期', '收盤價(元)', '當日沖銷交易總成交股數(千股)'], '日期', dtype={'代碼': str})
dt = dt.dropna(subset=['收盤價(元)'])           # 去掉收盤價為 '-' 的異常列
dt = dt.rename(columns={'當日沖銷交易總成交股數(千股)': 'dt_vol_k'})[['代碼', '日期', 'dt_vol_k']]
for n, d in (('px', px), ('inst', inst), ('mar', mar), ('dt', dt)):
    d = d.rename(columns={'代碼': 'code', '日期': 'date'}); d.to_parquet(os.path.join(CACHE, n + '.parquet'))
    print(n, d.shape, d.date.min(), d.date.max()); print(d.isna().mean().round(4).to_dict())
print(px.mkt.value_counts().to_dict(), px.dtypes.to_dict())
tse = px[px.mkt.isin(['TSE'])]; print('TSE stocks by year', tse.groupby(tse.date // 10000).code.nunique().to_dict())
print('zero vol', (px.vol_k == 0).sum(), 'open<=0', (px.open <= 0).sum())
