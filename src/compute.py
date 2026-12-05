"""
Recompute every number shown on the website from the raw UCI Online Retail data.

Usage (from this src/ folder):
    pip install -r requirements.txt
    python compute.py                      # downloads the data if ../data has none
    python compute.py --data path/to/Online_Retail.csv
    python build_site.py                   # then rebuild ../index.html

Output: data/bundle.json, the compact JSON that build_site.py embeds in the page.
Mirrors the analysis in ../analysis/Online_Retail_Transactions_Roujin_An.ipynb.
"""
import argparse, io, json, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, sparse
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, leaves_list
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
UCI_URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'

ap = argparse.ArgumentParser()
ap.add_argument('--data', default=str(HERE.parent / 'data' / 'Online_Retail.csv'), help='CSV or XLSX of the UCI Online Retail data')
ap.add_argument('--out', default=str(HERE / 'data' / 'bundle.json'))
args = ap.parse_args()

def load(path):
    path = Path(path)
    if not path.exists():
        xlsx = path.with_suffix('.xlsx')
        if not xlsx.exists():
            print(f'{path} not found; downloading from UCI (about 23 MB)...')
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = urllib.request.urlopen(UCI_URL, timeout=300).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                xlsx.write_bytes(z.read('Online Retail.xlsx'))
        path = xlsx
    print('reading', path, '(an .xlsx takes a minute or two)')
    if path.suffix.lower() in ('.xlsx', '.xls'):
        d = pd.read_excel(path, dtype={'InvoiceNo': str, 'StockCode': str, 'Description': str, 'Country': str})
    else:
        d = pd.read_csv(path, dtype={'InvoiceNo': str, 'StockCode': str})
    d['InvoiceDate'] = pd.to_datetime(d['InvoiceDate'], format='mixed')
    # Excel stores some descriptions/codes as numbers; make every text column text (keeping blanks as missing).
    for col in ('InvoiceNo', 'StockCode', 'Description', 'Country'):
        d[col] = d[col].where(d[col].isna(), d[col].astype(str))
    return d

df = load(args.data)
df['Revenue'] = df.Quantity * df.UnitPrice
df['Month'] = df.InvoiceDate.dt.to_period('M').astype(str)
r2 = lambda x: None if pd.isna(x) else round(float(x), 2)
B = {}

# ---------- Overview ----------
months = sorted(df.Month.unique())
mon = df.groupby('Month').agg(rev=('Revenue', 'sum'), lines=('Quantity', 'size'),
                              inv=('InvoiceNo', 'nunique'), cust=('CustomerID', 'nunique'))
B['months'] = months
B['monthly'] = {k: [r2(v) for v in mon[k]] for k in mon.columns}
day = df.set_index('InvoiceDate').resample('D').agg({'Revenue': 'sum', 'Quantity': 'size'})
day = day[day.Quantity > 0]
B['daily'] = {'d': [d.strftime('%Y-%m-%d') for d in day.index], 'rev': [r2(v) for v in day.Revenue],
              'lines': day.Quantity.astype(int).tolist()}
ctry = df.groupby('Country').agg(lines=('Quantity', 'size'), rev=('Revenue', 'sum'),
                                 inv=('InvoiceNo', 'nunique'), cust=('CustomerID', 'nunique')).sort_values('lines', ascending=False)
B['countries'] = [{'c': c, 'lines': int(r.lines), 'rev': r2(r.rev), 'inv': int(r.inv), 'cust': int(r.cust)} for c, r in ctry.iterrows()]
# weekday x hour of invoice volume
wh = df.drop_duplicates('InvoiceNo')
wh = wh.groupby([wh.InvoiceDate.dt.day_of_week, wh.InvoiceDate.dt.hour]).size()
B['weekhour'] = [[int(a), int(b), int(v)] for (a, b), v in wh.items()]
B['kpi'] = {'rows': len(df), 'invoices': int(df.InvoiceNo.nunique()), 'products': int(df.Description.nunique()),
            'stockcodes': int(df.StockCode.nunique()), 'customers': int(df.CustomerID.nunique()),
            'countries': int(df.Country.nunique()), 'revenue': r2(df.Revenue.sum()),
            'start': str(df.InvoiceDate.min()), 'end': str(df.InvoiceDate.max())}

# ---------- Data quality ----------
dc = df.groupby('StockCode').Description.nunique()
cancel = df.InvoiceNo.str.startswith('C')
B['quality'] = {
    'noCustomer': int(df.CustomerID.isna().sum()), 'zeroPrice': int((df.UnitPrice == 0).sum()),
    'noDesc': int(df.Description.isna().sum()), 'cancelLines': int(cancel.sum()),
    'cancelInvoices': int(df.loc[cancel, 'InvoiceNo'].nunique()), 'cancelRev': r2(df.loc[cancel, 'Revenue'].sum()),
    'negQty': int((df.Quantity < 0).sum()), 'wrongly': int(df.Description.str.contains('wrongly', na=False).sum()),
    'multiDescCodes': int((dc > 1).sum()), 'noDescCodes': int((dc == 0).sum()),
    'noDescCodesAllZero': bool(df.loc[df.StockCode.isin(dc[dc == 0].index), 'UnitPrice'].eq(0).all()),
    'descDistribution': {str(k): int(v) for k, v in dc.value_counts().sort_index().items()},
    'topMultiDesc': [{'code': c, 'n': int(n), 'descs': sorted(map(str, df.loc[df.StockCode == c, 'Description'].dropna().unique().tolist()))}
                     for c, n in dc.sort_values(ascending=False).head(6).items()],
}
for col in ['Quantity', 'UnitPrice']:
    lo, hi = df[col].quantile([0.01, 0.99])
    h, e = np.histogram(df[col].clip(lo, hi), bins=40, range=(lo, hi))
    B['quality']['hist_' + col] = {'counts': h.tolist(), 'edges': [r2(x) for x in e], 'min': r2(df[col].min()), 'max': r2(df[col].max())}

# ---------- Product table ----------
item_price = df.groupby('Description').UnitPrice.agg(['mean', 'min', 'max', 'nunique'])
item_sales = df.groupby('Description').agg(q=('Quantity', 'sum'), rev=('Revenue', 'sum'), lines=('Quantity', 'size'),
                                           cust=('CustomerID', 'nunique'), code=('StockCode', 'first'))
inv_q = df.groupby(['InvoiceNo', 'Description']).Quantity.sum()
inv_pos = inv_q[inv_q > 0].reset_index()
N_inv = inv_pos.InvoiceNo.nunique()
pen = inv_pos.groupby('Description').size()
mrev = df.pivot_table(index='Description', columns='Month', values='Revenue', aggfunc='sum').reindex(columns=months).fillna(0)
mq = df.pivot_table(index='Description', columns='Month', values='Quantity', aggfunc='sum').reindex(columns=months).fillna(0)
prods = []
for d, r in item_sales.iterrows():
    p = item_price.loc[d]
    prods.append({'d': d.strip(), 'code': r.code, 'q': int(r.q), 'rev': r2(r.rev), 'lines': int(r.lines), 'cust': int(r.cust),
                  'avg': round(float(p['mean']), 3), 'min': r2(p['min']), 'max': r2(p['max']), 'np': int(p['nunique']),
                  'inv': int(pen.get(d, 0)), 'mrev': [round(float(x)) for x in mrev.loc[d]], 'mq': [int(x) for x in mq.loc[d]]})
B['products'] = prods
B['nInvoicesPositive'] = int(N_inv)

# ---------- Q1: November test ----------
daily_rev = df.set_index('InvoiceDate').Revenue.resample('D').sum().loc['2011-01-01':'2011-11-30']
base = daily_rev.loc['2010-12-01':'2011-10-31']; nov = daily_rev.loc['2011-11-01':'2011-11-30']
t, p = stats.ttest_ind(nov, base, equal_var=False, alternative='greater')
rng = np.random.default_rng(42)
boot = np.array([rng.choice(nov.values, len(nov)).mean() - rng.choice(base.values, len(base)).mean() for _ in range(5000)])
h, e = np.histogram(boot, bins=50)
def box(x):
    q1, q2, q3 = np.percentile(x, [25, 50, 75]); iqr = q3 - q1
    w = x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]
    return {'q1': r2(q1), 'med': r2(q2), 'q3': r2(q3), 'lo': r2(w.min()), 'hi': r2(w.max()),
            'pts': [[d.strftime('%Y-%m-%d'), r2(v)] for d, v in x.items()]}
B['nov'] = {'baseMean': r2(base.mean()), 'novMean': r2(nov.mean()), 'diff': r2(nov.mean() - base.mean()), 't': round(float(t), 3),
            'p': float(p), 'nBase': len(base), 'nNov': len(nov), 'ci': [r2(x) for x in np.quantile(boot, [0.025, 0.975])],
            'bootCounts': h.tolist(), 'bootEdges': [r2(x) for x in e],
            'boxBase': box(base), 'boxNov': box(nov)}

# ---------- Q1.2: product x month Welch + FDR ----------
pos_sales = item_sales[(item_sales.q > 0) & (item_sales.rev > 0)]
selected = pos_sales.nlargest(20, 'rev').index
dates = pd.date_range('2010-12-01', '2011-11-30', freq='D'); dm = dates.to_period('M')
dq = (df[df.Description.isin(selected)].groupby([df.InvoiceDate.dt.normalize(), 'Description']).Quantity.sum()
      .unstack('Description').reindex(index=dates, columns=selected).fillna(0))
res = []
for prod in selected:
    for m in dm.unique():
        tg = dq.loc[dm == m, prod]; bl = dq.loc[dm != m, prod]
        tt, pp = stats.ttest_ind(tg, bl, equal_var=False)
        res.append({'d': prod.strip(), 'm': str(m), 'mean': tg.mean(), 'sd': tg.std(), 'base': bl.mean(), 'p': pp})
q2 = pd.DataFrame(res)
v = q2.p.notna(); q2['padj'] = np.nan
q2.loc[v, 'padj'] = multipletests(q2.loc[v, 'p'], method='fdr_bh')[1]
q2['l2fc'] = np.log2((q2['mean'] + 1) / (q2['base'] + 1)).where((q2['mean'] >= 0) & (q2['base'] >= 0))
B['season'] = {'products': [s.strip() for s in selected], 'months': [str(m) for m in dm.unique()],
               'cells': [{'d': r.d, 'm': r.m, 'mean': r2(r.mean), 'sd': r2(r.sd), 'base': r2(r.base),
                          'p': None if pd.isna(r.p) else float(r.p), 'padj': None if pd.isna(r.padj) else float(r.padj),
                          'l2fc': None if pd.isna(r.l2fc) else round(float(r.l2fc), 3)} for r in q2.itertuples()],
               'dailyQ': {s.strip(): dq[s].astype(int).tolist() for s in selected}, 'dates': [d.strftime('%Y-%m-%d') for d in dates]}

# ---------- Q2: basket ----------
codes = inv_pos.Description.astype('category'); invs = inv_pos.InvoiceNo.astype('category')
X = sparse.csr_matrix((np.ones(len(inv_pos), dtype=np.float32), (invs.cat.codes, codes.cat.codes)))
names = codes.cat.categories
nA = np.asarray(X.sum(0)).ravel()
top50_idx = np.argsort(-nA, kind='stable')[:50]
Xt = X[:, top50_idx].toarray().astype(bool)
prob = Xt.mean(0); sup = (Xt.T.astype(int) @ Xt.astype(int)) / len(Xt)
lift = sup / np.outer(prob, prob); np.fill_diagonal(lift, np.nan)
dist = pdist(Xt.T, metric='jaccard'); order = leaves_list(linkage(dist, method='average'))
top50 = [names[i].strip() for i in top50_idx]
n_ab = (Xt.T.astype(int) @ Xt.astype(int))
B['lift'] = {'products': top50, 'order': order.tolist(), 'n': [int(x) for x in nA[top50_idx]],
             'l2': [[None if np.isnan(lift[i, j]) else round(float(np.log2(lift[i, j])), 3) for j in range(50)] for i in range(50)],
             'nab': n_ab.tolist(), 'N': int(Xt.shape[0])}
# PCA + kmeans (k=6 on PC1,PC2) as in notebook
Xp = normalize(Xt.T.astype(float), norm='l2', axis=1)
pca = PCA(n_components=20, svd_solver='full'); sc = pca.fit_transform(Xp)  # exact solver: identical results on every run
cl = KMeans(n_clusters=6, random_state=42, n_init=10).fit_predict(sc[:, :2])
inertia = [round(float(KMeans(n_clusters=k, random_state=42, n_init=10).fit(sc[:, :10]).inertia_), 3) for k in range(1, 16)]
B['pca'] = {'pts': [{'d': top50[i], 'x': round(float(sc[i, 0]), 4), 'y': round(float(sc[i, 1]), 4), 'c': int(cl[i])} for i in range(50)],
            'evr': [round(float(x), 4) for x in pca.explained_variance_ratio_], 'inertia': inertia}
# partners for every product with >= 30 invoices
keep = np.where(nA >= 30)[0]
Xk = X[:, keep].tocsc(); co = (Xk.T @ Xk).toarray(); Ntot = X.shape[0]
partners = {}
for a in range(len(keep)):
    row = co[a].copy(); row[a] = 0
    cand = np.where(row >= 10)[0]
    if not len(cand): continue
    l = row[cand] * Ntot / (nA[keep[a]] * nA[keep[cand]])
    conf = row[cand] / nA[keep[a]]
    ordc = cand[np.argsort(-conf)][:12]
    partners[names[keep[a]].strip()] = [[names[keep[b]].strip(), int(co[a, b]), round(float(co[a, b] / nA[keep[a]]), 4),
                                         round(float(co[a, b] * Ntot / (nA[keep[a]] * nA[keep[b]])), 2)] for b in ordc]
B['partners'] = partners

# ---------- Q3: RF (as printed in notebook; not refit here) ----------
B['rf'] = {'target': 'JUMBO BAG RED RETROSPOT', 'auroc': 0.8818, 'auprc': 0.3664, 'base': 0.1039,
           'holdout': {'auroc': 0.8714, 'auprc': 0.3511},
           'report': {'0': [0.93, 0.94, 0.94, 18044], '1': [0.45, 0.40, 0.42, 2092]}}
# ---------- Filter-ready tables (sidebar country + date filters) ----------
# Every invoice belongs to exactly one country and one day, so these sums are additive.
ctry_names = sorted(df.Country.unique())
ci = {c: i for i, c in enumerate(ctry_names)}
day_list = sorted(df.InvoiceDate.dt.normalize().unique())
di = {d: i for i, d in enumerate(day_list)}
B['ctryNames'] = ctry_names
B['days'] = [pd.Timestamp(d).strftime('%Y-%m-%d') for d in day_list]
dn = df.InvoiceDate.dt.normalize()
dc = df.groupby([dn, 'Country']).agg(rev=('Revenue', 'sum'), q=('Quantity', 'sum'), inv=('InvoiceNo', 'nunique'), n=('Quantity', 'size')).reset_index()
B['dc'] = {'d': [di[x] for x in dc.InvoiceDate], 'c': [ci[x] for x in dc.Country], 'rev': [round(float(x), 2) for x in dc.rev],
           'q': dc.q.astype(int).tolist(), 'inv': dc.inv.astype(int).tolist(), 'n': dc.n.astype(int).tolist()}
first = df.drop_duplicates('InvoiceNo')
dh = first.assign(day=first.InvoiceDate.dt.normalize(), hour=first.InvoiceDate.dt.hour).groupby(['day', 'hour', 'Country']).size().reset_index(name='v')
B['dhc'] = {'d': [di[x] for x in dh.day], 'h': dh.hour.astype(int).tolist(), 'c': [ci[x] for x in dh.Country], 'v': dh.v.astype(int).tolist()}
pidx = {d: i for i, d in enumerate(item_sales.index)}       # same order as B['products']
mi = {m: i for i, m in enumerate(months)}
pmc = df.dropna(subset=['Description']).groupby(['Description', 'Month', 'Country']).agg(r=('Revenue', 'sum'), q=('Quantity', 'sum')).reset_index()
pmc['pi'] = pmc.Description.map(pidx); pmc = pmc.sort_values(['pi', 'Month', 'Country'])
pp = pmc.pi.to_numpy()
B['pmc'] = {'dp': np.diff(pp, prepend=0).astype(int).tolist(),       # product index, delta-encoded
            'm': [mi[x] for x in pmc.Month], 'c': [ci[x] for x in pmc.Country],
            'r': [int(round(float(x))) for x in pmc.r], 'q': pmc.q.astype(int).tolist()}
# ---------- PCA scores for axis selection (first 10 components) ----------
B['pca']['scores'] = [[round(float(v), 4) for v in sc[i, :10]] for i in range(50)]
# ---------- Exact-basket recommender: each invoice's top-50 items, one base-64 char per product ----------
alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
rows = [''.join(alpha[j] for j in np.flatnonzero(r)) for r in Xt]
B['baskets'] = {'inv': ','.join(r for r in rows if r), 'N': int(Xt.shape[0])}

# ---------- compact: products as columns, partners as product indices ----------
P = B['products']; idx = {p['d']: i for i, p in enumerate(P)}
B['partners'] = {str(idx[a]): [[idx[b], n, c, l] for b, n, c, l in v[:10]] for a, v in B['partners'].items()}
B['products'] = {c: [p[c] for p in P] for c in P[0].keys()}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(B, separators=(',', ':'), allow_nan=False))
print(f'wrote {args.out}  ({Path(args.out).stat().st_size/1e6:.2f} MB)  Welch t={B["nov"]["t"]}  bootstrap CI={B["nov"]["ci"]}  invoices={N_inv}')
