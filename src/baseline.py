"""Simple baseline: where storms usually form at this time of year. Run: python src/baseline.py"""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = pd.read_csv(f"{ROOT}/data/storms_1980_2022.csv.gz", keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])   # "NA" is the Atlantic
t["USA_WIND"] = pd.to_numeric(t.USA_WIND, errors="coerce"); t["DIST2LAND"] = pd.to_numeric(t.DIST2LAND, errors="coerce")
NY, NX, STEP = 16, 72, 5
def cell(x): return (np.floor((x.LAT.values + 40)/STEP).astype(int), (np.floor((x.LON.values + 180)/STEP).astype(int)) % NX)
f = t[t.USA_WIND >= 34].sort_values("ISO_TIME").groupby("SID").first().reset_index()
f = f[(f.LAT >= -40) & (f.LAT < 40)]
seen = t[(t.ISO_TIME.dt.year <= 2015) & (t.DIST2LAND > 0) & (t.LAT >= -40) & (t.LAT < 40)]
use = np.zeros((NY, NX), bool); use[cell(seen)] = True
days = pd.date_range("1980-01-01", "2022-12-26", freq="D")
def labels(hours):
    y = np.zeros((len(days), NY, NX), bool)
    j, i = cell(f)
    for when, jj, ii in zip(f.ISO_TIME, j, i):
        hi = (when - days[0]) / pd.Timedelta(days=1)             # day d counts it if d < when <= d + hours
        for d in range(max(int(np.ceil(hi - hours/24)), 0), int(np.ceil(hi))):
            if d < len(days): y[d, jj, ii] = True
    return y
train, test = days.year <= 2015, days.year >= 2016
doy = np.minimum(days.dayofyear.values, 365) - 1
def climate(y):
    """Share of 1980-2015 days (15 days each side) with a formation, smoothed over neighbouring squares."""
    total = np.zeros((365, NY, NX)); count = np.zeros(365)
    np.add.at(total, doy[train], y[train]); np.add.at(count, doy[train], 1)
    near = lambda a: sum(np.roll(a, k, axis=0) for k in range(-15, 16))
    p = near(total) / near(count)[:, None, None]
    pad = np.pad(p, ((0,0),(1,1),(0,0)))
    s = sum(np.roll(pad, (dj, di), axis=(1,2)) * (2 - abs(dj)) * (2 - abs(di)) for dj in (-1,0,1) for di in (-1,0,1))[:, 1:-1] / 16
    return np.clip(s, 1e-5, 1)
def auc(y, p):
    r = pd.Series(p).rank().values; n = y.sum()
    return (r[y].sum() - n*(n+1)/2) / (n*(len(y) - n))
lines = [f"Formations 1980-2022: {len(f)}. Squares used: {use.sum()}.", "Baseline on 2016-2022 (Brier: lower is better)."]
for hours, name in ((48, "48 hours"), (120, "5 days")):
    y = labels(hours); p = climate(y)[doy[test]][:, use]; o = y[test][:, use]
    rate = y[train][:, use].mean()
    bs, flat = ((p - o)**2).mean(), ((rate - o)**2).mean()
    y1, p1 = o.ravel(), p.ravel()
    top = y1[p1 >= np.quantile(p1, 0.9)].sum() / y1.sum()
    lines.append(f"{name}: formation in {o.mean():.2%} of square-days | Brier {bs:.5f} (same chance everywhere {flat:.5f}) | "
                 f"AUC {auc(y1, p1):.3f} | top 10% of squares-days hold {top:.0%} of formations")
text = "\n".join(lines); print(text); open(f"{ROOT}/results/baseline.txt", "w").write(text + "\n")
