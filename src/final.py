"""Final check of model1.joblib on 2023-2025 (rules in RULES.md). Run: python src/final.py <folder with all formation_weather_*.npz files>"""
import os, sys, glob, joblib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f"{ROOT}/src/baseline.py").read()
read = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])
# same squares and formations as training, plus the new storm records
exec(src[src.index("t = pd.read_csv"):src.index("f = t[t.USA_WIND")])
new = pd.read_csv(f"{ROOT}/data/storms_2023_2026.csv.gz", **read)
new["USA_WIND"] = pd.to_numeric(new.USA_WIND, errors="coerce"); new["DIST2LAND"] = pd.to_numeric(new.DIST2LAND, errors="coerce")
every = pd.concat([t, new]).drop_duplicates(["SID","ISO_TIME"])
f = every[every.USA_WIND >= 34].sort_values("ISO_TIME").groupby("SID").first().reset_index()   # first time over 34 kt
f = f[(f.LAT >= -40) & (f.LAT < 40)]
seen = t[(t.ISO_TIME.dt.year <= 2015) & (t.DIST2LAND > 0) & (t.LAT >= -40) & (t.LAT < 40)]
use = np.zeros((NY, NX), bool); use[cell(seen)] = True
days = pd.date_range("1980-01-01", "2025-12-31", freq="D")
exec(src[src.index("def labels(hours):"):src.index("train, test = days.year")])
train = days.year <= 2015
doy = np.minimum(days.dayofyear.values, 365) - 1
exec(src[src.index("def auc(y, p):"):src.index("lines = [f")])

parts = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "formation_weather_*.npz"))):
    z = np.load(path); assert (z["cells"] == np.argwhere(use)).all(); parts.append(z["data"]); names = list(z["names"])
W = np.concatenate(parts).astype("float32")
assert len(W) == len(days), (len(W), len(days))
cells = np.argwhere(use); J, I = cells[:, 0], cells[:, 1]; NS = len(cells)
year, month = days.year.values, days.month.values
say = lambda msg: print(msg, flush=True)

# the inputs, built by the same lines as in train.py
tr = open(f"{ROOT}/src/train.py").read()
exec(tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")])
M = joblib.load(f"{ROOT}/model1.joblib")
assert M[48]["names"] == fn and M[120]["names"] == fn

brier = lambda p, o: ((p - o)**2).mean()
periods = [("2016-2022 (repeat, to check the code)", (days >= "2016-01-01") & (days <= "2022-12-26")), ("2023-2025 FINAL CHECK", days >= "2023-01-01")]
lines, passed = ["Final check of model 1. Brier: lower is better. Range: model minus baseline, 95%, whole months resampled."], []
for title, mask in periods:
    lines.append(f"\n{title}")
    td, ts = np.nonzero(np.broadcast_to(np.asarray(mask)[:, None], (len(days), NS)))
    for hours, name in ((48, "48 hours"), (120, "5 days")):
        yg = labels(hours); y = yg[:, J, I]
        clim = usual(yg, list(range(1980, 2016)))
        p = M[hours]["model"].predict_proba(table(td, ts, clim))[:, 1]
        b = clim[td, ts].astype("float64"); o = y[td, ts].astype("float64")
        block = pd.factorize(days[td].strftime("%Y-%m"))[0]
        diff = np.bincount(block, (p - o)**2 - (b - o)**2); n = np.bincount(block)
        pick = np.random.default_rng(0).integers(0, len(n), (5000, len(n)))
        lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])
        if "FINAL" in title: passed.append(hi < 0)
        lines.append(f"{name}: Brier baseline {brier(b, o):.6f}, model {brier(p, o):.6f} ({1-brier(p, o)/brier(b, o):+.1%} better), difference {brier(p, o)-brier(b, o):+.6f} ({lo:+.6f} to {hi:+.6f})")
        for label, q in (("baseline", b), ("model", p)):
            order = np.argsort(-q, kind="stable"); got = o[order].cumsum()/o.sum()
            lines.append(f"   {label:8s} AUC {auc(o.astype(bool), q):.3f} | formations inside the highest 1% / 5% / 10% of square-days: {got[len(o)//100]:.0%} / {got[len(o)//20]:.0%} / {got[len(o)//10]:.0%}")
        edges = [0, .001, .01, .05, .2, 1.01]
        lines.append("   model says -> really happened: " + "; ".join(f"{p[(p>=a)&(p<c)].mean():.2%} -> {o[(p>=a)&(p<c)].mean():.2%} ({((p>=a)&(p<c)).sum()})" for a, c in zip(edges, edges[1:]) if ((p>=a)&(p<c)).any()))
        if "FINAL" in title:
            for yr in (2023, 2024, 2025):
                k = year[td] == yr
                lines.append(f"   {yr}: baseline {brier(b[k], o[k]):.6f}, model {brier(p[k], o[k]):.6f}")
        print(f"{title[:9]} {name} done", flush=True)
lines.append(f"\nRule (2023-2025, both 48 hours and 5 days): {'PASSED' if len(passed) == 2 and all(passed) else 'NOT passed'}")
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/final.txt", "w").write(text + "\n")
