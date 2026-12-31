"""Model 1 against the baseline. Run: python src/train.py <folder with the formation_weather_*.npz files>"""
import os, sys, glob, time, joblib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
def say(msg): print(f"{msg} | {(time.time()-T0)/60:.0f} min used", flush=True)

# same squares, formations, labels and baseline as baseline.py
src = open(f"{ROOT}/src/baseline.py").read()
exec(src[src.index("t = pd.read_csv"):src.index("def climate(y):")]); exec(src[src.index("def auc(y, p):"):src.index("lines = [f")])

parts, first = [], []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "formation_weather_*.npz"))):
    z = np.load(path); parts.append(z["data"]); first.append(pd.Timestamp(str(z["first"])))
    assert (z["cells"] == np.argwhere(use)).all()
    names = list(z["names"])
W = np.concatenate(parts).astype("float32")[:len(days)]                  # days, squares, variables
assert first[0] == days[0] and len(W) == len(days) and sum(len(p) for p in parts) == 15706
cells = np.argwhere(use); J, I = cells[:, 0], cells[:, 1]; NS = len(cells)
say(f"weather loaded: {W.shape}")

year, month = days.year.values, days.month.values
TRAIN_END = days <= "2015-12-26"                                          # its 5-day answer ends inside 2015
train, test = days.year <= 2015, days.year >= 2016

def neighbours(a):
    """Average of the 3 x 3 block around each square (only squares on the map)."""
    g = np.full((len(a), NY, NX), np.nan, "float32"); g[:, J, I] = a
    pad = np.pad(g, ((0,0),(1,1),(0,0)), constant_values=np.nan)
    total = np.zeros_like(pad); n = np.zeros_like(pad)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            r = np.roll(pad, (dj, di), axis=(1, 2)); ok = np.isfinite(r)
            total += np.where(ok, r, 0); n += ok
    return (total[:, 1:-1][:, J, I] / np.maximum(n[:, 1:-1][:, J, I], 1)).astype("float32")

col = lambda v: W[:, :, names.index(v)]
feats, fn = [W[:, :, k] for k in range(len(names))], list(names)
for v in ("sst_mean", "mslp_mean", "shear_mean", "vort850_mean", "vort850_max", "q600_mean", "div200_mean"):
    feats.append(neighbours(col(v))); fn.append(v + "_near")
for v in ("vort850_max", "vort850_mean", "mslp_min", "shear_mean", "q600_mean", "div200_mean"):
    for lag in (1, 3):
        a = col(v); d = np.full(a.shape, np.nan, "float32"); d[lag:] = a[lag:] - a[:-lag]
        feats.append(d); fn.append(f"{v}_change{lag}")
for v in ("sst_mean", "mslp_mean", "shear_mean", "vort850_mean", "q600_mean"):
    a = col(v); d = np.empty(a.shape, "float32")
    for m in range(1, 13):
        normal = a[(month == m) & train].mean(axis=0)                     # training years only
        d[month == m] = a[month == m] - normal
    feats.append(d); fn.append(v + "_unusual")
say(f"{len(feats)} weather inputs built")

lat = (-40 + STEP*J + STEP/2).astype("float32"); lon = np.radians(-180 + STEP*I + STEP/2).astype("float32")
place = [lat, np.abs(lat), np.sin(lon).astype("float32"), np.cos(lon).astype("float32")]
when = [np.sin(2*np.pi*doy/365).astype("float32"), np.cos(2*np.pi*doy/365).astype("float32")]
fn += ["lat", "abs_lat", "lon_sin", "lon_cos", "day_sin", "day_cos", "usual_chance"]

near31 = lambda a: sum(np.roll(a, k, axis=0) for k in range(-15, 16))
def smooth(p):
    pad = np.pad(p, ((0,0),(1,1),(0,0)))
    s = sum(np.roll(pad, (dj, di), axis=(1,2)) * (2 - abs(dj)) * (2 - abs(di)) for dj in (-1,0,1) for di in (-1,0,1))[:, 1:-1] / 16
    return np.clip(s[:, J, I], 1e-5, 1).astype("float32")

def usual(y, years):
    """Baseline probability for every day. For a year inside `years`, that year is left out."""
    inside = np.isin(year, years)
    total = np.zeros((365, NY, NX)); count = np.zeros(365)
    np.add.at(total, doy[inside], y[inside]); np.add.at(count, doy[inside], 1)
    full = smooth(near31(total) / near31(count)[:, None, None])
    out = full[doy]
    for yr in years:
        k = year == yr
        tt, cc = total.copy(), count.copy()
        np.subtract.at(tt, doy[k], y[k]); np.subtract.at(cc, doy[k], 1)
        out[k] = smooth(near31(tt) / near31(cc)[:, None, None])[doy[k]]
    return out

def table(day_i, sq_i, clim):
    X = np.empty((len(day_i), len(fn)), "float32")
    for k, a in enumerate(feats): X[:, k] = a[day_i, sq_i]
    k = len(feats)
    for a in place: X[:, k] = a[sq_i]; k += 1
    for a in when: X[:, k] = a[day_i]; k += 1
    X[:, k] = np.log(clim[day_i, sq_i])
    return X

def sample(mask_days, y, rng):
    """All formations and 1 in 10 of the rest, weighted back."""
    d, s = np.nonzero(np.broadcast_to(mask_days[:, None], (len(days), NS)))
    pos = y[d, s]
    keep = pos | (rng.random(len(d)) < 0.1)
    return d[keep], s[keep], pos[keep], np.where(pos[keep], 1.0, 10.0)

PARAMS = dict(learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=1.0, early_stopping=False, random_state=0)
brier = lambda p, o: ((p - o)**2).mean()
lines = ["Model 1 against the baseline on 2016-2022. Brier: lower is better. Range: model minus baseline, 95%, whole months resampled."]
saved = {}
for hours, name in ((48, "48 hours"), (120, "5 days")):
    yg = labels(hours); y = yg[:, J, I]
    # 1. choose the number of trees inside the training years
    inner = list(range(1980, 2010))
    clim = usual(yg, inner)
    d, s, o, w = sample(days.year.values <= 2009, y, np.random.default_rng(1))
    m = HGB(max_iter=1200, **PARAMS).fit(table(d, s, clim), o, sample_weight=w)
    say(f"{name}: inner model trained on {len(o)} rows")
    vd, vs = np.nonzero(np.broadcast_to((TRAIN_END & (days.year >= 2010))[:, None], (len(days), NS)))
    Xv, ov = table(vd, vs, clim), y[vd, vs]
    scores = {}
    for i, p in enumerate(m.staged_predict_proba(Xv), 1):
        if i % 20 == 0: scores[i] = brier(p[:, 1], ov)
    trees = min(scores, key=scores.get)
    say(f"{name}: {trees} trees chosen")
    del Xv
    # 2. final model on 1980-2015, judged on 2016-2022
    clim = usual(yg, list(range(1980, 2016)))
    d, s, o, w = sample(np.asarray(TRAIN_END), y, np.random.default_rng(0))
    m = HGB(max_iter=trees, **PARAMS).fit(table(d, s, clim), o, sample_weight=w)
    say(f"{name}: final model trained on {len(o)} rows ({o.sum()} with a formation)")
    td, ts = np.nonzero(np.broadcast_to(test[:, None], (len(days), NS)))
    p = m.predict_proba(table(td, ts, clim))[:, 1]
    b = clim[td, ts].astype("float64"); o = y[td, ts].astype("float64")
    block = pd.factorize(days[td].strftime("%Y-%m"))[0]
    diff = np.bincount(block, (p - o)**2 - (b - o)**2); n = np.bincount(block)
    pick = np.random.default_rng(0).integers(0, len(n), (5000, len(n)))
    lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])
    skill = 1 - brier(p, o)/brier(b, o)
    lines.append(f"{name}: Brier baseline {brier(b, o):.6f}, model {brier(p, o):.6f} ({skill:+.1%} better), difference {brier(p, o)-brier(b, o):+.6f} ({lo:+.6f} to {hi:+.6f}) -> {'PASS' if hi < 0 else 'no pass'}")
    for label, q in (("baseline", b), ("model", p)):
        order = np.argsort(-q, kind="stable"); got = o[order].cumsum()/o.sum()
        lines.append(f"   {label:8s} AUC {auc(o.astype(bool), q):.3f} | formations inside the highest 1% / 5% / 10% of square-days: {got[len(o)//100]:.0%} / {got[len(o)//20]:.0%} / {got[len(o)//10]:.0%}")
    edges = [0, .001, .01, .05, .2, 1.01]
    lines.append("   model says -> really happened: " + "; ".join(f"{p[(p>=a)&(p<c)].mean():.2%} -> {o[(p>=a)&(p<c)].mean():.2%} ({((p>=a)&(p<c)).sum()})" for a, c in zip(edges, edges[1:]) if ((p>=a)&(p<c)).any()))
    saved[hours] = {"model": m, "names": fn, "trees": trees}
    print(lines[-4], flush=True)
    joblib.dump(saved, f"{ROOT}/model1.joblib", compress=3)
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/model1.txt", "w").write(text + "\n")
