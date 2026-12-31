"""Wider-area/longer-memory model and neural-network blend against model 1 (rules in RULES.md).
Run: python src/wide_blend.py <folder with formation_weather_*.npz>"""
import sys, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.neural_network import MLPClassifier
T0 = time.time()
src = open(__file__.replace("wide_blend.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])
tr = open(f"{ROOT}/src/train.py").read()
exec(tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")])
exec(tr[tr.index("def sample(mask_days"):tr.index('lines = ["Model 1')])
M = joblib.load(f"{ROOT}/model1.joblib")
done = lambda msg: say(f"{msg} | {(time.time()-T0)/60:.0f} min used")

test = (days >= "2016-01-01") & (days <= "2022-12-26")
td, ts = np.nonzero(np.broadcast_to(np.asarray(test)[:, None], (len(days), NS)))
TRAIN_END = days <= "2015-12-26"
brier = lambda p, o: ((p - o)**2).mean()
block = pd.factorize(days[td].strftime("%Y-%m"))[0]; n = np.bincount(block)
pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
storms = f[(f.ISO_TIME >= "2016-01-06") & (f.ISO_TIME <= "2022-12-26")]
sq = {(j, i): k for k, (j, i) in enumerate(cells)}
first = days.get_loc(pd.Timestamp("2016-01-01"))
results, passed = {"wider": [], "blend": []}, {"wider": [], "blend": []}

def judge(key, hours, name, old, new):
    o = labels(hours)[:, J, I][td, ts].astype("float64")
    diff = np.bincount(block, (new - o)**2 - (old - o)**2)
    lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [1.25, 98.75])
    passed[key].append(hi < 0)
    results[key].append(f"{name}: model 1 {brier(old, o):.6f}, new {brier(new, o):.6f}, difference {brier(new, o)-brier(old, o):+.7f} ({lo:+.7f} to {hi:+.7f})")
    A, B = old.reshape(-1, NS), new.reshape(-1, NS)
    for label, back in ((("0-24 h before", 0), ("24-48 h before", 1)) if hours == 48 else (("4-5 days before", 4),)):
        hit, total = [0, 0], 0
        for r in storms.itertuples():
            k = sq.get((int(np.floor((r.LAT + 40)/5)), int(np.floor((r.LON + 180)/5)) % NX))
            if k is None: continue
            day = days.get_loc((r.ISO_TIME - pd.Timedelta(seconds=1)).normalize()) - first - back
            total += 1
            for q, Q in enumerate((A, B)): hit[q] += int((Q[day] > Q[day, k]).sum() < 34)
        results[key].append(f"   {label}: storms flagged, model 1 {hit[0]} of {total}, new {hit[1]} of {total}")

clims = {h: usual(labels(h), list(range(1980, 2016))) for h in (48, 120)}
old = {h: M[h]["model"].predict_proba(table(td, ts, clims[h]))[:, 1] for h in (48, 120)}
done("model 1 scored")

# blend with a neural network
for hours, name in ((48, "48 hours"), (120, "5 days")):
    y = labels(hours)[:, J, I]
    d, s, o, w = sample(np.asarray(TRAIN_END), y, np.random.default_rng(0))
    X = table(d, s, clims[hours])
    mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0) + 1e-6
    prep = lambda A: np.nan_to_num((A - mean)/std).astype("float32")
    X = prep(X)
    net = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=2048, max_iter=30, random_state=0).fit(X, o, sample_weight=w)
    del X
    p = np.concatenate([net.predict_proba(prep(table(td[a:a+200000], ts[a:a+200000], clims[hours])))[:, 1] for a in range(0, len(td), 200000)])
    judge("blend", hours, name, old[hours], 0.5*old[hours] + 0.5*p)
    done(f"blend {name} done")

# wider area and longer memory
def running(a, k):
    c = np.cumsum(np.nan_to_num(a), axis=0, dtype="float64")
    out = np.full(a.shape, np.nan, "float32"); out[k-1:] = (c[k-1:] - np.concatenate([np.zeros((1,) + a.shape[1:]), c[:-k]]))/k
    return out
for v in ("vort850_mean", "q600_mean", "div200_mean", "mslp_mean", "shear_mean"):
    g = np.zeros((len(days), NY, NX), "float32"); ok = np.zeros((NY, NX), "float32"); ok[J, I] = 1
    a = col(v); d = np.empty(a.shape, "float32")
    for m in range(1, 13): d[month == m] = a[month == m] - np.nanmean(a[(month == m) & (year <= 2015)], axis=0)
    g[:, J, I] = np.nan_to_num(d)
    count = sum(np.roll(np.pad(ok, ((1, 1), (0, 0))), (dj, di), axis=(0, 1)) for dj in (-1, 0, 1) for di in range(-3, 4))[1:-1]
    total = np.zeros((len(days), NY + 2, NX), "float32"); pad = np.pad(g, ((0, 0), (1, 1), (0, 0)))
    for dj in (-1, 0, 1):
        for di in range(-3, 4): total += np.roll(pad, (dj, di), axis=(1, 2))
    wide = total[:, 1:-1][:, J, I]/np.maximum(count[J, I], 1)
    del g, total, pad
    for k in (5, 20):
        feats.append(running(wide, k)); fn.insert(len(feats) - 1, f"{v}_wide{k}d")
done(f"{len(feats)} weather inputs built")
for hours, name in ((48, "48 hours"), (120, "5 days")):
    yg = labels(hours); y = yg[:, J, I]
    clim = usual(yg, list(range(1980, 2010)))
    d, s, o, w = sample(days.year.values <= 2009, y, np.random.default_rng(1))
    m = HGB(max_iter=1200, **PARAMS).fit(table(d, s, clim), o, sample_weight=w)
    vd, vs = np.nonzero(np.broadcast_to((TRAIN_END & (days.year >= 2010))[:, None], (len(days), NS)))
    Xv, ov = table(vd, vs, clim), y[vd, vs]
    scores = {i: brier(p[:, 1], ov) for i, p in enumerate(m.staged_predict_proba(Xv), 1) if i % 20 == 0}
    trees = min(scores, key=scores.get); del Xv
    d, s, o, w = sample(np.asarray(TRAIN_END), y, np.random.default_rng(0))
    m = HGB(max_iter=trees, **PARAMS).fit(table(d, s, clims[hours]), o, sample_weight=w)
    judge("wider", hours, name, old[hours], m.predict_proba(table(td, ts, clims[hours]))[:, 1])
    done(f"wider {name} done ({trees} trees)")

lines = ["Two tests against model 1 on 2016-2022. Brier: lower is better. Range: new minus model 1, 97.5%, whole months resampled."]
for key, title in (("wider", "Wider area and longer memory"), ("blend", "Blend with a neural network")):
    lines += [f"\n{title}"] + results[key] + [f"Rule: {'PASSED' if all(passed[key]) else 'NOT passed'}"]
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/wide_blend.txt", "w").write(text + "\n")
