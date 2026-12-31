"""Model 3: model 1 plus six new measurements from src/get_more.py (rules in RULES.md).
Run: python src/more.py <folder with formation_weather_*.npz> <folder with formation_more_*.npz>"""
import sys, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
T0 = time.time()
src = open(__file__.replace("more.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])
tr = open(f"{ROOT}/src/train.py").read()
exec(tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")])
exec(tr[tr.index("def sample(mask_days"):tr.index('lines = ["Model 1')])
M = joblib.load(f"{ROOT}/model1.joblib")
done = lambda msg: say(f"{msg} | {(time.time()-T0)/60:.0f} min used")

# model 1's own predictions first, on 2016-2022, before the new inputs are added
test = (days >= "2016-01-01") & (days <= "2022-12-26")
td, ts = np.nonzero(np.broadcast_to(np.asarray(test)[:, None], (len(days), NS)))
old, clims = {}, {}
for h in (48, 120):
    clims[h] = usual(labels(h), list(range(1980, 2016)))
    old[h] = M[h]["model"].predict_proba(table(td, ts, clims[h]))[:, 1]
done("model 1 scored")

extra = []
for path in sorted(glob.glob(os.path.join(sys.argv[2], "formation_more_*.npz"))):
    z = np.load(path); assert (z["cells"] == cells).all(); extra.append(z["data"]); new_names = [str(v) for v in z["names"]]
extra = np.concatenate(extra).astype("float32")
assert len(extra) == days.get_loc(pd.Timestamp("2022-12-31")) + 1, len(extra)
for k, v in enumerate(new_names):
    a = np.full((len(days), NS), np.nan, "float32"); a[:len(extra)] = extra[:, :, k]     # nothing after 2022: not scored
    feats.append(a); fn.insert(len(feats) - 1, v)
done(f"{len(feats)} weather inputs built")

TRAIN_END = days <= "2015-12-26"
brier = lambda p, o: ((p - o)**2).mean()
block = pd.factorize(days[td].strftime("%Y-%m"))[0]; n = np.bincount(block)
pick = np.random.default_rng(0).integers(0, len(n), (5000, len(n)))
lines = ["Model 3 (new measurements) against model 1 on 2016-2022. Brier: lower is better. Range: model 3 minus model 1, 95%, whole months resampled."]
passed, saved = [], {}
storms = f[(f.ISO_TIME >= "2016-01-06") & (f.ISO_TIME <= "2022-12-26")]
sq = {(j, i): k for k, (j, i) in enumerate(cells)}
first = days.get_loc(pd.Timestamp("2016-01-01"))
for hours, name in ((48, "48 hours"), (120, "5 days")):
    yg = labels(hours); y = yg[:, J, I]
    clim = usual(yg, list(range(1980, 2010)))
    d, s, o, w = sample(days.year.values <= 2009, y, np.random.default_rng(1))
    m = HGB(max_iter=1200, **PARAMS).fit(table(d, s, clim), o, sample_weight=w)
    vd, vs = np.nonzero(np.broadcast_to((TRAIN_END & (days.year >= 2010))[:, None], (len(days), NS)))
    Xv, ov = table(vd, vs, clim), y[vd, vs]
    scores = {i: brier(p[:, 1], ov) for i, p in enumerate(m.staged_predict_proba(Xv), 1) if i % 20 == 0}
    trees = min(scores, key=scores.get); del Xv
    done(f"{name}: {trees} trees chosen")
    d, s, o, w = sample(np.asarray(TRAIN_END), y, np.random.default_rng(0))
    m = HGB(max_iter=trees, **PARAMS).fit(table(d, s, clims[hours]), o, sample_weight=w)
    saved[hours] = {"model": m, "names": list(fn), "trees": trees}
    new = m.predict_proba(table(td, ts, clims[hours]))[:, 1]
    o = y[td, ts].astype("float64"); p = old[hours]
    diff = np.bincount(block, (new - o)**2 - (p - o)**2)
    lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])
    passed.append(hi < 0)
    lines.append(f"{name}: model 1 {brier(p, o):.6f}, model 3 {brier(new, o):.6f}, difference {brier(new, o)-brier(p, o):+.7f} ({lo:+.7f} to {hi:+.7f})")
    # storms flagged: square among the 34 highest that day
    A, B = p.reshape(-1, NS), new.reshape(-1, NS)
    for label, back in ((("0-24 h before", 0), ("24-48 h before", 1)) if hours == 48 else (("4-5 days before", 4),)):
        hit = [0, 0]; total = 0
        for r in storms.itertuples():
            k = sq.get((int(np.floor((r.LAT + 40)/5)), int(np.floor((r.LON + 180)/5)) % NX))
            if k is None: continue
            day = days.get_loc((r.ISO_TIME - pd.Timedelta(seconds=1)).normalize()) - first - back
            total += 1
            for q, Q in enumerate((A, B)): hit[q] += int((Q[day] > Q[day, k]).sum() < 34)
        lines.append(f"   {label}: storms flagged, model 1 {hit[0]} of {total}, model 3 {hit[1]} of {total}")
    done(f"{name} done")
lines.append(f"\nRule (both 48 hours and 5 days): {'PASSED' if all(passed) else 'NOT passed'}")
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/more.txt", "w").write(text + "\n")
if all(passed): joblib.dump(saved, f"{ROOT}/model3.joblib", compress=3)
