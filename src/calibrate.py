"""Calibration of model 1 (rules in RULES.md).
Run: python src/calibrate.py <folder with formation_weather_*.npz> <formation_live_2024_2025.npz>"""
import sys, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.isotonic import IsotonicRegression
T0 = time.time()
src = open(__file__.replace("calibrate.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])
tr = open(f"{ROOT}/src/train.py").read()
build = tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")]
exec(build)
exec(tr[tr.index("def sample(mask_days"):tr.index('lines = ["Model 1')])
M = joblib.load(f"{ROOT}/model1.joblib")
TRAIN_END = days <= "2015-12-26"
folds = [list(range(a, a + 6)) for a in range(1980, 2016, 6)]
brier = lambda p, o: ((p - o)**2).mean()

iso = {}
for hours in (48, 120):
    yg = labels(hours); y = yg[:, J, I]
    P, O = [], []
    for n, fold in enumerate(folds, 1):
        rest = [a for a in range(1980, 2016) if a not in fold]
        clim = usual(yg, rest)
        d, s, o, w = sample(np.asarray(TRAIN_END) & ~np.isin(year, fold), y, np.random.default_rng(0))
        m = HGB(max_iter=M[hours]["trees"], **PARAMS).fit(table(d, s, clim), o, sample_weight=w)
        vd, vs = np.nonzero(np.broadcast_to((np.isin(year, fold) & np.asarray(TRAIN_END))[:, None], (len(days), NS)))
        P.append(m.predict_proba(table(vd, vs, clim))[:, 1]); O.append(y[vd, vs])
        say(f"{hours} h: block {n}/6 done | {(time.time()-T0)/60:.0f} min used")
    p, o = np.concatenate(P), np.concatenate(O)
    iso[hours] = IsotonicRegression(y_min=1e-6, y_max=1, out_of_bounds="clip").fit(p, o)

z = np.load(sys.argv[2]); live = z["data"].astype("float32"); start = days.get_loc(pd.Timestamp(str(z["first"])))
lines = ["Calibration of model 1. Brier: lower is better. Range: corrected minus raw, 95%, whole months resampled."]
passed = []
def report(title, mask, rule):
    td, ts = np.nonzero(np.broadcast_to(np.asarray(mask)[:, None], (len(days), NS)))
    block = pd.factorize(days[td].strftime("%Y-%m"))[0]; n = np.bincount(block)
    pick = np.random.default_rng(0).integers(0, len(n), (5000, len(n)))
    lines.append(f"\n{title}")
    for hours, name in ((48, "48 hours"), (120, "5 days")):
        yg = labels(hours); clim = usual(yg, list(range(1980, 2016)))
        p = M[hours]["model"].predict_proba(table(td, ts, clim))[:, 1]; q = iso[hours].predict(p)
        o = yg[:, J, I][td, ts].astype("float64")
        diff = np.bincount(block, (q - o)**2 - (p - o)**2)
        lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])
        if rule: passed.append(hi < 0)
        lines.append(f"{name}: raw {brier(p, o):.6f}, corrected {brier(q, o):.6f}, difference {brier(q, o)-brier(p, o):+.7f} ({lo:+.7f} to {hi:+.7f})")
        edges = [0, .001, .01, .05, .2, 1.01]
        for label, v in (("raw      ", p), ("corrected", q)):
            lines.append(f"   {label} says -> happened: " + "; ".join(f"{v[(v>=a)&(v<c)].mean():.2%} -> {o[(v>=a)&(v<c)].mean():.2%} ({((v>=a)&(v<c)).sum()})" for a, c in zip(edges, edges[1:]) if ((v>=a)&(v<c)).any()))
    say(f"{title} done | {(time.time()-T0)/60:.0f} min used")

report("2016-2025, ERA5 weather (rule)", days >= "2016-01-01", True)
W[start:] = live; exec(build)
report("2025-01-15 to 2025-12-31, live-type weather (no rule)", days >= "2025-01-15", False)
lines.append(f"\nRule: {'PASSED' if all(passed) else 'NOT passed'}")
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/calibration.txt", "w").write(text + "\n")
np.savez(f"{ROOT}/data/calibration.npz", **{f"{k}{h}": getattr(iso[h], a) for h in iso for k, a in (("x", "X_thresholds_"), ("y", "y_thresholds_"))})
