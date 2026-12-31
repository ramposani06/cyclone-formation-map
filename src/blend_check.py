"""Confirmation of the neural-network blend on 2023-2025 and on live-type weather (rules in RULES.md).
Run: python src/blend_check.py <folder with formation_weather_*.npz> <formation_live_2024_2025.npz>"""
import sys, time
from sklearn.neural_network import MLPClassifier
T0 = time.time()
src = open(__file__.replace("blend_check.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])
tr = open(f"{ROOT}/src/train.py").read()
build = tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")]
exec(build)
exec(tr[tr.index("def sample(mask_days"):tr.index('lines = ["Model 1')])
M = joblib.load(f"{ROOT}/model1.joblib")
brier = lambda p, o: ((p - o)**2).mean()
TRAIN_END = days <= "2015-12-26"

nets, clims = {}, {h: usual(labels(h), list(range(1980, 2016))) for h in (48, 120)}
for hours in (48, 120):
    y = labels(hours)[:, J, I]
    d, s, o, w = sample(np.asarray(TRAIN_END), y, np.random.default_rng(0))
    X = table(d, s, clims[hours])
    mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0) + 1e-6
    X = np.nan_to_num((X - mean)/std).astype("float32")
    for seed in (0, 1, 2):
        nets[hours, seed] = (MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=2048, max_iter=30, random_state=seed).fit(X, o, sample_weight=w), mean, std)
        say(f"{hours} h network {seed} trained | {(time.time()-T0)/60:.0f} min used")
    del X

lines = ["Blend (half model 1, half neural network) against model 1. Range: blend minus model 1, 95%, whole months resampled."]
passed = []
def report(title, mask, rule):
    td, ts = np.nonzero(np.broadcast_to(np.asarray(mask)[:, None], (len(days), NS)))
    block = pd.factorize(days[td].strftime("%Y-%m"))[0]; n = np.bincount(block)
    pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
    lines.append(f"\n{title}")
    for hours, name in ((48, "48 hours"), (120, "5 days")):
        X = table(td, ts, clims[hours]); old = M[hours]["model"].predict_proba(X)[:, 1]
        o = labels(hours)[:, J, I][td, ts].astype("float64"); base = clims[hours][td, ts].astype("float64")
        for seed in (0, 1, 2):
            net, mean, std = nets[hours, seed]
            new = 0.5*old + 0.5*net.predict_proba(np.nan_to_num((X - mean)/std).astype("float32"))[:, 1]
            diff = np.bincount(block, (new - o)**2 - (old - o)**2)
            lo, hi = np.percentile(diff[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])
            if rule and seed == 0: passed.append(hi < 0)
            lines.append(f"{name} seed {seed}: model 1 {brier(old, o):.6f} ({1-brier(old, o)/brier(base, o):+.1%} vs usual), blend {brier(new, o):.6f} ({1-brier(new, o)/brier(base, o):+.1%}), difference {brier(new, o)-brier(old, o):+.7f} ({lo:+.7f} to {hi:+.7f})")
            if seed == 0:
                for label, q in (("model 1", old), ("blend  ", new)):
                    m = q >= 0.2
                    lines.append(f"   {label}: chances of 20% or more: says {q[m].mean() if m.any() else 0:.1%}, happened {o[m].mean() if m.any() else 0:.1%} ({m.sum()})")
        del X
    say(f"{title} done | {(time.time()-T0)/60:.0f} min used")

report("2023-2025, ERA5 weather (rule, seed 0)", days >= "2023-01-01", True)
z = np.load(sys.argv[2]); start = days.get_loc(pd.Timestamp(str(z["first"]))); W[start:] = z["data"]; exec(build)
report("2025-01-15 to 2025-12-31, live-type weather (no rule)", days >= "2025-01-15", False)
lines.append(f"\nRule: {'PASSED' if all(passed) else 'NOT passed'}")
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/blend.txt", "w").write(text + "\n")
if all(passed): joblib.dump({h: dict(zip(("net", "mean", "std"), nets[h, 0])) for h in (48, 120)}, f"{ROOT}/blend_net.joblib", compress=3)
