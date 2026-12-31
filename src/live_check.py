"""Live weather check of model1.joblib, 2024-04-01 to 2025-12-31 (rules in RULES.md).
Run: python src/live_check.py <folder with formation_weather_*.npz> <formation_live_2024_2025.npz>"""
import sys
src = open(__file__.replace("live_check.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])          # same data, labels and baseline as the final check

z = np.load(sys.argv[2]); live = z["data"].astype("float32")
start = days.get_loc(pd.Timestamp(str(z["first"])))
assert (z["cells"] == np.argwhere(use)).all() and list(z["names"]) == names and start + len(live) == len(days)
tr = open(f"{ROOT}/src/train.py").read()
build = tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")]
M = joblib.load(f"{ROOT}/model1.joblib")
era5 = W[start:].copy()
say(f"inputs missing: ERA5 {np.isnan(era5).mean():.4%}, live {np.isnan(live).mean():.4%}")

brier = lambda p, o: ((p - o)**2).mean()
mask = np.asarray(days >= days[start])
td, ts = np.nonzero(np.broadcast_to(mask[:, None], (len(days), NS)))
block = pd.factorize(days[td].strftime("%Y-%m"))[0]
n = np.bincount(block); pick = np.random.default_rng(0).integers(0, len(n), (5000, len(n)))
def interval(d):
    s = np.bincount(block, d)
    return np.percentile(s[pick].sum(1)/n[pick].sum(1), [2.5, 97.5])

P = {}
for source in ("ERA5", "live"):
    if source == "live": W[start:] = live          # the 3-day changes on the first 3 days still use March 2024 ERA5
    exec(build)
    assert M[48]["names"] == fn and M[120]["names"] == fn
    for hours in (48, 120):
        yg = labels(hours); clim = usual(yg, list(range(1980, 2016)))
        P[source, hours] = (M[hours]["model"].predict_proba(table(td, ts, clim))[:, 1],
                            clim[td, ts].astype("float64"), yg[:, J, I][td, ts].astype("float64"))
        say(f"{source} {hours} h done")
    del feats

lines = [f"Live weather check of model 1, {days[start].date()} to {days[-1].date()} ({len(n)} months). Brier: lower is better. Range: 95%, whole months resampled."]
passed = []
for hours, name in ((48, "48 hours"), (120, "5 days")):
    b, o = P["ERA5", hours][1], P["ERA5", hours][2]
    lines.append(f"\n{name}: formations in {int(o.sum())} square-days | baseline Brier {brier(b, o):.6f}")
    for source in ("ERA5", "live"):
        p = P[source, hours][0]; lo, hi = interval((p - o)**2 - (b - o)**2)
        if source == "live": passed.append(hi < 0)
        lines.append(f"  {source:5s} model Brier {brier(p, o):.6f} ({1-brier(p, o)/brier(b, o):+.1%} better), difference {brier(p, o)-brier(b, o):+.6f} ({lo:+.6f} to {hi:+.6f})")
    lo, hi = interval((P["live", hours][0] - o)**2 - (P["ERA5", hours][0] - o)**2)
    lines.append(f"  live minus ERA5 model: {brier(P['live', hours][0], o)-brier(P['ERA5', hours][0], o):+.6f} ({lo:+.6f} to {hi:+.6f})")
    for label, q in (("baseline", b), ("ERA5", P["ERA5", hours][0]), ("live", P["live", hours][0])):
        order = np.argsort(-q, kind="stable"); got = o[order].cumsum()/o.sum()
        lines.append(f"   {label:8s} AUC {auc(o.astype(bool), q):.3f} | formations inside the highest 1% / 5% / 10% of square-days: {got[len(o)//100]:.0%} / {got[len(o)//20]:.0%} / {got[len(o)//10]:.0%}")
    edges = [0, .001, .01, .05, .2, 1.01]
    p = P["live", hours][0]
    lines.append("   live model says -> really happened: " + "; ".join(f"{p[(p>=a)&(p<c)].mean():.2%} -> {o[(p>=a)&(p<c)].mean():.2%} ({((p>=a)&(p<c)).sum()})" for a, c in zip(edges, edges[1:]) if ((p>=a)&(p<c)).any()))
lines.append(f"\nRule (live weather beats the baseline at both 48 hours and 5 days): {'PASSED' if all(passed) else 'NOT passed'}")
# Added after the first run (not part of the rule): the live archive has no 600 hPa humidity before 2025-01-15
lines.append("\nExtra, added after seeing the result (no rule): split by whether the live archive had humidity")
for title, k in (("2024-04-01 to 2025-01-14, humidity missing", np.asarray(days[td] < "2025-01-15")), ("2025-01-15 to 2025-12-31, all 12 values", np.asarray(days[td] >= "2025-01-15"))):
    lines.append(f"{title}:")
    blk = pd.factorize(days[td][k].strftime("%Y-%m"))[0]; m = np.bincount(blk); draw = np.random.default_rng(0).integers(0, len(m), (5000, len(m)))
    for hours, name in ((48, "48 hours"), (120, "5 days")):
        _, b, o = P["ERA5", hours]; b, o = b[k], o[k]
        for source in ("ERA5", "live"):
            p = P[source, hours][0][k]; s = np.bincount(blk, (p - o)**2 - (b - o)**2)
            lo, hi = np.percentile(s[draw].sum(1)/m[draw].sum(1), [2.5, 97.5])
            lines.append(f"  {name} {source:5s} {1-brier(p, o)/brier(b, o):+.1%} better than baseline ({lo:+.6f} to {hi:+.6f})")
text = "\n".join(lines); print("\n" + text); open(f"{ROOT}/results/live.txt", "w").write(text + "\n")
