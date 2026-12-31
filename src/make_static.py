"""Everything the live map needs that comes from past data, in one small file (data/live_static.npz):
the model's trees, the 'usual chance' for each day of the year, and the training-years (1980-2015) monthly normals.
Run: python src/make_static.py <folder with all formation_weather_*.npz files>"""
import sys
src = open(__file__.replace("make_static.py", "final.py")).read()
exec(src[:src.index("# the inputs, built by the same lines")])
tr = open(f"{ROOT}/src/train.py").read()
exec(tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")])
M = joblib.load(f"{ROOT}/model1.joblib")
out = {"cells": cells, "names": np.array(names), "inputs": np.array(M[48]["names"])}
one_year = np.where(year == 2017)[0]                       # a 365-day year outside the training years
for h in (48, 120):
    out[f"usual{h}"] = usual(labels(h), list(range(1980, 2016)))[one_year].astype("float32")
    model = M[h]["model"]
    trees = [p[0].nodes for p in model._predictors]
    assert not any(t["is_categorical"].any() for t in trees)
    offset = np.cumsum([0] + [len(t) for t in trees])
    nodes = np.concatenate(trees)
    for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf"):
        out[f"{k}{h}"] = nodes[k]
    out[f"start{h}"] = offset[:-1]
    out[f"base{h}"] = model._baseline_prediction.ravel()
train = year <= 2015
out["normals"] = np.stack([np.stack([W[:, :, names.index(v)][(month == m) & train].mean(axis=0) for v in
                  ("sst_mean", "mslp_mean", "shear_mean", "vort850_mean", "q600_mean")]) for m in range(1, 13)]).astype("float32")
# the blend's neural network, saved as plain numbers
B = joblib.load(f"{ROOT}/blend_net.joblib")
for h in (48, 120):
    out[f"mean{h}"], out[f"std{h}"] = B[h]["mean"], B[h]["std"]
    for k, (a, b) in enumerate(zip(B[h]["net"].coefs_, B[h]["net"].intercepts_)):
        out[f"w{k}_{h}"], out[f"b{k}_{h}"] = a, b
# offset guard: the lowest and highest map-average of each value on any training day of that month, widened by that whole range
# (half the range stopped real, unusually warm days in January 2024)
daily = np.nanmean(W, axis=1)                              # days, 12 values
lo = np.stack([daily[(month == m) & train].min(axis=0) for m in range(1, 13)]); hi = np.stack([daily[(month == m) & train].max(axis=0) for m in range(1, 13)])
out["guard_low"] = (lo - (hi - lo)).astype("float32"); out["guard_high"] = (hi + (hi - lo)).astype("float32")
np.savez_compressed(f"{ROOT}/data/live_static.npz", **out)
print("saved", os.path.getsize(f"{ROOT}/data/live_static.npz")/1e6, "MB")
