"""Live cyclone formation map (research only, not a warning). Colab or Kaggle, internet on:
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7" gcsfs xarray
  !wget -q -O live_map.py https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/live_map.py
  !python -u live_map.py                  (newest forecast; add --date 2025-09-01 for a past day)
Saves forecast_DATE.csv and map_DATE.png (model 1), blend_DATE.csv and map_blend_DATE.png (blend). A saved forecast is never overwritten, so it can be scored later."""
import io, os, sys, time, argparse, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/"
NY, NX, STEP = 16, 72, 5
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--date"); ap.add_argument("--file", help="weather file instead of downloading (for testing)")
args = ap.parse_args()

def static():
    local = os.path.join(HERE, "..", "data", "live_static.npz")
    if os.path.exists(local): return np.load(local)
    return np.load(io.BytesIO(urllib.request.urlopen(REPO + "data/live_static.npz").read()))
S = static()
cells, names, inputs, normals = S["cells"], list(S["names"]), list(S["inputs"]), S["normals"]
J, I = cells[:, 0], cells[:, 1]

def neighbours(a):
    g = np.full((NY, NX), np.nan, "float32"); g[J, I] = a
    pad = np.pad(g, ((1,1),(0,0)), constant_values=np.nan)
    total = np.zeros_like(pad); n = np.zeros_like(pad)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            r = np.roll(pad, (dj, di), axis=(0, 1)); ok = np.isfinite(r)
            total += np.where(ok, r, 0); n += ok
    return (total[1:-1][J, I] / np.maximum(n[1:-1][J, I], 1)).astype("float32")

def doy_of(day): return min(day.dayofyear, 365) - 1

def table(day, w, w1, w3, usual):
    """w, w1, w3: weather (squares, 12) on the day, 1 day before and 3 days before."""
    w, w1, w3 = (a.astype("float32") for a in (w, w1, w3))
    col = lambda a, v: a[:, names.index(v)]
    f = {v: col(w, v) for v in names}
    for v in ("sst_mean", "mslp_mean", "shear_mean", "vort850_mean", "vort850_max", "q600_mean", "div200_mean"):
        f[v + "_near"] = neighbours(col(w, v))
    for v in ("vort850_max", "vort850_mean", "mslp_min", "shear_mean", "q600_mean", "div200_mean"):
        f[v + "_change1"] = col(w, v) - col(w1, v); f[v + "_change3"] = col(w, v) - col(w3, v)
    for k, v in enumerate(("sst_mean", "mslp_mean", "shear_mean", "vort850_mean", "q600_mean")):
        f[v + "_unusual"] = col(w, v) - normals[day.month - 1, k]
    lat = (-40 + STEP*J + STEP/2).astype("float32"); lon = np.radians(-180 + STEP*I + STEP/2).astype("float32")
    f["lat"], f["abs_lat"], f["lon_sin"], f["lon_cos"] = lat, np.abs(lat), np.sin(lon), np.cos(lon)
    d = 2*np.pi*doy_of(day)/365
    f["day_sin"], f["day_cos"] = np.full(len(cells), np.float32(np.sin(d))), np.full(len(cells), np.float32(np.cos(d)))
    f["usual_chance"] = np.log(usual)
    return np.stack([f[n] for n in inputs], axis=1)

def predict(X, h):
    """The frozen model's trees, run directly (no scikit-learn version problems)."""
    value, feat, thr, left, right, leaf, missing = (S[f"{k}{h}"] for k in ("value","feature_idx","num_threshold","left","right","is_leaf","missing_go_to_left"))
    raw = np.full(len(X), float(S[f"base{h}"][0]))
    rows = np.arange(len(X))
    for start in S[f"start{h}"]:
        node = np.zeros(len(X), np.int64)
        while True:
            k = start + node
            go = ~leaf[k].astype(bool)
            if not go.any(): break
            x = X[rows[go], feat[k[go]]].astype("float64")
            to_left = np.where(np.isnan(x), missing[k[go]].astype(bool), x <= thr[k[go]])
            node[go] = np.where(to_left, left[k[go]], right[k[go]])
        raw += value[start + node]
    return 1/(1 + np.exp(-raw))

def predict_net(X, h):
    """The blend's neural network (two hidden layers), run directly."""
    a = np.nan_to_num((X - S[f"mean{h}"]) / S[f"std{h}"]).astype("float32")
    for k in (0, 1): a = np.maximum(a @ S[f"w{k}_{h}"] + S[f"b{k}_{h}"], 0)
    return 1/(1 + np.exp(-(a @ S[f"w2_{h}"] + S[f"b2_{h}"])[:, 0].astype("float64")))

def check_weather(day, w):
    """Stop if anything is missing. Sea temperature is allowed to be blank only over land."""
    for k, v in enumerate(names):
        share = np.isnan(w[:, k]).mean()
        if share > (0.10 if v.startswith("sst") else 0.0):
            raise SystemExit(f"STOP: {v} is missing in {share:.0%} of squares on {day.date()}. No forecast made.")
    mean = np.nanmean(w.astype("float32"), axis=0)         # offset guard: catches a changed unit or a large shift, not a small one
    for k, v in enumerate(names):
        if not S["guard_low"][day.month - 1, k] <= mean[k] <= S["guard_high"][day.month - 1, k]:
            raise SystemExit(f"STOP: the map average of {v} on {day.date()} is {mean[k]:.3f}, far outside past values. No forecast made.")

def live_weather():
    import dynamical_catalog
    code = urllib.request.urlopen(REPO + "src/get_live.py").read().decode()
    g = {"__name__": "live"}
    exec(code[:code.index('print("Check: two days')], g)        # same grid and formulas as the live weather check
    assert (g["cells"] == cells).all() and list(g["NAMES"]) == names
    times = pd.DatetimeIndex(g["top"].init_time.values)
    have = set(times[times.hour == 0])
    day = pd.Timestamp(args.date) if args.date else max(have)
    need = [day, day - pd.Timedelta(days=1), day - pd.Timedelta(days=3)]
    gone = [str(d.date()) for d in need if d not in have]
    if gone: raise SystemExit(f"STOP: no weather in the archive for {gone}. No forecast made.")
    out, T0 = [], time.time()
    for n, d in enumerate(need, 1):
        out.append(g["one_day"](d, g["grid_live"]))
        used = (time.time() - T0)/60
        print(f"weather day {n}/3 ({d.date()}) | {used:.1f} min used, about {used/n*(3-n):.1f} min left", flush=True)
    land = (g["elat"], g["elon"], ~g["SEA025"])
    return day, need, out, land

if args.file:
    z = np.load(args.file); first = pd.Timestamp(str(z["first"])); day = pd.Timestamp(args.date)
    need = [day, day - pd.Timedelta(days=1), day - pd.Timedelta(days=3)]
    ws, land = [z["data"][(d - first).days] for d in need], None
else:
    day, need, ws, land = live_weather()
for d, w in zip(need, ws): check_weather(d, w)

result = pd.DataFrame({"lat": -40 + STEP*J + STEP/2, "lon": -180 + STEP*I + STEP/2})
for h in (48, 120):
    usual = S[f"usual{h}"][doy_of(day)]
    X = table(day, *ws, usual)
    result[f"chance_{h}h"] = predict(X, h)
    result[f"usual_{h}h"] = usual
    result[f"blend_{h}h"] = 0.5*result[f"chance_{h}h"] + 0.5*predict_net(X, h)
made = pd.Timestamp.now("UTC")
result["weather_date_00utc"] = str(day.date()); result["made_utc"] = made.strftime("%Y-%m-%d %H:%M")
both = [c for c in result.columns if not c.startswith("blend")]
blend = ["lat", "lon", "blend_48h", "blend_120h", "weather_date_00utc", "made_utc"]
for path, columns in ((f"forecast_{day.date()}.csv", both), (f"blend_{day.date()}.csv", blend)):
    if os.path.exists(path):
        print(f"{path} already exists and is kept unchanged.")
    else:
        result[columns].to_csv(path, index=False, float_format="%.5f"); print("saved", path)
age = (made.tz_localize(None) - day).total_seconds()/3600
if age > 48: print(f"NOTE: this weather is {age/24:.0f} days old, so this is not a live forecast.")

where = lambda r: f"{abs(r.lat):.1f}{'N' if r.lat > 0 else 'S'} {abs(r.lon):.1f}{'E' if r.lon > 0 else 'W'}"
for h, label in ((48, "48 hours"), (120, "5 days")):
    print(f"\nHighest chances, {label} from {day.date()} 00 UTC:")
    print("  square          model  blend")
    for r in result.nlargest(8, f"blend_{h}h").itertuples():
        print(f"  {where(r):14s} {getattr(r, f'chance_{h}h'):5.0%}  {getattr(r, f'blend_{h}h'):5.0%}   (usual {getattr(r, f'usual_{h}h'):.1%})")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
edges = [0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0]
colors = ["#fde3c8", "#fbc58c", "#f59f52", "#e2721f", "#b4500f", "#7a3208"]
cmap, norm = ListedColormap(colors), BoundaryNorm(edges, len(colors))
for column, name, title in (("chance", "map", "model 1"), ("blend", "map_blend", "blend")):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), constrained_layout=True)
    for ax, (h, label) in zip(axes, ((48, "48 hours"), (120, "5 days"))):
        if land is not None:
            la, lo, mask = land
            lo = ((lo + 180) % 360) - 180
            ox, oy = np.argsort(lo), np.argsort(la)
            ax.contourf(lo[ox], la[oy], mask[oy][:, ox].astype(float), levels=[0.5, 1.5], colors=["#d9d9d6"])
        for r in result.itertuples():
            p = getattr(r, f"{column}_{h}h")
            if p >= edges[0]:
                ax.add_patch(Rectangle((r.lon - 2.5, r.lat - 2.5), 5, 5, color=cmap(norm(p)), alpha=0.9, lw=0))
        ax.set_xlim(-180, 180); ax.set_ylim(-40, 40); ax.set_aspect("equal")
        ax.set_title(f"Chance a new cyclone forms within {label} of {day.date()} 00 UTC ({title})", loc="left")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.7, spacing="uniform", ticks=edges)
    bar.ax.set_yticklabels([f"{e:.0%}" for e in edges])
    fig.suptitle("Research only, not a warning." + (" High values have tended to be too high." if column == "chance" else ""), fontsize=10)
    fig.savefig(f"{name}_{day.date()}.png", dpi=130); print(f"\nsaved {name}_{day.date()}.png"); plt.close(fig)
