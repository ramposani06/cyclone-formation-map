"""Daily 00 UTC weather for every map square, 1980-2022, from ERA5. Colab or Kaggle (internet on):
  !pip install -q zarr gcsfs xarray
  !wget -q -O get_era5.py https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/get_era5.py
  !python -u get_era5.py
Makes formation_weather_YYYY_YYYY.npz files (one per 5 years). Safe to stop and run again: finished years are skipped."""
import os, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/"
PATH = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
OUT = "weather_data"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(1980, 2023))                      # 2023 and later stay unused
NY, NX, STEP = 16, 72, 5                             # 5 degree squares, 40S to 40N
NAMES = ["sst_mean", "sst_max", "mslp_mean", "mslp_min", "shear_mean", "shear_min",
         "vort850_mean", "vort850_max", "q600_mean", "div200_mean", "u850_mean", "v850_mean"]

print("Loading storm records...", flush=True)
t = pd.read_csv(REPO + "data/storms_1980_2022.csv.gz", keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])
seen = t[(t.ISO_TIME.dt.year <= 2015) & (pd.to_numeric(t.DIST2LAND, errors="coerce") > 0) & (t.LAT >= -40) & (t.LAT < 40)]
use = np.zeros((NY, NX), bool)
use[np.floor((seen.LAT.values + 40)/STEP).astype(int), np.floor((seen.LON.values + 180)/STEP).astype(int) % NX] = True
cells = np.argwhere(use)
print(f"{len(cells)} map squares", flush=True)

print("Opening the ERA5 archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"))
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy, ix = np.argsort(lat), np.argsort(lon)
LATS, LONS = lat[iy], lon[ix]
points = [(np.where((LATS >= -40 + j*STEP) & (LATS < -35 + j*STEP))[0], np.where((LONS >= -180 + i*STEP) & (LONS < -175 + i*STEP))[0])
          for j, i in cells]
assert all(len(a) and len(b) for a, b in points), "a square has no weather points"
NEED = {"sea_surface_temperature": None, "mean_sea_level_pressure": None, "u_component_of_wind": [200, 850],
        "v_component_of_wind": [200, 850], "specific_humidity": [600]}
missing = [v for v in NEED if v not in ds]
assert not missing, f"not in the archive: {missing}"

R = 6.371e6
dlat, dlon = np.radians(np.gradient(LATS))[:, None], np.radians(np.median(np.diff(LONS)))
cosl = np.cos(np.radians(LATS.clip(-88.5, 88.5)))[:, None]
tanl = np.tan(np.radians(LATS.clip(-88.5, 88.5)))[:, None]
ddx = lambda f: (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2*dlon*R*cosl)          # wraps across the date line
ddy = lambda f: np.gradient(f, axis=0) / (dlat*R)

def one_day(day):
    for attempt in range(4):
        try:
            when = np.datetime64(day, "ns")
            def get(v, level=None):
                a = ds[v].sel(time=when)
                if level is not None: a = a.sel(level=level)
                return a.transpose(..., "latitude", "longitude").values[..., iy, :][..., ix].astype("float64")
            sst = get("sea_surface_temperature") - 273.15
            mslp = get("mean_sea_level_pressure") - 101000
            u = get("u_component_of_wind", [200, 850]); v = get("v_component_of_wind", [200, 850])
            q = get("specific_humidity", [600])[0] * 1000
            shear = np.hypot(u[0] - u[1], v[0] - v[1])
            vort = (ddx(v[1]) - ddy(u[1]) + u[1]*tanl/R) * 1e5 * np.sign(LATS)[:, None]      # positive = cyclone spin, both halves
            div = (ddx(u[0]) + ddy(v[0]) - v[0]*tanl/R) * 1e5
            out = np.full((len(cells), len(NAMES)), np.nan, "float32")
            for k, (a, b) in enumerate(points):
                box = np.ix_(a, b)
                s = sst[box][np.isfinite(sst[box])]
                if s.size: out[k, 0], out[k, 1] = s.mean(), s.max()
                out[k, 2:] = (mslp[box].mean(), mslp[box].min(), shear[box].mean(), shear[box].min(), vort[box].mean(),
                              vort[box].max(), q[box].mean(), div[box].mean(), u[1][box].mean(), v[1][box].mean())
            return out
        except Exception as e:
            err = e; time.sleep(5*(attempt+1))
    raise RuntimeError(f"could not read {day}: {str(err)[:200]}")

print("Quick check on 3 days...", flush=True)
test = np.stack([one_day(d) for d in pd.to_datetime(["1980-09-01", "2000-02-01", "2022-09-01"])])
sst, q = np.nanmean(test[..., 0]), np.nanmean(test[..., 8])
if not (np.isfinite(test[..., 2:]).mean() > 0.99 and 18 < sst < 30 and 0.5 < q < 8):
    raise SystemExit(f"The check did not pass (sea {sst:.1f} C, humidity {q:.2f}). Stop here and send me these lines.")
print(f"Check passed (average sea {sst:.1f} C). Starting the full download.", flush=True)

todo = [y for y in YEARS if not os.path.exists(f"{OUT}/{y}.npy")]
total, done, T0 = sum(len(pd.date_range(f"{y}-01-01", f"{y}-12-31")) for y in todo), 0, time.time()
with ThreadPoolExecutor(12) as pool:
    for y in todo:
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        got = {}
        jobs = {pool.submit(one_day, d): n for n, d in enumerate(days)}
        for f in as_completed(jobs):
            got[jobs[f]] = f.result(); done += 1
            if done % 100 == 0:
                used = (time.time()-T0)/60
                print(f"{y} | day {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
        np.save(f"{OUT}/{y}.part.npy", np.stack([got[n] for n in range(len(days))]).astype("float16"))
        os.replace(f"{OUT}/{y}.part.npy", f"{OUT}/{y}.npy")
        print(f"{y}: saved", flush=True)

files = []
for a in range(1980, 2023, 5):
    years = [y for y in range(a, a + 5) if y <= 2022]
    name = f"formation_weather_{years[0]}_{years[-1]}.npz"
    np.savez_compressed(name, data=np.concatenate([np.load(f"{OUT}/{y}.npy") for y in years]), cells=cells,
                        names=np.array(NAMES), first=f"{years[0]}-01-01")
    files.append(name); print(name, f"{os.path.getsize(name)/1e6:.0f} MB", flush=True)
print("ALL DONE. Download these files and send them to me:", *files)
