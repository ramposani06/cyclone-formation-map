"""Extra weather for the next model test: 700 hPa spin, low-level convergence, total water vapour, 500 hPa height.
Same squares and days as before, 1980-2022, from ERA5. Colab (save into Google Drive):
  !pip install -q zarr gcsfs xarray
  !wget -q -O get_more.py https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/get_more.py
  !python -u get_more.py
Makes formation_more_YYYY_YYYY.npz files. Safe to stop and run again: finished years are skipped."""
import os, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/"
PATH = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
OUT = "weather_more"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(1980, 2023))                      # 2023 and later stay unused
NY, NX, STEP = 16, 72, 5                             # 5 degree squares, 40S to 40N
NAMES = ["vort700_mean", "vort700_max", "conv850_mean", "conv850_max", "tcwv_mean", "z500_mean"]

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
NEED = {"u_component_of_wind": [700, 850], "v_component_of_wind": [700, 850], "total_column_water_vapour": None,
        "geopotential": [500]}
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
            u = get("u_component_of_wind", [700, 850]); v = get("v_component_of_wind", [700, 850])
            water = get("total_column_water_vapour")
            z = get("geopotential", [500])[0] / 9.80665 - 5800                      # height in metres, minus 5800
            vort = (ddx(v[0]) - ddy(u[0]) + u[0]*tanl/R) * 1e5 * np.sign(LATS)[:, None]      # 700 hPa, positive = cyclone spin
            conv = -(ddx(u[1]) + ddy(v[1]) - v[1]*tanl/R) * 1e5                              # 850 hPa, positive = air flowing together
            out = np.full((len(cells), len(NAMES)), np.nan, "float32")
            for k, (a, b) in enumerate(points):
                box = np.ix_(a, b)
                out[k] = (vort[box].mean(), vort[box].max(), conv[box].mean(), conv[box].max(), water[box].mean(), z[box].mean())
            return out
        except Exception as e:
            err = e; time.sleep(5*(attempt+1))
    raise RuntimeError(f"could not read {day}: {str(err)[:200]}")

try:
    import dynamical_catalog
    ID = "ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual"
    one = dynamical_catalog.open(ID, chunks=None); many = dynamical_catalog.open(ID, group="pressure_level", chunks=None)
    print("LIVE CHECK single-level:", sorted(one.data_vars), flush=True)
    print("LIVE CHECK pressure-level:", sorted(many.data_vars), many.pressure_level.values.tolist(), flush=True)
except Exception as e:
    print("LIVE CHECK could not run:", str(e)[:200], flush=True)

print("Quick check on 3 days...", flush=True)
test = np.stack([one_day(d) for d in pd.to_datetime(["1980-09-01", "2000-02-01", "2022-09-01"])])
water, height = test[..., 4].mean(), test[..., 5].mean()
if not (np.isfinite(test).all() and 15 < water < 60 and -200 < height < 150):
    raise SystemExit(f"The check did not pass (water {water:.1f}, height {height:.0f}). Stop here and send me these lines.")
print(f"Check passed (average water vapour {water:.1f} kg/m2). Starting the full download.", flush=True)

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
    name = f"formation_more_{years[0]}_{years[-1]}.npz"
    np.savez_compressed(name, data=np.concatenate([np.load(f"{OUT}/{y}.npy") for y in years]), cells=cells,
                        names=np.array(NAMES), first=f"{years[0]}-01-01")
    files.append(name); print(name, f"{os.path.getsize(name)/1e6:.0f} MB", flush=True)
print("ALL DONE. Download these files and send them to me:", *files)
