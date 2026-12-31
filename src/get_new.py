"""2023-2025 weather and storm records for the final check. Kaggle, internet on:
  !pip install -q zarr gcsfs xarray
  !wget -q -O get_new.py https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/get_new.py
  !python -u get_new.py
The WeatherBench 2 archive ends in January 2023, so this reads the same ERA5 weather from Google's
0.25 degree copy and averages it to the same 1.5 degree grid. A check on 2022 days must match first.
Makes formation_weather_2023_2025.npz and storms_2023_2026.csv.gz. Finished months are skipped on a rerun."""
import os, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/"
OLD = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
NEW = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
IBTRACS = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
           "v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")
OUT = "weather_new"; os.makedirs(OUT, exist_ok=True)
NY, NX, STEP = 16, 72, 5                             # 5 degree squares, 40S to 40N
NAMES = ["sst_mean", "sst_max", "mslp_mean", "mslp_min", "shear_mean", "shear_min",
         "vort850_mean", "vort850_max", "q600_mean", "div200_mean", "u850_mean", "v850_mean"]

print("Getting storm records from NOAA (about 5 minutes)...", flush=True)
old = pd.read_csv(REPO + "data/storms_1980_2022.csv.gz", keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])
cols = list(old.columns)
ib = pd.read_csv(IBTRACS, skiprows=[1], usecols=cols, keep_default_na=False, na_values=["", " "], low_memory=False)
ib["ISO_TIME"] = pd.to_datetime(ib.ISO_TIME)
def formed(x, year):
    x = x[pd.to_numeric(x.USA_WIND, errors="coerce") >= 34]
    first = x.groupby("SID").ISO_TIME.min()
    return int((first.dt.year == year).sum())
print(f"Storm check, formed in 2022: ours {formed(old, 2022)}, NOAA now {formed(ib, 2022)}", flush=True)
ib[(ib.ISO_TIME >= "2022-12-01") & (ib.ISO_TIME < "2026-02-01")][cols].to_csv("storms_2023_2026.csv.gz", index=False)
print("Storms formed: " + ", ".join(f"{y}: {formed(ib, y)}" for y in (2023, 2024, 2025)), flush=True)

seen = old[(old.ISO_TIME.dt.year <= 2015) & (pd.to_numeric(old.DIST2LAND, errors="coerce") > 0) & (old.LAT >= -40) & (old.LAT < 40)]
use = np.zeros((NY, NX), bool)
use[np.floor((seen.LAT.values + 40)/STEP).astype(int), np.floor((seen.LON.values + 180)/STEP).astype(int) % NX] = True
cells = np.argwhere(use)

print("Opening the two ERA5 archives...", flush=True)
ds_old = xr.open_zarr(OLD, chunks=None, storage_options=dict(token="anon"))
ds_new = xr.open_zarr(NEW, chunks=None, storage_options=dict(token="anon"))

# both grids put in the same order: latitude south to north, longitude -180 to 180
TLAT, TLON = -90 + 1.5*np.arange(121), 1.5*np.arange(240)
def overlap_lat(fine):
    lo, hi = np.clip(fine - 0.125, -90, 90), np.clip(fine + 0.125, -90, 90)
    a = np.maximum(lo[None, :], TLAT[:, None] - 0.75); b = np.minimum(hi[None, :], TLAT[:, None] + 0.75)
    w = np.where(b > a, np.sin(np.radians(b)) - np.sin(np.radians(a)), 0.0)
    return w / w.sum(1, keepdims=True)
def overlap_lon(fine):
    d = (fine[None, :] - TLON[:, None] + 180) % 360 - 180
    w = np.clip(np.minimum(d + 0.125, 0.75) - np.maximum(d - 0.125, -0.75), 0, None)
    return w / w.sum(1, keepdims=True)
WLAT = overlap_lat(np.sort(ds_new.latitude.values.astype("float64"))).astype("float32")
WLON = overlap_lon(ds_new.longitude.values.astype("float64")).astype("float32")
FLIP = ds_new.latitude.values[0] > ds_new.latitude.values[-1]

lat, lon = ds_old.latitude.values, ((ds_old.longitude.values + 180) % 360) - 180
iy, ix = np.argsort(lat), np.argsort(lon)
LATS, LONS = lat[iy], lon[ix]
TO_OLD = np.argsort(((TLON + 180) % 360) - 180)          # column order of the averaged grid
assert np.allclose(LATS, TLAT) and np.allclose(LONS, np.sort(((TLON + 180) % 360) - 180))
points = [(np.where((LATS >= -40 + j*STEP) & (LATS < -35 + j*STEP))[0], np.where((LONS >= -180 + i*STEP) & (LONS < -175 + i*STEP))[0])
          for j, i in cells]

def grid_old(v, when, level=None):
    a = ds_old[v].sel(time=when)
    if level is not None: a = a.sel(level=level)
    return a.transpose(..., "latitude", "longitude").values[..., iy, :][..., ix].astype("float64")

SEA = np.isfinite(grid_old("sea_surface_temperature", np.datetime64("2022-09-01", "ns")))   # same land mask as training

def average(a):
    if FLIP: a = a[..., ::-1, :]
    return np.matmul(np.matmul(WLAT, a), WLON.T)[..., TO_OLD]

def grid_new(v, when, level=None):
    a = ds_new[v].sel(time=when)
    if level is not None: a = a.sel(level=level)
    a = a.transpose(..., "latitude", "longitude").values.astype("float32")
    if v == "sea_surface_temperature":
        ok = np.isfinite(a)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = average(np.where(ok, a, 0.0).astype("float32")) / average(ok.astype("float32"))
        return np.where(SEA, out, np.nan).astype("float64")
    return average(a).astype("float64")

R = 6.371e6
dlat, dlon = np.radians(np.gradient(LATS))[:, None], np.radians(np.median(np.diff(LONS)))
cosl = np.cos(np.radians(LATS.clip(-88.5, 88.5)))[:, None]
tanl = np.tan(np.radians(LATS.clip(-88.5, 88.5)))[:, None]
ddx = lambda f: (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2*dlon*R*cosl)          # wraps across the date line
ddy = lambda f: np.gradient(f, axis=0) / (dlat*R)

def one_day(day, grid=grid_new):
    for attempt in range(4):
        try:
            when = np.datetime64(day, "ns")
            get = lambda v, level=None: grid(v, when, level)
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

print("Check: the same 2022 days from both archives...", flush=True)
check = pd.to_datetime(["2022-02-10", "2022-06-20", "2022-09-05", "2022-11-25"])
A = np.stack([one_day(d, grid_old) for d in check]); t0 = time.time()
B = np.stack([one_day(d, grid_new) for d in check])
print(f"(one new day takes about {(time.time()-t0)/len(check):.0f} seconds on its own)")
bad = []
for k, name in enumerate(NAMES):
    ok = np.isfinite(A[..., k])
    same_holes = (ok == np.isfinite(B[..., k])).mean()
    error = np.abs(A[..., k][ok] - B[..., k][ok]).mean() / A[..., k][ok].std()
    print(f"  {name:13s} difference {error:.1%} of the normal spread, same squares {same_holes:.1%}")
    if not (error < 0.05 and same_holes > 0.99): bad.append(name)
if bad:
    raise SystemExit(f"The check did not pass for {bad}. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

months = pd.period_range("2023-01", "2025-12", freq="M")
def path(m): return f"{OUT}/{m}.npy"
todo = [m for m in months if not os.path.exists(path(m))]
total, done, T0 = sum(m.days_in_month for m in todo), 0, time.time()
with ThreadPoolExecutor(6) as pool:
    for m in todo:
        days = pd.date_range(m.start_time, periods=m.days_in_month)
        jobs = {pool.submit(one_day, d): n for n, d in enumerate(days)}
        got = {}
        for f in as_completed(jobs):
            got[jobs[f]] = f.result(); done += 1
            if done % 10 == 0 or done == total:
                used = (time.time()-T0)/60
                print(f"{m} | day {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
        x = np.stack([got[n] for n in range(len(days))])
        if not np.isfinite(x[..., 2:]).all():
            raise SystemExit(f"{m} has empty values (the archive may not reach this date). Send me these lines.")
        np.save(f"{OUT}/{m}.part.npy", x.astype("float16")); os.replace(f"{OUT}/{m}.part.npy", path(m))

data = np.concatenate([np.load(path(m)) for m in months])
assert len(data) == 1096
np.savez_compressed("formation_weather_2023_2025.npz", data=data, cells=cells, names=np.array(NAMES), first="2023-01-01")
print("ALL DONE. Download these 2 files and send them to me: formation_weather_2023_2025.npz storms_2023_2026.csv.gz")
