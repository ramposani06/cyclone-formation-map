"""Live-type weather (ECMWF) for 2024-04 to 2025-12, same 12 values per square as training. Kaggle, internet on:
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7" gcsfs xarray
  !wget -q -O get_live.py https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/get_live.py
  !python -u get_live.py
Makes formation_live_2024_2025.npz. Finished months are skipped on a rerun."""
import urllib.request
import dynamical_catalog

code = urllib.request.urlopen("https://raw.githubusercontent.com/ramposani06/cyclone-formation-map/main/src/get_new.py").read().decode()
exec(code[:code.index('print("Getting storm records')])          # same settings as the earlier download
OUT = "weather_live"; os.makedirs(OUT, exist_ok=True)
old = pd.read_csv(REPO + "data/storms_1980_2022.csv.gz", keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])
exec(code[code.index("seen = old[(old.ISO_TIME"):code.index('print("Check: the same 2022 days')])   # same squares, grid and formulas

print("Opening the ECMWF archive...", flush=True)
ID = "ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual"
top = dynamical_catalog.open(ID, chunks=None)
levels = dynamical_catalog.open(ID, group="pressure_level", chunks=None)
soil = sorted(v for v in top.data_vars if v.startswith("soil_temperature"))
assert soil, f"no sea temperature variable, found: {sorted(top.data_vars)}"
NAME = {"u_component_of_wind": "wind_u", "v_component_of_wind": "wind_v", "specific_humidity": "specific_humidity",
        "mean_sea_level_pressure": "pressure_reduced_to_mean_sea_level", "sea_surface_temperature": soil[0]}
print("Sea temperature read from:", soil[0], flush=True)
elat, elon = top.latitude.values.astype("float64"), top.longitude.values.astype("float64")
assert len(elat) == 721 and len(elon) == 1440, f"unexpected grid {len(elat)} x {len(elon)}"
ey = np.argsort(elat)
ELAT = overlap_lat(elat[ey]).astype("float32"); ELON = overlap_lon(elon).astype("float32")
mean15 = lambda a: np.matmul(np.matmul(ELAT, a[..., ey, :]), ELON.T)[..., TO_OLD]

def pick(ds, name, when):
    return ds[name].sel(init_time=when, lead_time=np.timedelta64(0, "h").astype("timedelta64[ns]"), ensemble_member=0)

SEA025 = pick(top, "land_sea_mask_surface", np.datetime64("2024-09-01", "ns")).transpose("latitude", "longitude").values < 0.5

def grid_live(v, when, level=None):
    ds = top if level is None else levels
    a = pick(ds, NAME[v], when)
    if level is not None: a = a.sel(pressure_level=level)
    a = a.transpose(..., "latitude", "longitude").values.astype("float32")
    if v == "sea_surface_temperature":
        if np.nanmean(a) < 100: a = a + 273.15                               # one_day expects kelvin
        ok = SEA025 & np.isfinite(a)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = mean15(np.where(ok, a, 0.0).astype("float32")) / mean15(ok.astype("float32"))
        return np.where(SEA, out, np.nan).astype("float64")
    if v == "mean_sea_level_pressure" and np.nanmean(a) < 2000: a = a * 100  # expects pascal
    if v == "specific_humidity" and np.nanmean(a) > 0.1: a = a / 1000        # expects kg/kg
    return mean15(a).astype("float64")

print("Check: two days against ERA5...", flush=True)
check = pd.to_datetime(["2024-09-05", "2025-02-10"])
A = np.stack([one_day(d, grid_new) for d in check]); t0 = time.time()
B = np.stack([one_day(d, grid_live) for d in check])
print(f"(one day takes about {(time.time()-t0)/2:.0f} seconds on its own)")
bad = []
for k, name in enumerate(NAMES):
    ok = np.isfinite(A[..., k]) & np.isfinite(B[..., k])
    diff = (B[..., k][ok] - A[..., k][ok]).mean() / A[..., k][ok].std()
    error = np.abs(A[..., k][ok] - B[..., k][ok]).mean() / A[..., k][ok].std()
    link = np.corrcoef(A[..., k][ok], B[..., k][ok])[0, 1]
    print(f"  {name:13s} typical difference {error:.0%} of the normal spread, offset {diff:+.0%}, match {link:.3f}")
    if not link > 0.9: bad.append(name)
if bad:
    raise SystemExit(f"The check did not pass for {bad}. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

have = set(top.init_time.values.astype("datetime64[ns]"))
months = pd.period_range("2024-04", "2025-12", freq="M")
def path(m): return f"{OUT}/{m}.npy"
todo = [m for m in months if not os.path.exists(path(m))]
total, done, missing, T0 = sum(m.days_in_month for m in todo), 0, [], time.time()
def safe(d):
    if np.datetime64(d, "ns") not in have:
        return None
    try:
        return one_day(d, grid_live)
    except Exception as e:
        print("  failed:", d.date(), str(e)[:150], flush=True); return None
with ThreadPoolExecutor(4) as pool:
    for m in todo:
        days = pd.date_range(m.start_time, periods=m.days_in_month)
        jobs = {pool.submit(safe, d): n for n, d in enumerate(days)}
        x = np.full((len(days), len(cells), len(NAMES)), np.nan, "float32")
        lost = 0
        for f in as_completed(jobs):
            r = f.result(); done += 1
            if r is None: lost += 1; missing.append(str(days[jobs[f]].date()))
            else: x[jobs[f]] = r
            if done % 20 == 0 or done == total:
                used = (time.time()-T0)/60
                print(f"{m} | day {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
        if lost > 5:
            raise SystemExit(f"{m}: {lost} days could not be read. Run the cell again, and send me these lines if it repeats.")
        np.save(f"{OUT}/{m}.part.npy", x.astype("float16")); os.replace(f"{OUT}/{m}.part.npy", path(m))
data = np.concatenate([np.load(path(m)) for m in months])
np.savez_compressed("formation_live_2024_2025.npz", data=data, cells=cells, names=np.array(NAMES), first="2024-04-01")
print(f"Days missing: {len(missing)} {missing[:10]}")
print("ALL DONE. Download formation_live_2024_2025.npz and send it to me.")
