"""Score the saved daily forecasts against storms that later formed (NOAA IBTrACS). Research only.
A forecast is scored once its window ended at least 7 days ago and the storm records reach past it.
Run from the repo root: python src/score.py [storm file, for testing]"""
import sys, glob, os, datetime as dt
import numpy as np, pandas as pd
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       "v04r01/access/csv/ibtracs.last3years.list.v04r01.csv")
WINDOWS = ((48, "48h", "48 hours"), (120, "120h", "5 days"))

args = dict(usecols=["SID", "ISO_TIME", "LAT", "LON", "USA_WIND"], keep_default_na=False, na_values=["", " "], low_memory=False)
if len(sys.argv) > 1: ib = pd.read_csv(sys.argv[1], **args)
else: ib = pd.read_csv(URL, skiprows=[1], **args)          # the second line holds units
ib["ISO_TIME"] = pd.to_datetime(ib.ISO_TIME); ib["USA_WIND"] = pd.to_numeric(ib.USA_WIND, errors="coerce")
latest = ib.ISO_TIME.max()
f = ib[ib.USA_WIND >= 34].sort_values("ISO_TIME").groupby("SID").first().reset_index()   # first time at tropical storm strength
today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
square = lambda lat, lon: (np.floor((lat + 40)/5).astype(int), np.floor((lon + 180)/5).astype(int) % 72)
print(f"storm records reach {latest}")

rows = []
for path in sorted(glob.glob("forecasts/forecast_*.csv")):
    day = pd.Timestamp(os.path.basename(path)[9:19])
    both = pd.read_csv(path); other = path.replace("forecast_", "blend_")
    if os.path.exists(other): both = both.merge(pd.read_csv(other)[["lat", "lon", "blend_48h", "blend_120h"]], on=["lat", "lon"])
    j, i = square(both.lat.values, both.lon.values)
    for hours, key, name in WINDOWS:
        end = day + pd.Timedelta(hours=hours)
        if today < end + pd.Timedelta(days=7) or latest < end: continue
        new = f[(f.ISO_TIME > day) & (f.ISO_TIME <= end) & (f.LAT >= -40) & (f.LAT < 40)]
        fj, fi = square(new.LAT.values, new.LON.values)
        hit = set(zip(fj, fi))
        o = np.array([(a, b) in hit for a, b in zip(j, i)], float)
        for method, column in (("usual places", f"usual_{key}"), ("model 1", f"chance_{key}"), ("blend", f"blend_{key}")):
            if column not in both: continue
            p = both[column].values
            flagged = sum((p > p[k]).sum() < 34 for k in np.nonzero(o)[0])
            rows.append(dict(date=str(day.date()), window=name, method=method, brier=round(float(((p - o)**2).mean()), 7),
                             storm_squares=int(o.sum()), flagged_top34=int(flagged), made_utc=both.made_utc.iloc[0]))

lines = ["# Scores of the saved daily forecasts", "",
         "Research only. Updated by the daily job. Lower Brier score is better. Recent storm records are provisional and can change.", ""]
if not rows:
    lines.append("Nothing to score yet. The first scores appear about a week after a forecast window ends.")
else:
    s = pd.DataFrame(rows)
    s.to_csv("forecasts/scores.csv", index=False)
    for _, key, name in WINDOWS:
        x = s[s.window == name]
        if x.empty: continue
        lines += [f"## {name}", "", "| Method | Days | Mean Brier | Storm squares | In the top 34 squares |", "|---|---|---|---|---|"]
        for method, g in x.groupby("method", sort=False):
            lines.append(f"| {method} | {len(g)} | {g.brier.mean():.6f} | {g.storm_squares.sum()} | {g.flagged_top34.sum()} |")
        lines.append("")
    lines.append("A few weeks of days are too few to rank the methods.")
open("forecasts/SCORES.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
