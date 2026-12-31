# Cyclone Formation Map

Estimates the chance that a new tropical cyclone forms in each 5 x 5 degree ocean square within 48 hours and 5 days.

**Research only, on past storms. Not an official forecast or warning.** It is separate from [cyclone-weather-ai](https://github.com/ramposani06/cyclone-weather-ai), which forecasts where existing storms go.

## Status
- Rules written: [RULES.md](RULES.md).
- Baseline done (where storms usually form at that time of year): [results/baseline.txt](results/baseline.txt).
- Model 1 (`src/train.py`, `model1.joblib`) passed the rule on 2016-2022: [results/model1.txt](results/model1.txt).

| 2016-2022 | 48 h usual places | 48 h model | 5 days usual places | 5 days model |
|---|---|---|---|---|
| Brier score (lower is better) | 0.000750 | 0.000716 | 0.001853 | 0.001798 |
| Formations inside the top 5% of square-days | 51% | 87% | 52% | 73% |

- **Final check on 2023-2025 (unused until then, run once): passed.** [results/final.txt](results/final.txt)

| 2023-2025 | 48 h usual places | 48 h model | 5 days usual places | 5 days model |
|---|---|---|---|---|
| Brier score (lower is better) | 0.000713 | 0.000683 | 0.001764 | 0.001720 |
| Formations inside the top 5% of square-days | 55% | 85% | 55% | 73% |

- **Live weather check (ECMWF, April 2024 to December 2025): passed.** [results/live.txt](results/live.txt) Better than usual places by 3.4% at 48 hours (ERA5 inputs: 4.0%) and 1.0% at 5 days (ERA5: 2.2%). The live archive had no 600 hPa humidity before 2025-01-15; from that date live and ERA5 scores are about equal (split added after seeing the result).
- Limits: not yet tested on real-time daily forecasts. The highest chances (above 20%) are a bit too high. The 2023-2025 storm records are partly provisional.
- **Live map script** (`src/live_map.py`, research only): makes a forecast table and map from the newest ECMWF weather, stops if a value is missing, and keeps each day's forecast for later scoring. It matches the tested model on past dates; its download part has only been practice-run.

## What the forecast means
- A "formation" is the first time a storm reached tropical storm strength (34 kt) in NOAA IBTrACS. This can be later than the storm's true birth.
- It is a current-condition forecast: it uses the weather at 00 UTC (and 1 and 3 days before), not forecasts of future weather.
- The live map stops if a value is missing, or if a map average is far outside past values. This guard does not catch small shifts.

## Daily forecasts
A GitHub job runs the live map once a day and saves the result in [forecasts/](forecasts/). Research only, not a warning. The job also scores them a week after each window ends: [forecasts/SCORES.md](forecasts/SCORES.md).

## Calibration test
Correcting the chances (isotonic regression learned on 1980-2015) did **not** pass its rule: on 2016-2025 the Brier gain was too small to be sure ([results/calibration.txt](results/calibration.txt)). The live map still shows the raw chances.

## Blend with a neural network (passed)
Half model 1 and half a small neural network beats model 1 on 2016-2022 ([results/wide_blend.txt](results/wide_blend.txt)) and on 2023-2025 ([results/blend.txt](results/blend.txt)). The network is `blend_net.joblib`. The daily forecasts include it since 2026-12-31, saved beside model 1 (`blend_DATE.csv`, `map_blend_DATE.png`). A wider-area, longer-memory test did not pass.

## Data
- Storm records: NOAA IBTrACS (`data/storms_1980_2022.csv.gz`).
- Weather: ERA5 from WeatherBench 2 at 1.5 degrees.
