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

- Limits: tested on reanalysis weather, not on live data. The highest chances (above 20%) are a bit too high. 2023-2025 are still unused.
- Next: the final check on 2023-2025, which needs a new weather download (the current archive ends in January 2023).

## Data
- Storm records: NOAA IBTrACS (`data/storms_1980_2022.csv.gz`).
- Weather: ERA5 from WeatherBench 2 at 1.5 degrees.
