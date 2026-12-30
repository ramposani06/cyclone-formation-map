# Cyclone Formation Map

Estimates the chance that a new tropical cyclone forms in each 5 x 5 degree ocean square within 48 hours and 5 days.

**Research only, on past storms. Not an official forecast or warning.** It is separate from [cyclone-weather-ai](https://github.com/ramposani06/cyclone-weather-ai), which forecasts where existing storms go.

## Status
- Rules written: [RULES.md](RULES.md).
- Baseline done (where storms usually form at that time of year): [results/baseline.txt](results/baseline.txt).
- Next: download daily weather (`src/get_era5.py`), then train and compare.

## Data
- Storm records: NOAA IBTrACS (`data/storms_1980_2022.csv.gz`).
- Weather: ERA5 from WeatherBench 2 at 1.5 degrees.
