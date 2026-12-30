# Cyclone Formation Map: rules, written before any result

Research only, on past storms. Not an official forecast or warning.

- Formation: the first time a storm in NOAA IBTrACS reaches 34 kt (tropical storm strength).
- Map: 5 x 5 degree squares, 40S to 40N, all oceans. A square is used if a storm crossed it over sea in 1980-2015.
- Forecast: issued once a day at 00 UTC. Will a storm form in this square in the next 48 hours? In the next 5 days?
- Train on 1980-2015. Develop on 2016-2022. 2023-2025 stay unused for the final check.
- Baseline to beat: how often storms formed in that square at that time of year in 1980-2015.
- A model passes only if its Brier score (lower is better) beats the baseline at both 48 hours and 5 days, with a 95% range that excludes zero when whole months are resampled.
