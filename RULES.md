# Cyclone Formation Map: rules, written before any result

Research only, on past storms. Not an official forecast or warning.

- Formation: the first time a storm in NOAA IBTrACS reaches 34 kt (tropical storm strength).
- Map: 5 x 5 degree squares, 40S to 40N, all oceans. A square is used if a storm crossed it over sea in 1980-2015.
- Forecast: issued once a day at 00 UTC. Will a storm form in this square in the next 48 hours? In the next 5 days?
- Train on 1980-2015. Develop on 2016-2022. 2023-2025 stay unused for the final check.
- Baseline to beat: how often storms formed in that square at that time of year in 1980-2015.
- A model passes only if its Brier score (lower is better) beats the baseline at both 48 hours and 5 days, with a 95% range that excludes zero when whole months are resampled.

## Model 1, written before training
- Inputs per square and day: the ERA5 weather at 00 UTC, its change over 1 and 3 days, neighbouring squares, difference from what is normal there that month, place, date, and the baseline's probability.
- No storm records as inputs (the best track knows afterwards which weak systems grew).
- Gradient boosting (scikit-learn), one model for 48 hours and one for 5 days. All settings are fixed before the run except the number of trees, chosen by fitting 1980-2009 and checking 2010-2015.
- The baseline probability for a training day leaves that day's own year out.
- Judged once on 2016-2022 by the pass rule above. 2023-2025 are not downloaded.

## Final check, written before the 2023-2025 data is downloaded
- Model: model1.joblib as it is, no retraining or changes.
- Days: every day from 2023-01-01 to 2025-12-31. Baseline: the same 1980-2015 one.
- Weather: ERA5 from Google's 0.25 degree copy, averaged to the 1.5 degree grid (src/get_new.py checks it matches on 2022 days).
- Passes by the same rule as above, at both 48 hours and 5 days. Run once.

## Live weather check, written before the download
- Live source: ECMWF IFS ensemble control at lead 0 (dynamical.org, from April 2024), averaged to the same grid with the same formulas (src/get_live.py).
- Test: model1.joblib, unchanged, on 2024-04-01 to 2025-12-31 with these inputs instead of ERA5.
- The live map is built only if the model still beats the baseline at both 48 hours and 5 days (95% range excluding zero, whole months resampled). The ERA5 result on the same days is shown beside it.
- If it does not, any correction is fitted on 2024 only and judged on 2025.

## Calibration, written before it is run
- Why: the highest chances are too high and some low ones too low. This was seen on 2016-2025, so those years are not a fresh test.
- Method: isotonic regression, one for 48 hours and one for 5 days, learned only from 1980-2015. That period is cut into six blocks of six years; each block is forecast by a copy of model 1 (same settings and number of trees) trained on the other five. model1.joblib is not changed.
- Pass: on 2016-2025 (ERA5), the corrected chances have a lower Brier score than the raw ones at both 48 hours and 5 days, 95% range excluding zero, whole months resampled. The live-type weather result (2025-01-15 to 2025-12-31) is shown, with no rule.
- If it passes, the live map shows the corrected chance beside the raw one, and both are saved. The real test is the daily forecasts from 2026-12-31 on.

## Moving-weather test (model 2), written before training
- Idea: weather systems move, so give each square the weather 1 day ago 5 degrees east and west, and 3 days ago 15 degrees east and west.
- Added inputs: vort850_max, vort850_mean, mslp_min, q600_mean, div200_mean at those four places (20 inputs). Everything else is as in model 1, including how the number of trees is chosen. Train 1980-2015.
- Pass: on 2016-2022 the Brier score is lower than model 1's at both 48 hours and 5 days, 95% range excluding zero, whole months resampled. These years have been used before, so a pass would still need the daily forecasts to confirm it.
- 2023-2025 are not scored in this test. model1.joblib and the live map are not changed.

## New-measurements test (model 3), written before the download
- Added inputs: 700 hPa spin (mean, max), 850 hPa convergence (mean, max), total water vapour, 500 hPa height (src/get_more.py). Everything else as in model 1. Train 1980-2015.
- Pass: on 2016-2022 the Brier score is lower than model 1's at both 48 hours and 5 days, 95% range excluding zero, whole months resampled. These years have been used before. 2023-2025 are downloaded only if it passes.

## Wider-area test and blend test, written before training
- Wider area and longer memory: for vort850_mean, q600_mean, div200_mean, mslp_mean and shear_mean, the difference from the 1980-2015 monthly normal, averaged over a 35 x 15 degree area and over the last 5 and the last 20 days (10 inputs added to model 1; same way of choosing trees).
- Blend: half model 1's chance and half the chance from a neural network (64 and 32 units, alpha 0.001, batch 2048, 30 passes) on model 1's inputs, same training rows.
- Both train on 1980-2015 and are compared with model 1 on 2016-2022. Because two ideas are tried, each needs a lower Brier score at both 48 hours and 5 days with a 97.5% range excluding zero, whole months resampled. 2023-2025 are not scored.

## Blend confirmation, written before it is run
- The same blend (same settings, random seed 0) on 2023-2025 with ERA5, and on 2025-01-15 to 2025-12-31 with live-type weather. These years were seen with model 1, but the blend was not chosen on them.
- Pass: lower Brier score than model 1 at both 48 hours and 5 days on 2023-2025, 95% range excluding zero. Live-type weather and two other random seeds are shown with no rule.
- If it passes, the live map may show the blend beside model 1. model1.joblib is not changed.
