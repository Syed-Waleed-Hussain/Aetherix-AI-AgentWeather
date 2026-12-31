# AETHERIX AI | Karachi weather and air quality

**10Pearls project report · 31 December 2026**

[Vercel dashboard](https://aetherix-ai.vercel.app/) · [Streamlit dashboard](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/) · [Verification record](FINAL_VERIFICATION.md)

The latest verified local forecast was issued at **11:00 UTC on 31 December 2026**. The four LangGraph agents completed successfully and the ledger contains 192 predictions. Both dashboards show forecasts published by a GitHub Actions job that is scheduled every hour. Models are retrained daily on GitHub. Hopsworks holds the full training history and is updated from the development computer.

## Sources, gaps and forecast targets

The training archive covers 17,448 aligned hourly timestamps from 15 November 2024 through 11 November 2026 in Karachi local time. It combines Open-Meteo weather with CAMS-backed air quality. This historical source substitution remains subject to evaluator acceptance. Exploratory analysis covered missingness, distributions, hourly patterns, correlations and rain occurrence across the eight outputs.

The hourly pipeline groups samples by UTC hour, prefers eligible provider values field by field and preserves timestamps and source lineage. OpenWeather Unix timestamps are interpreted in UTC and wind speeds are converted from m/s to km/h. AQICN timestamps use their station offset. An earlier coordinate lookup returned station 13747 about 590 km away. The adapter now checks station identity, requires Karachi in the name and applies a 35 km radius. If needed, it searches for local candidates. Future readings and observations older than two hours are rejected.

OpenWeather passed a separate live check with a 191-second-old reading. Karachi station 11790 last reported on 4 March 2025 and failed freshness validation. The 31 December forecast used OpenWeather for temperature, humidity and wind. Explicitly enabled Open-Meteo modeled estimates supplied AQI, PM2.5, UV and precipitation. The dashboards name both sources and list the modeled fields.

Forward filling was disabled in the audited archive and current pipeline. Missing values carry flags. Classical estimators use training-set medians for missing predictors. Missing rainfall stays unknown. Explicit modeled supplementation can provide UV, AQI and lag history. Without adequate coverage, the runner records gaps. Modeled inputs are excluded from observed labels for refresh and live error monitoring.

Calendar features, changes, lags and rolling summaries use information available at issue time. Targets shift by 1 through 24 hours. The newest 24 rows have no +24-hour labels. Each horizon excludes unavailable labels and removes training examples whose targets cross the chronological split. The seasonal baseline uses the value 24 hours before each target. Rain occurrence means precipitation above 0 mm. A classifier estimates its probability because the archive lacks provider probabilities.

## Forecast quality

+24 h archived test results for the served classical or seasonal selection. All rows below use 2,594 cases each. Wind direction uses circular degree errors, and its R² compares squared circular error with the spread around the circular mean. Rain occurrence uses probability error, and its displayed R² is relative to the constant observed-frequency predictor. The rain selection metric remains Brier score.

| Metric | MAE | RMSE | R² |
|---|---:|---:|---:|
| Temperature | 0.594 | 0.852 | 0.8935 |
| Relative humidity | 5.394 | 8.066 | 0.7974 |
| Precipitation | 0.018 | 0.068 | -0.5071 |
| Rain occurrence probability | 0.151 | 0.257 | 0.2701 |
| Wind speed | 2.012 | 2.585 | 0.6180 |
| Wind direction | 15.575° | 23.720° | 0.6855 |
| UV index | 0.217 | 0.594 | 0.9381 |
| US AQI | 7.247 | 9.670 | 0.6432 |

The saved temperature comparison aligns the following models on the same 2,594 issue and target timestamps at +24 h. Test results assess the saved choices. Model promotion relies on validation.

| Model | MAE °C | RMSE °C | R² |
|---|---:|---:|---:|
| Seasonal naive | 0.578 | 0.854 | 0.8930 |
| Random Forest | 0.594 | 0.852 | 0.8935 |
| SARIMAX | 0.612 | 0.909 | 0.8788 |
| PyTorch LSTM | 0.731 | 1.058 | 0.8357 |

Source artifacts are artifacts/day3_5/test_predictions.csv and artifacts/day4b/model_comparison.csv in the trusted local archive. Random Forest had the lowest temperature RMSE. Seasonal naive had the lowest MAE. The full matched four-model comparison covers temperature. Classical models and seasonal baselines cover all eight outputs.

At +24 hours, seasonal naive was selected for precipitation and UV. Precipitation R² of −0.5071 means squared error exceeded the constant test-mean reference. Frequent dry hours make the small MAE misleading. The rain classifier improved Brier score to 0.0658 from 0.1179 for seasonal naive. Occurrence skill does not establish accurate rainfall amounts. Wet-hour errors and severe events need separate evaluation.

## Agent performance and advisories

The Forecast Agent applies the selected model for each metric and horizon. The Alert Agent evaluates thresholds and creates advice for the public, sensitive groups and outdoor workers. The Weather Report Agent asks Groq for a short news report and accepts it only when each figure and unit can be traced to the forecast. Otherwise it uses a template. The Drift Agent compares recent features with the training distribution and matured forecast errors with validation errors. SQLite retains the shared decisions and ledger for replay.

The 31 December runs generated no alerts. In each of two live report runs, the configured Groq model failed with 404 because it had been retired, and the fallback model succeeded in 1.5 to 1.9 seconds. That is 2 failed calls out of 4, both from one cause, with a grounded report delivered each time. The sample is too small for a general failure rate. The audit stores the prompt, response, model, latency, status and failure category for every attempt. Tests cover rate limits, rejection of ungrounded text, fallback and redaction.

The +24 h threshold comparison measures pointwise detections against archived values on the same 2,594 cases per metric. It evaluates the elevated thresholds. Results describe archived data, including modeled AQI.

| Signal | Threshold | True positives | False positives | Missed positives |
|---|---:|---:|---:|---:|
| Humidity | 90% | 0 | 0 | 211 |
| UV | 6 | 180 | 51 | 53 |
| AQI | 101 | 202 | 84 | 89 |
| Heat | 38°C | 0 | 0 | 0 |
| Hourly precipitation | 7.5 mm | 0 | 0 | 0 |
| Wind speed | 40 km/h | 0 | 0 | 0 |

Humidity at +24 h missed all elevated observations in this cohort. Heat, heavy-rain and wind cases had zero reference exceedances at these thresholds, so their detection rates could not be estimated. Circular shift, rain probability and audience-specific precautions were covered by rule tests. Confirmed operational hazards and event-level advisory quality remain unmeasured.

## Explainability

EDA was regenerated for 17,448 hourly rows and produced eight plots. Forecast evidence includes exact interventional SHAP from the saved +24 h scalar Ridge wind-speed and AQI models. Each result uses 64 training background rows and 64 held-out positions. Maximum additivity residuals were 5.33e-15 and 4.26e-14 respectively. The method explains pre-clipping model output and has limits for correlated inputs. Forests, circular wind-direction models, SARIMAX, LSTM and seasonal naive are outside this implementation.

## Drift evidence

The input checks flag a Kolmogorov–Smirnov statistic of at least 0.25 or a missing-rate change of at least 10 percentage points. Model drift requires matched errors above validation error and at least 1.5 times that reference.

| Issue in UTC | Feature flags | Forecast error evidence | Interpretation |
|---|---:|---|---|
| 11 November, 18:00 | 8 | 56 flagged comparisons in the archived snapshot | Historical evidence for review |
| 25 December, 10:00 | 13 of 17 | No matched observed errors available | Input shift only. No retraining request. |
| 31 December, 11:00 | 10 | No matched observed errors available | After the repair below. Input shift only. |

Earlier runs flagged calendar features such as day of year every time, because a recent window always differs from a full year. Calendar features are now excluded and recent data is compared with training hours from the same season. Each remaining flag is stored with its time, metric, drift type, score, threshold and action.

## Issues and fixes

| Issue | Fix |
|---|---|
| Public dashboards were tied to a frozen November file | An hourly job can publish sanitized JSON that both dashboards validate before use |
| The Groq model was retired by the provider | Automatic retry with a supported model |
| The LLM did not write the report | Groq writes it and a fact check guards it |
| Drift was flagged on every run | Same-season comparison without calendar features |
| AQICN returned distant or stale stations | Name, distance and age checks reject them, and the modeled fallback is labeled |

## Automation and release status

The public-feed job runs the real pipeline on a GitHub-hosted runner without Hopsworks. It publishes to a data-only branch, refuses AQICN station data and credentials, and can be stopped with one repository variable. The first [complete hosted run](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52966812305) succeeded on 31 December 2026. Freshness is calculated from the issue time. A forecast is fresh for 2 hours, stale until 24 hours and historical after that.

The training job is scheduled daily and is also started by the feed when forecast errors drift. It rebuilds the features from the saved history and the newest Open-Meteo days, then compares a new model with the live one for all 192 metric and hour combinations. The last 28 days are never used for fitting. The first 14 of them choose the candidate and the last 14 decide. A new model must have at least 2% lower error than the live model and must beat the seasonal baseline. Rain models also need at least 24 wet and 24 dry hours in each window. The first [training run](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52973284121) replaced 30 models, kept 114 and skipped 48 rain models. The next [feed run](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52973969978) used all 30.

Some gains are large and some are small. Two weeks of dry December weather decided them, so they show that the new models fit the current season better, not that they are better all year.

Hopsworks project `aetherix_agentweather` holds the 17,448-row feature history, 18,504 hours of training data and 17,899 hours of OpenWeather air-pollution history. Each table was read back and compared after the upload. `scripts/hopsworks_job.py` stores hourly runs in six log tables, reads the training data back, trains from it and registers the models. The Hopsworks key is deliberately not on GitHub, so these jobs run only on the development computer. Every upload first checks that the project is still on the free plan and stays within 200 MB and 200 jobs a day. On 31 December that limit left four of the eleven model packages for a later run. The two older GitHub workflows that need the key stay switched off.

A separate PM2.5 model is trained on OpenWeather's own history. Its test error in µg/m³ is 1.32 at 1 hour, 5.81 at 6, 8.53 at 12 and 11.99 at 24, against 8.62 for the seasonal baseline. It is therefore not used for the 24-hour dashboards.
