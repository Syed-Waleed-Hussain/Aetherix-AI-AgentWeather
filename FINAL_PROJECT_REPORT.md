# AETHERIX AI final project report

Audit date 11 December 2026 PKT. The supplied 10Pearls rubric yielded **38.2% original implementation**, **91.2% final implementation** and **64.7% final operational coverage**. Scores use 34 equally weighted criteria with credit for full passes only. The [audit matrix](docs/10PEARLS_COMPLIANCE_AUDIT.md) records the status, evidence and remaining limitation for each criterion.

## Data and system

OpenWeather Current Weather and AQICN now have credential-safe adapters. Current samples retain provider timestamps and feed provenance. The hourly runner selects observations by UTC hour and field-level source priority, stores normalized raw samples in SQLite and applies the historical dataset's feature engineering. It preserves missing values and records provider failures separately. Open-Meteo modeled gap filling requires explicit selection. The preserved historical archive already used Open-Meteo and CAMS-backed air quality. This is a provider substitution for the original requirement, and the evaluator still needs to accept it or supply replacement history.

The graph records Forecast, Alert, Weather Report and Drift decisions in one shared state. The first decision and all issued forecasts commit together in SQLite. Alerts apply configured thresholds, with circular wind shift evaluated only during strong winds. The report offers a deterministic template and optional Groq section ordering. LLM audit fields include the allowlisted prompt, approved layout, duration and classified failure. The dashboard shows a historical issue, observed current inputs, provider-modeled inputs or an archived current run based on actual provenance and age.

The hourly and daily workflows target a persistent self-hosted runner. The optional Hopsworks pipeline uses six offline groups for raw observations, processed feature vintages, forecast rows, agent steps, LLM audit and drift events. A local outbox preserves pending writes. Temperature refresh compares Ridge and Random Forest candidates on a new common validation cohort for the +24 h slot. It reads Feature Store rows, checks data quantity, excludes modeled temperatures as labels and prevents cross-split target availability. Activation requires a verified registry download. Daily and drift-triggered production refresh remain unverified.

## Forecast quality

+24 h archived test results for the served classical or seasonal selection. All rows below use 2,594 cases each. Wind direction uses circular degree errors. Rain occurrence uses probability error, and its displayed R² is relative to the constant observed-frequency predictor. The rain selection metric remains Brier score.

| Metric | MAE | RMSE | R² |
|---|---:|---:|---:|
| Temperature | 0.594 | 0.852 | 0.8935 |
| Relative humidity | 5.394 | 8.066 | 0.7974 |
| Precipitation | 0.018 | 0.068 | -0.5071 |
| Rain occurrence probability | 0.151 | 0.257 | 0.2701 |
| Wind speed | 2.012 | 2.585 | 0.6180 |
| Wind direction | 15.575° | 23.720° | — |
| UV index | 0.217 | 0.594 | 0.9381 |
| US AQI | 7.247 | 9.670 | 0.6432 |

The saved temperature comparison aligns the following models on the same 2,594 issue and target timestamps at +24 h. Test results assess the saved choices. Model promotion relies on validation.

| Model | MAE °C | RMSE °C | R² |
|---|---:|---:|---:|
| Seasonal naive | 0.578 | 0.854 | 0.8930 |
| Random Forest | 0.594 | 0.852 | 0.8935 |
| SARIMAX | 0.612 | 0.909 | 0.8788 |
| PyTorch LSTM | 0.731 | 1.058 | 0.8357 |

Source artifacts are artifacts/day3_5/test_predictions.csv and artifacts/day4b/model_comparison.csv in the trusted local archive. The negative precipitation R² and seasonal naive MAE are material limits. Model class complexity did not imply lower holdout error.

## Agent performance and advisories

The historical run issued all 192 forecasts with successful statuses for all four agents. Forecast and drift took 24.624 s and 6.262 s in the recorded local run. Alert and report elapsed time rounded to 0.000 s at millisecond precision. The graph identified two advisory windows for that issue, humidity and UV. Drift evaluated 17 inputs and 192 recent errors, flagging eight features and 56 metric-horizon model checks. Those checks compare against historical validation and require review before attributing the changes to model degradation.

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

## Release status

The workspace is ready for a local 10Pearls technical demonstration. Full submission still requires a working public endpoint, verified hosted workflows, production Feature Store and Registry evidence, live source qualification, and a decision on historical provider substitution. The current automation refreshes one forecast slot and does not meet the full multi-metric retraining objective. No production model retraining, cloud write, commit, push or deployment occurred. Total spend was PKR 0. See [verification details](FINAL_VERIFICATION.md) and [remaining work](docs/10PEARLS_REMAINING_WORK.md).
