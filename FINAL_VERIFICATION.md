# Final verification | 1 January 2027

[Vercel dashboard](https://aetherix-ai.vercel.app/) · [Streamlit dashboard](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/) · [Project report](FINAL_PROJECT_REPORT.md) · [Setup](README.md)

**The public feed and daily training run on GitHub, and both dashboards show the result. Hopsworks is updated by two scheduled tasks on the development computer, not by a hosted schedule.**

| Label | Meaning |
|---|---|
| LIVE | Ran against the real provider or public site |
| LOCAL | Ran real models or builds on the development machine |
| FIXTURE | Ran with test data or test doubles |
| BLOCKED | Needs an external approval, account setting or provider |

## Results

| Check | Result | Evidence |
|---|---|---|
| Hourly pipeline | LIVE | Request `37189353-67b4-4a6d-bcaf-29f6874800f0`, issue 31 December 11:00 UTC. 192 predictions. All four agents `ok`. |
| Input sources | LIVE | OpenWeather supplied temperature, humidity and wind. Open-Meteo modeled estimates supplied AQI, PM2.5, UV and precipitation. |
| AQICN | LIVE | A community sensor at the University of Karachi (`A401143`, 14 km away) gave a measured AQI of 111 on 1 January, against 83 in the modeled data for the same hour. It is stored locally for comparison only. The AQICN service sometimes times out, as it did in the 16:10 and 17:10 runs, and the run then continues without the reading. Station 11790 (last reading 4 March 2025) and a station 1,069 km away are still rejected. |
| Groq news report | LIVE | The configured `llama-3.3-70b-versatile` returned 404 because it is retired. `openai/gpt-oss-20b` then succeeded in 1.5 s and passed the fact check. Both attempts were logged. |
| Drift | LIVE | The forecast issued on 1 January at 17:00 PKT was the first with real forecast-error drift: 4 forecast errors and 10 input features were above their limits, and a retraining review was requested. [Run 53137911896](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/53137911896). |
| Public feed build | LOCAL | Built from the live run at 143 KB and passed the validation the dashboards use. |
| Feed publishing step | LOCAL | Two consecutive publishes to a throwaway local Git repository appended without force-push. |
| React on the live feed | LOCAL | After the redesign, all eight pages and the not-found page were loaded at 360, 768, 1280 and 1440 px. None scrolled sideways, each had one main heading, and every control had a name. |
| Streamlit on the live feed | LOCAL | Overview, Report, Agents, Models and Monitoring were checked in the browser after the redesign. All seven pages rendered in the app test. |
| Alerts for all three audiences | FIXTURE | No live run has crossed an alert threshold yet. |
| Python suite | LOCAL | 210 passed, 2 skipped. The skipped tests are the opt-in Hopsworks live read and a check that needs `jq`, which GitHub CI has. |
| Clean checkout without secrets, models or data | LIVE | [CI run 53141296164](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/53141296164) on `main`: 210 passed, 2 skipped, and 19 frontend tests passed with the production build. It runs the `jq` check and skips the test that needs local model files. |
| Frontend | LOCAL | 19 tests passed. TypeScript and the production build passed. |
| Workflow lint | LOCAL | `actionlint` passed on all six workflows on 31 December. Three were edited on 1 January and checked only as valid YAML and by the tests. |
| Hosted feed run | LIVE | [Run 52966812305](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52966812305) produced 192 predictions from OpenWeather and Open-Meteo, wrote the Groq report and published the feed. It was started by hand. |
| Vercel site | LIVE | Checked on 1 January after the redesign. It showed the forecast issued at 22:00 PKT as live, without console errors. The project is not connected to Git, so a new version has to be deployed by hand. |
| Streamlit site | LIVE | Checked at the same time. All seven pages opened and showed the same issue time and values as Vercel. It updates itself from `main`. It sleeps when idle and then needs a wake-up click. |
| Hourly automation on GitHub | LIVE | The timer kept the feed running through 1 January. The last 27 feed runs all succeeded, 24 started by the timer or by hand and 3 by GitHub's own schedule. |
| Daily training schedule | LIVE | [Run 53132156065](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/53132156065) was started by GitHub's own schedule on 1 January at 11:29 UTC, about eight hours late. It compared 192 models on 18,528 hours, replaced 9, kept 135 and skipped 48 rain models. |
| Hopsworks jobs hosted on GitHub | BLOCKED | They need the Hopsworks key as a GitHub secret. It was kept off GitHub on purpose, so `scripts.hopsworks_job` does this work locally. |
| Training started by the hourly timer | LIVE | [Run 53157952896](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/53157952896) was started by the timer on 1 January at 15:21 UTC. It replaced 44 models, kept 100 and skipped 48 rain models because the test weeks had too few rainy hours. |
| Replaced models in the live feed | LIVE | [Run 52973969978](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52973969978) used all 30 replaced models. |
| Team alert for drift | LIVE | Input drift opened [issue 2](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/issues/2) and forecast-error drift opened [issue 3](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/issues/3). |
| Drift-triggered training | FIXTURE | The live drift on 1 January did not start a training run, because the daily one had finished within the last 12 hours and the job skips training in that case. The step that starts it is covered by tests only. |
| Training history in Hopsworks | LIVE | `aetherix_hourly_weather_features` 17,448 rows, `aetherix_training_hours` 18,528 rows and `aetherix_openweather_air` version 2 with 17,754 rows, all read back and compared. |
| Training from Hopsworks | LIVE | On 1 January, 192 models were compared on the 18,528 hours read back from the Feature Store. 45 were replaced, 99 kept and 48 rain models skipped. A full pipeline run with the new models gave 192 valid forecasts, 42 of them from gradient boosting. |
| Daily Hopsworks job | LIVE | The 1 January run ended with exit code 1. Training and registration succeeded, but the air-pollution upload failed. That step was repaired and then succeeded when run on its own. A complete daily run without errors has not happened yet. |
| Hourly Hopsworks job | LIVE | The scheduled run of 1 January, 16:10, ended with exit code 0. It stored and verified 20 waiting runs, 15 of them hours missed while the computer was off, and recovered from two Hopsworks errors. |
| OpenWeather PM2.5 model | LIVE | Trained on 17,921 hours of OpenWeather history. Test MAE (µg/m³) against the baseline of 8.62: 0.80 at 1 h, 5.08 at 6 h, 7.92 at 12 h and 9.79 at 24 h. |
| Hopsworks log tables | LIVE | A separate read on 1 January found 215 raw observations, 11 feature rows, 4,992 forecasts, 104 agent decisions, 38 LLM calls and 286 drift records. There are no duplicate IDs. The forecasts cover all 24 hours from 31 December 12:00 to 1 January 11:00 UTC. |
| Hopsworks Model Registry | LIVE | Ten of eleven packages are registered and verified by download: the LSTM, SARIMAX, the OpenWeather PM2.5 model (version 2), and the rain, humidity, temperature, AQI, UV, wind direction and wind speed models. The models in version 1 of all ten packages were loaded and gave valid forecasts. |
| Remaining registration | BLOCKED | `aetherix_daily_models` holds 62 models in 33 MB. All 62 load and forecast locally. It does not fit in the daily upload limit that was left on 1 January. The daily job registers it once there is room, and skips it if it is already there. |

The local evidence is in `outputs/audit31/`, which Git ignores.

## Defects found and repaired

| Defect | Repair |
|---|---|
| The configured Groq model was retired, so every LLM call failed | Automatic retry with a supported model |
| The LLM only ordered sections and did not write a report | It now writes the news report. Text with an untraceable figure is rejected and the template is used. |
| Failed LLM attempts were merged into one record | One log row per attempt with model, status, failure and latency |
| Drift flagged calendar features on every run | Calendar features are excluded, and recent data is compared with the same season |
| The drift log lacked metric, type, score, threshold and action | One typed event per flag |
| Alerts stored advice for one audience | Each alert stores advice for all three |
| Keys pasted with a stray space or line break made both providers fail on the first hosted run | Surrounding whitespace is removed before use |
| Public dashboards could only show a frozen file | Hourly sanitized feed with validation, freshness labels and archive fallback |
| Updating a stored row crashes the Hopsworks write job and blocks the table | Stored rows are never rewritten, and OpenWeather hours are stored only once they are 7 days old |
| Plain `pytest` collected a third-party suite | `pytest.ini` limits collection to `tests` |

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
git diff --check
```

Activation steps are in the [deployment guide](DEPLOYMENT_GUIDE.md#public-live-feed). Requirement status is in the [submission checklist](docs/FINAL_SUBMISSION_CHECKLIST.md).
