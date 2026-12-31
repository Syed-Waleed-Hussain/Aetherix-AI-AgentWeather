# Final verification | 31 December 2026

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
| AQICN | BLOCKED | Karachi station 11790 last reported on 4 March 2025. The coordinate lookup returned a station 1,069 km away. Both were rejected, as intended. |
| Groq news report | LIVE | The configured `llama-3.3-70b-versatile` returned 404 because it is retired. `openai/gpt-oss-20b` then succeeded in 1.5 s and passed the fact check. Both attempts were logged. |
| Drift | LIVE | 10 input flags and no matched forecast errors. No retraining request. |
| Public feed build | LOCAL | Built from the live run at 143 KB and passed the validation the dashboards use. |
| Feed publishing step | LOCAL | Two consecutive publishes to a throwaway local Git repository appended without force-push. |
| React on the live feed | LOCAL | Desktop and 375 px views rendered. No console errors or sideways overflow on the pages measured. |
| Streamlit on the live feed | LOCAL | Overview checked in the browser. All pages rendered in the app test with a fixture feed. |
| Alerts for all three audiences | FIXTURE | The live run crossed no alert threshold. |
| Python suite | LOCAL | 198 passed, 1 skipped. The skipped test is the opt-in Hopsworks live read. |
| Clean checkout without secrets, models or data | LOCAL | 182 passed, 2 skipped. |
| Frontend | LOCAL | 18 tests passed. TypeScript and the production build passed. |
| Workflow lint | LOCAL | `actionlint` passed on all six workflows. |
| Hosted feed run | LIVE | [Run 52966812305](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52966812305) produced 192 predictions from OpenWeather and Open-Meteo, wrote the Groq report and published the feed. It was started by hand. |
| Vercel site | LIVE | Shows the forecast published by GitHub. |
| Streamlit site | LIVE | Shows the same forecast. It sleeps when idle and then needs a wake-up click. |
| Hopsworks jobs hosted on GitHub | BLOCKED | They need the Hopsworks key as a GitHub secret. It was kept off GitHub on purpose, so `scripts.hopsworks_job` does this work locally. |
| Daily training on GitHub | LIVE | [Run 52973284121](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52973284121), started by hand, compared 192 models on 18,504 hours. It replaced 30, kept 114 and skipped 48 rain models because the test weeks had too few rainy hours. |
| Replaced models in the live feed | LIVE | [Run 52973969978](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52973969978) used all 30 replaced models. |
| Team alert for drift | LIVE | [Run 52983427213](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52983427213) opened [issue 2](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/issues/2). |
| Drift-triggered training | FIXTURE | Covered by tests. No live forecast error has crossed the threshold yet. |
| Training history in Hopsworks | LIVE | `aetherix_hourly_weather_features` 17,448 rows, `aetherix_training_hours` 18,504 rows and `aetherix_openweather_air` 17,899 rows, all read back and compared. |
| Training from Hopsworks | LIVE | 192 models compared on the 18,504 hours read back from the Feature Store. It replaced 31, kept 113 and skipped 48. |
| OpenWeather PM2.5 model | LIVE | Trained on 17,899 hours of OpenWeather history. Test MAE (µg/m³) against the baseline of 8.62: 1.32 at 1 h, 5.81 at 6 h, 8.53 at 12 h and 11.99 at 24 h. |
| Hopsworks log tables | LIVE | Two runs uploaded and read back. Totals: 148 raw observations, 2 feature rows, 384 forecasts, 8 agent decisions, 4 LLM calls and 22 drift records. |
| Hopsworks Model Registry | LIVE | Seven entries registered and checked by downloading them again: the LSTM, SARIMAX, the OpenWeather PM2.5 model, and the rain, humidity, AQI and wind speed models. |
| Remaining registrations | BLOCKED | The temperature, UV, wind direction and daily refresh models wait for the 200 MB daily upload limit to reset. |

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
| Plain `pytest` collected a third-party suite | `pytest.ini` limits collection to `tests` |

On the published revision `4cb1e06`, the Hopsworks pilot command imports `reviewed_pilot`, which was never committed. The hourly and daily commands are unaffected. This working tree contains the missing code.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
git diff --check
```

Activation steps are in the [deployment guide](DEPLOYMENT_GUIDE.md#public-live-feed). Requirement status is in the [submission checklist](docs/FINAL_SUBMISSION_CHECKLIST.md).
