# Final verification | 31 December 2026

[Vercel dashboard](https://aetherix-ai.vercel.app/) · [Streamlit dashboard](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/) · [Project report](FINAL_PROJECT_REPORT.md) · [Setup](README.md)

**The hourly public feed runs on GitHub and both dashboards show it. The Hopsworks hourly and daily jobs are not running.**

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
| Python suite | LOCAL | 185 passed, 1 skipped. The skipped test is the opt-in Hopsworks live read. |
| Clean checkout without secrets, models or data | LOCAL | 182 passed, 2 skipped. |
| Frontend | LOCAL | 18 tests passed. TypeScript and the production build passed. |
| Workflow lint | LOCAL | `actionlint` passed on all four workflows. |
| Hosted feed run | LIVE | [Run 52966812305](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/52966812305) produced 192 predictions from OpenWeather and Open-Meteo, wrote the Groq report and published the feed. It was started by hand. |
| Vercel site | LIVE | Shows the forecast published by GitHub. |
| Streamlit site | LIVE | Shows the same forecast. It sleeps when idle and then needs a wake-up click. |
| Hopsworks hourly and daily jobs | BLOCKED | Every recent scheduled run was skipped by its safety gate. |
| Hopsworks log tables | LIVE | One run uploaded and read back: 145 raw observations, 1 feature row, 192 forecasts, 4 agent decisions, 2 LLM calls and 11 drift records. |
| Hopsworks Model Registry | LIVE | `aetherix_temperature_lstm` version 1 registered and verified. No refreshed classical model has been registered. |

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
