# AETHERIX AI AgentWeather

[Vercel dashboard](https://aetherix-ai.vercel.app/) · [Streamlit dashboard](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/)

**Live feed built, not yet activated.** The deployed dashboards still show the 11 November archive. This revision adds an hourly public feed. The dashboards switch to it after [activation](DEPLOYMENT_GUIDE.md#public-live-feed) and label every forecast fresh, stale or historical.

[Submission checklist](docs/FINAL_SUBMISSION_CHECKLIST.md) | [Technical report](FINAL_PROJECT_REPORT.md) · [Verification and limitations](FINAL_VERIFICATION.md) · [GitHub Actions](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions)

AETHERIX forecasts the next 24 hours for Karachi. Each hour includes temperature, humidity, precipitation amount, rain probability, wind speed, wind direction, UV index and US AQI. Four LangGraph agents share forecasts, issue rule-based alerts for three audiences, write a weather report and check drift.

## Status on 31 December 2026

| Evidence | Result |
|---|---|
| Public dashboards | Both display the historical issue from 11 November 2026 at 18:00 UTC. Streamlit may need a wake-up. Neither dashboard receives the latest local run. |
| Local forecast | **31 December, 11:00 UTC (16:00 PKT)**. All four agents returned `ok` and produced 192 predictions across eight outputs and 24 horizons. Temperature, humidity and wind inputs came from OpenWeather. AQI, PM2.5, UV and precipitation were Open-Meteo modeled estimates. |
| News report | A live Groq call wrote the report. Every figure is checked against the forecast before it is accepted. |
| Live providers | OpenWeather passed a live check. AQICN Karachi station 11790 last reported on 4 March 2025. The freshness check rejected that reading. |
| Hopsworks | 24 historical rows verified in `aetherix_hourly_weather_features` v1. A sanitized one-record pilot is staged locally and blocked pending confirmation of Free-plan allowances. |
| Automation | The Hopsworks hourly and daily jobs are configured but gated off, so their schedules are skipped. The public-feed job needs no Hopsworks access and is also off until enabled. |

The React frontend uses Three.js and GSAP. It reads the public feed, connects to the local FastAPI service, or falls back to the bundled archive. Streamlit provides a second view. SQLite stores the local forecast ledger and agent decisions. The public snapshot works without provider credentials or private model files.

## Start locally

Use Python 3.12 and Node 22. Prefer the existing virtual environments when the trusted model files are already available.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-web.txt -r dashboard/requirements.txt
.\.venv\Scripts\python.exe -m pip install "scikit-learn==1.9.1"
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

React starts with the bundled forecast, matched model scores, EDA and SHAP. To connect the loopback API, set VITE_API_URL to http://127.0.0.1:8000 before starting Vite. To enable local historical inference in the API, set AETHERIX_ENABLE_INFERENCE=1 in the API process.

Run each service in a separate terminal from the repository root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn aetherix_weather.web_api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Set `$env:AETHERIX_MODE = "snapshot"` before starting Streamlit for the Streamlit read-only demonstration. Restore the trusted ignored data/ and artifacts/ directories to reproduce offline model inference. The core paths are data/processed/features.csv, artifacts/day3_5/selected_models.json, artifacts/day3_5/selected_models.joblib, artifacts/day3_5/test_predictions.csv and artifacts/day5c/champion_selection.json. Use trusted joblib files because loading one runs pickle deserialization. The bundled views work without these files.

For the verified inference bundle, obtain outputs/baseline.zip from the trusted project owner privately. In a clean checkout, put it at that same ignored path. Set AETHERIX_BASELINE_SHA256 from the independently trusted digest in the [audit](docs/10PEARLS_COMPLIANCE_AUDIT.md) and run `python -m scripts.managed_state install` with the project environment. Installation refuses occupied paths. The four-file bundle supports inference and current drift. The optional test_predictions.csv supplies archived error checks. An owner with validated artifacts can create a new bundle using `python -m scripts.managed_state package` and distribute its new digest separately. Keep the archive and model files out of Git.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_agents --db outputs/agents/decisions.sqlite3
.\.venv\Scripts\python.exe -m scripts.explain_models
.\.venv\Scripts\python.exe -m pytest -q tests
```

For PyTorch checkpoint verification or LSTM development, install the CPU package using requirements-day4b-cpu.txt and the official PyTorch CPU package index. Read historical data and model provenance in the [technical report](FINAL_PROJECT_REPORT.md). The backfill and feature scripts expose their options through --help. A fresh provider backfill can differ from the audited snapshot. Use the archived dataset and checkpoint hashes for exact reproduction. [PyTorch CPU package index](https://download.pytorch.org/whl/cpu)

## Check providers and run a local forecast

Keep `OPENWEATHER_API_KEY` and `AQICN_API_TOKEN` in the ignored root `.env` or process environment. Run from the repository root. The first command checks provider status. The second requires the trusted inference bundle and explicitly enables modeled supplementation for missing inputs and history. Neither command publishes data.

```powershell
.\.venv\Scripts\python.exe -m aetherix_weather.current_providers
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly --allow-open-meteo-modeled --db outputs/local-review/ledger.sqlite3 --out outputs/local-review
```

Inspect `outputs/local-review/last-hourly.json` for the issue time, coverage gaps, provider failures and field provenance. Omit `--allow-open-meteo-modeled` to require provider observations. Missing UV or historical lags can leave gaps. The Groq news report requires `GROQ_API_KEY`, `GROQ_MODEL` and `--groq-free`. If the model is retired, the agent retries with `openai/gpt-oss-20b`. If a call fails or a figure cannot be traced to the forecast, a template report is used and the failure is logged.

Build the sanitized public feed from that run without publishing it:

```powershell
.\.venv\Scripts\python.exe -m scripts.public_feed --db outputs/local-review/ledger.sqlite3 --out outputs/local-review/latest.json
```

[OpenWeather](https://openweathermap.org/current) · [AQICN data terms](https://aqicn.org/api/) · [Open-Meteo](https://open-meteo.com/en/docs)

The [deployment guide](DEPLOYMENT_GUIDE.md) and [earlier audit](docs/10PEARLS_COMPLIANCE_AUDIT.md) provide setup history. Use the [31 December verification record](FINAL_VERIFICATION.md) for current operational status.
