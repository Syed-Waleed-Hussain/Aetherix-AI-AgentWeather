# AETHERIX AI AgentWeather

Karachi weather and air-quality forecasting with a React, Three.js and GSAP frontend, a loopback FastAPI service, and a legacy Streamlit dashboard. The four LangGraph agents issue forecasts, evaluate advisories, write reports and monitor drift.

The bundled demonstration is a historical forecast issued at 18:00 UTC on 11 November 2026. The 22 December audit verified 192 current predictions using explicitly enabled live Open-Meteo modeled inputs and matched 24 historical Hopsworks rows. Named provider calls, cloud publication, hosted execution and the signed-out dashboard remain open.

## Start locally

Use Python 3.12 and Node 22. Prefer the existing virtual environments when the trusted model files are already available.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-web.txt -r dashboard/requirements.txt
.\.venv\Scripts\python.exe -m pip install "scikit-learn==1.9.1"
cd frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

React starts with the bundled forecast, matched model scores, EDA and SHAP. To connect the loopback API, set VITE_API_URL to http://127.0.0.1:8000 before starting Vite. To enable local historical inference in the API, set AETHERIX_ENABLE_INFERENCE=1 in the API process.

```powershell
.\.venv\Scripts\python.exe -m uvicorn aetherix_weather.web_api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Set AETHERIX_MODE=snapshot for the Streamlit read-only demonstration. Restore the trusted ignored data/ and artifacts/ directories to reproduce offline model inference. The core paths are data/processed/features.csv, artifacts/day3_5/selected_models.json, artifacts/day3_5/selected_models.joblib, artifacts/day3_5/test_predictions.csv and artifacts/day5c/champion_selection.json. Use trusted joblib files because loading one runs pickle deserialization. The bundled views work without these files.

For the verified inference bundle, obtain outputs/baseline.zip from the trusted project owner privately. In a clean checkout, put it at that same ignored path. Set AETHERIX_BASELINE_SHA256 from the independently trusted digest in the [audit](docs/10PEARLS_COMPLIANCE_AUDIT.md) and run `python -m scripts.managed_state install` with the project environment. Installation refuses occupied paths. The four-file bundle supports inference and current drift. The optional test_predictions.csv supplies archived error checks. An owner with validated artifacts can create a new bundle using `python -m scripts.managed_state package` and distribute its new digest separately. Keep the archive and model files out of Git.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_agents --db outputs/agents/decisions.sqlite3
.\.venv\Scripts\python.exe -m scripts.explain_models
.\.venv\Scripts\python.exe -m pytest -q tests
```

For PyTorch checkpoint verification or LSTM development, install the CPU package using requirements-day4b-cpu.txt and the official PyTorch CPU package index. Read historical data and model provenance in the [technical report](FINAL_PROJECT_REPORT.md). The backfill and feature scripts expose their options through --help. A fresh provider backfill can differ from the audited snapshot. Use the archived dataset and checkpoint hashes for exact reproduction. [PyTorch CPU package index](https://download.pytorch.org/whl/cpu)

## Current data and scheduling

Set OPENWEATHER_API_KEY and AQICN_API_TOKEN in the runner process or ignored root .env. The hourly command collects normalized samples into SQLite, computes point-in-time features, invokes the graph and retains the decisions and issued predictions. If a required source fails, coverage is reported per metric. The modeled fallback is an explicit option and is labeled in the dashboard.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly
.\.venv\Scripts\python.exe -m scripts.run_pipeline report
```

The historical archive uses Open-Meteo weather and CAMS-based air quality. The current adapters use OpenWeather Current Weather and the AQICN station feed. Enabling --allow-open-meteo-modeled adds an alternate source for missing fields, including UV. The original historical provider requirement needs evaluator acceptance or permitted replacement history. [OpenWeather Current Weather](https://openweathermap.org/current) · [AQICN API and data terms](https://aqicn.org/api/) · [Open-Meteo documentation](https://open-meteo.com/en/docs)

Optional free-tier Groq layout selection uses GROQ_API_KEY, GROQ_MODEL and --groq-free. The report remains grounded in verified graph state. Only the fixed prompt, accepted layout, latency and sanitized error categories enter the audit. [Groq tier limits](https://console.groq.com/docs/rate-limits)

[Deployment and operating guide](DEPLOYMENT_GUIDE.md) covers approved Hopsworks writes, GitHub-hosted Actions, and public snapshot hosting. See the [compliance matrix](docs/10PEARLS_COMPLIANCE_AUDIT.md), [verification record](FINAL_VERIFICATION.md) and [remaining work](docs/10PEARLS_REMAINING_WORK.md).
