# Final verification

Verified on 11 December 2026 PKT from the AgentWeather main checkout with Python 3.12.10. GitHub and the public dashboard were checked separately from the local application.

## Regression suite and runtime checks

| Check | Result | Evidence |
|---|---|---|
| Python project suite | PASS | 125 passed and one opt-in remote test skipped. Scope was tests/. |
| React | PASS | Vitest 13 passed. TypeScript no-emit and Vite production build passed. |
| Streamlit | PASS | AppTest rendered all six snapshot pages and selected local pages. The Python suite exercised all eight forecast selectors and 24 chart points per series. Plotly was available through the existing local package directory. |
| FastAPI | PASS | API tests exercised saved run normalization, replay, protection, errors, current-source provenance and the EDA/SHAP endpoint. |
| Historical LangGraph and SQLite | PASS | Final request c98506bf-e09f-4687-bb42-19bb895e2b15 issued 192 predictions, eight metrics and 24 horizons. All four nodes succeeded. The forecast ledger contains 192 rows and replay contains four decisions. |
| Current pipeline with recorded inputs | PASS | Final request 3a2a5e26-0091-4e32-b28d-f36a1c87602c replayed preserved provider estimates through real model artifacts. 336 normalized source rows, one processed issue vintage, 192 model forecasts and four successful steps. The result is recorded-input evidence. |
| Current pipeline with real providers | BLOCKED | Request 8e7dc3ee-14c6-4212-9be5-28fa168baeba issued zero forecasts. OpenWeather and AQICN credentials were absent. Open-Meteo weather and air queries failed DNS with Windows error 11001. Forecast failed, alert skipped, report degraded, drift logged. |
| EDA | PASS | Independently regenerated eight PNGs. Summaries matched the bundled 17,448-row evidence in the checked metrics, rain occurrence, hourly means and correlations. |
| SHAP | PASS | Real saved Ridge models, verified order, 163 predictors, 64 training background rows and 64 held-out rows each. Additivity residuals below 5e-14. |
| Hopsworks inventory and opt-in remote test | BLOCKED | SDK 5.2.3 loaded. Configured project hostname failed DNS with Windows error 11001. Login returned ConnectionError. The explicitly enabled read-only test errored before group lookup. Schema, rows, registry versions and quota remain unknown. |
| Groq | PARTIAL | Success layout, rejection, rate limit, transport failure and redaction exercised with fixtures. The historical run used the template. No Groq credentials were available and DNS failed. |
| Daily report | PASS for local fixture | The daily command persisted a recent recorded-input report in a fixed-clock test. Scheduled execution remains unverified. |
| Workflows | PASS for local syntax and policy | Three YAML files parsed. Scheduled PowerShell scripts parsed. Tests checked main-only opt-in, read permissions, secret bindings, runner revision, flags and failure summary. GitHub runs remain unverified. |
| Secret scan | PASS for defined checks | No matches for configured secret values or common token and private-key patterns in workspace files, production JS or accessible Git patch history. Root .env is ignored. |
| Artifact integrity | PASS | Dataset digest matched scikit-learn selections and both temperature artifacts. LSTM deserialized in safe weights-only mode and produced 24 finite outputs. Preserved SARIMAX format loaded and produced 24 finite outputs. |
| Git whitespace | PASS | git diff --check exited zero. Windows emitted line-ending normalization notices. |
| GitHub repository | PASS | GitHub connector verified public visibility, default main and README content on that branch. Local git ls-remote failed DNS. Workspace changes were not pushed. [Public repository](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather) |
| Public Streamlit URL | BLOCKED | The candidate host failed DNS and curl recorded HTTP 000. A separate web retrieval could not verify the URL. |

An initial test pass after editing identified two assertions tied to the retired check-only schedules. The replacement tests verify the protected hourly and daily workflows. The first SARIMAX artifact smoke exposed a loader incompatibility, repaired with backward-compatible deserialization and an explicit regression test. The final local suite had zero failures.

## Reproduction and evidence

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m scripts.run_agents --db outputs/compliance/verified.sqlite3 --output outputs/compliance/historical.json
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly --allow-open-meteo-modeled --out outputs/compliance/current --db outputs/compliance/current.sqlite3
.\.venv-hopsworks\Scripts\python.exe -m scripts.hopsworks_connection_check
.\.venv-hopsworks\Scripts\python.exe -m scripts.run_pipeline inventory
git diff --check
cd frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run build
```

Ignored local evidence is under outputs/compliance/. The historical and recorded-input runs retain distinct JSON records and database files. The live-attempt status is under outputs/compliance/current/. The recorded-input run used a local test substitution for provider transport. The full source-status and model evidence remain inspectable through the local dashboards.

| SHA-256 | Digest |
|---|---|
| Historical feature CSV | 9c36d4b51e0f5fbd3d961e51d7155ccf6df68e2be985a814976e6e2df05c9da6 |
| LSTM checkpoint | 8c871b82582c19cecaf161aa342cc9e795d032218e95d29e3a7791a7fa055cfc |
| SARIMAX trained artifact | 569bf6042992ffab61e41c1c13cbc9ee0e8afb23f6d22400bfb1bd0e89b6da91 |

Only local work and read-only external attempts were performed. The [deployment guide](DEPLOYMENT_GUIDE.md) lists the commands gated on authorization and the [technical report](FINAL_PROJECT_REPORT.md) summarizes verified model and alert quality.
