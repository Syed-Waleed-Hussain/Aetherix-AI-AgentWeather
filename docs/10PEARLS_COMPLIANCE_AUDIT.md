# 10Pearls compliance audit · 22 December 2026 PKT

The previous 91.2% implementation and 64.7% operational figures describe the 11 December review. This revision reports evidence by environment. It does not assign a new aggregate score. PASS means the stated scope was demonstrated, PARTIAL means some evidence is outstanding and BLOCKED means a specific external prerequisite is missing. The original 34 criteria and their baseline column follow the ten requested fixes. Earlier experimental findings are retained where indicated by references to saved artifacts or prior tests.

## Final repair scope

| # | Status | Changes and limits |
|---|---|---|
| 1 | PARTIAL | current_providers.py, current_pipeline.py and run_pipeline.py load ignored credentials, validate AQICN identifiers and numeric AQI, reject UTC mismatches, retain station-specific samples and trace individual field sources. OpenWeather and AQICN lack credentials. |
| 2 | PASS for live modeled data | agent_forecast.py and run_pipeline.py require complete coverage for hourly success. Daily reports require a completed recent 192-point run. Missing inputs stay gaps. The verified path explicitly used --allow-open-meteo-modeled. |
| 3 | PARTIAL | cloud_events.py validates schemas, stable event IDs, payload and timestamp read-back with bounded retries. run_pipeline.py stages exact batches, retries up to three per sync and retains failures. quota.py gates event, historical and registry writes. Remote historical sample matched. Six new groups await authorization. |
| 4 | PARTIAL | train_feature_store.py checks incumbent evidence, strict improvement, matching version, artifact digest and validation metadata digest before switching the scope receipt. agent_forecast.py loads compatible scope-specific artifacts. No remote registration performed. |
| 5 | PARTIAL | Both production YAMLs use ubuntu-latest with a protected environment and shared concurrency. managed_state.py restores a pinned baseline and authenticated state, preserves pending events before sync and verifies downloaded checkpoints. Hosting and quota fit await a pilot. |
| 6 | PARTIAL | Daily cursor rotates 192 scopes. Fresh performance drift limits evaluation to affected scopes. Use one CPU thread, 30 days maximum, 240 or 60 seconds between scope checks and at most two promotions per invocation. Wet and dry cohorts, station continuity and observed truth are required where applicable. The current providers cannot supply observed UV. |
| 7 | PARTIAL | The existing Groq layout adapter retained its fixed response whitelist. Missing-key fallback, recorded failure and latency passed. notify_drift.py emits a warning and gates a counts-only Slack request behind separate authorization. No live Groq or Slack delivery. |
| 8 | PASS locally | dashboard/data.py, dashboard/app.py, web_api.py, web_models.py and React Diagnostics.tsx/data.ts expose drift and failed LLM history. Existing forecast, alerts, EDA and SHAP views retained. SHAP covers two saved Ridge models only. |
| 9 | PASS for local bundle | Pinned scikit-learn and declared dotenv and PyYAML. README and managed_state.py document trusted offline restore. Clean directory hash comparison succeeded. Fresh Linux installation remains unverified. |
| 10 | PASS | The already staged frontend/public/karachi-coast.webp decoded successfully. The React build includes it. Existing .env.example and App.test.tsx edits were preserved. |

## Evidence from this run

- **Live provider**. At 07:00 UTC, 22 December 2026, request 1ca6f6ad-0b43-4d3c-997e-ad6aad2d1472 used Open-Meteo weather and air-quality estimates. Eight metrics each had horizons 1–24. Input shift was flagged. This is an availability check, not measured forecast accuracy. An isolated unavailable-provider run produced zero predictions. The standalone client smoke test returned 24 weather and 24 air records.
- **Local**. Python 138 passed and one gated live read skipped. That read passed separately in the SDK environment. React 15 passed, production typecheck and Vite build passed. Actionlint 1.7.12 and YAML contract tests passed. pip check passed in the inference environment. The historical graph returned 192 predictions. A local daily report was generated. FastAPI TestClient returned HTTP 200 for health, workspace, overview, forecast, alerts, report, agents, agents/history, drift, mlops and model-evidence.
- **Failure path**. Request 70d7dca9-ad1c-45a9-88fc-782a36e26095 logged groq_configuration_missing and used the deterministic report. Its local outbox contained 144 raw rows, 1 processed row, 192 ledger entries, 4 decisions, 1 LLM audit and 1 drift record. No external notification was sent.
- **Cloud read-only**. Login, both services, inventory and historical sample equality passed. No versions for aetherix_temperature_lstm or aetherix_weather_refresh. No confirmed remaining project quota. No writes, training, promotions, pushes or deployments.
- **Scheduled and public**. Neither hosted job ran. No scheduler reliability, cloud write, team delivery or signed-out public dashboard claim is supported.
- **Private retrieval**. The ignored outputs/baseline.zip SHA-256 is `2d5223f332f4e38d493fec215c510cde36f0f298eb5333fdf5f14f675eb702d7`. This specific archive contains features.csv, selected_models.json, selected_models.joblib and champion_selection.json. Obtain it privately from the project owner. Never load an untrusted joblib file.

## Original criteria

| ID | Requirement | Before | Implementation | Operational verification | Evidence and remaining limitation | Priority |
|---|---|---|---|---|---|---|
| 1 | Weather and air-quality ingestion | PASS | PASS | PASS | Two live Open-Meteo endpoints supplied 72 UTC hours each. Named feeds are covered by row 2. | P0 |
| 2 | Required OpenWeather and AQICN providers | FAIL | PASS | BLOCKED | OpenWeather and AQICN credentials absent. Unit conversions, station identity, UTC age, nulls and redaction checked with fixtures. Historical substitution still needs approval. | P0 |
| 3 | UTC alignment, outages, missingness and source fusion | PARTIAL | PASS | PASS | Exact observation bucket checks, observed-first fusion, per-field timestamps and station ID, missing values and explicit modeled opt-in. Mixed-source behavior is fixture-tested. | P0 |
| 4 | Calendar, rolling and rate-of-change features | PASS | PASS | PASS | Shared create_features used by current inference and historical feature builds. Dataset suite passed. | P0 |
| 5 | Local raw and processed persistence | PARTIAL | PASS | PASS | Isolated current SQLite journal and local outbox verified with 144 modeled raw rows and one issued feature vintage. | P0 |
| 6 | Raw and processed Hopsworks persistence | PARTIAL | PASS | PARTIAL | Authenticated to Hopsworks. All 24 rows in aetherix_hourly_weather_features v1 matched locally. New raw and processed groups are absent. | P1 |
| 7 | Historical backfill and shared features | PASS | PASS | PASS | Backfill and historical dataset tests. Preserved feature snapshot has 17,448 hourly rows. | P0 |
| 8 | 24-hour labels, leakage controls and targetless tail | PASS | PASS | PASS | Exact UTC targets and split purges tested. Recent rows remain available for inference. Refresh excludes modeled labels and future feature vintages. | P0 |
| 9 | Ridge, Random Forest and seasonal baseline | PASS | PASS | PASS | Saved scikit-learn selections loaded and inferred. Seasonal baseline issued saved model outputs on 24-hour horizons. | P0 |
| 10 | SARIMAX and PyTorch LSTM | PASS | PASS | PASS | Saved temperature artifacts verified with 24 finite outputs each. Legacy SARIMAX loader repaired. Experiments cover temperature only. | P0 |
| 11 | Time splits and per-metric evaluation | PASS | PASS | PASS | Chronological evaluations and archived holdout scores. Circular angle errors and probability scores preserve metric semantics. | P0 |
| 12 | Same-cohort validation-based promotion | PASS | PASS | PASS | Local comparison tests cover matched timestamps, source-restricted truth and metric-specific validation. No champion was changed. | P0 |
| 13 | Feature Store training and safe candidate promotion | FAIL | PASS | PARTIAL | All eight metric contracts passed on small fixtures. The recent feature group and production label cohorts do not exist yet. | P1 |
| 14 | Model Registry integration | PARTIAL | PASS | BLOCKED | Model Registry service reachable. Both queried names have zero versions. Local registration double verified failed-download preservation and successful versioned recovery. | P1 |
| 15 | One StateGraph and four agents | PASS | PASS | PASS | Four successful historical and recorded-input agent steps. Real outage produced a durable failed forecast and fallback report. | P0 |
| 16 | All eight metrics for 24 hours | PASS | PASS | PASS | Live modeled and historical runs each returned 24 values per metric with all four agents successful. | P0 |
| 17 | Current inference with honest data status | FAIL | PASS | PASS | Live modeled forecast verified for 2026-12-22 07:00 UTC. The two named feeds were unavailable and declared. No observation-only forecast was verified. | P0 |
| 18 | Hazards and three precaution audiences | PARTIAL | PASS | PASS | Eight metric rules. Circular shifts require strong winds. Tests cover range, adjacency and audience. Evaluation is an advisory benchmark. | P0 |
| 19 | Grounded weather reporting and deterministic fallback | PASS | PASS | PASS | Historical report and outage report generated from actual graph state. Provider failure fixtures preserve facts. | P0 |
| 20 | Free LLM call integration and safe logging | PARTIAL | PASS | PARTIAL | Structured layout, timing and failure logging verified. Missing Groq configuration triggered template fallback. Team notification checked with a mock only. | P0 |
| 21 | Input drift, performance drift and retraining signal | PARTIAL | PASS | PARTIAL | The live modeled run flagged input shift. Performance drift needs matured observed truth. Counts-only Slack acknowledgement tested offline. | P1 |
| 22 | Durable SQLite forecast and agent ledger | PARTIAL | PASS | PASS | Forecast rows and first graph step committed together. Legacy rows backfilled and replay tested. Synthetic trials stay out of forecast ledger. | P0 |
| 23 | Hopsworks forecast, agent, LLM and drift logs | FAIL | PASS | BLOCKED | All six payloads built locally. Upsert retry and read-back tests passed with doubles. Remote inventory showed no operational event groups. | P1 |
| 24 | EDA across metrics and dashboard access | PARTIAL | PASS | PASS | Eight regenerated plots match bundled summaries. React and Streamlit show EDA. Full plot files available locally. | P0 |
| 25 | SHAP with provenance and supported-model limitations | FAIL | PASS | PASS | Exact interventional SHAP for +24 h Ridge AQI and wind speed. Up to 64 background and 64 evaluation hours. Additivity verified. | P0 |
| 26 | Hourly ingestion then graph execution | FAIL | PASS | BLOCKED | Ubuntu workflow and signed two-slot HopsFS checkpoint implemented. No approved hosted dispatch or schedule evidence. | P0 |
| 27 | Daily weather report | FAIL | PASS | PARTIAL | Local daily report generated from the completed 192-point current run. Hosted delivery remains unverified. | P1 |
| 28 | Daily and drift-triggered model refresh | FAIL | PASS | BLOCKED | Daily all-scope rotation and affected-scope drift path implemented. No approved cloud training, mature observed cohort or scheduled run. | P1 |
| 29 | Workflow secrets, failure reporting and retries | PARTIAL | PASS | PARTIAL | Protected main, separate dispatch and schedule gates, date-limited budgets, signed checkpoints and retryable outbox. Hosted runtime and transfer cost unmeasured. | P1 |
| 30 | React and Streamlit dashboard | PASS | PASS | PASS | Streamlit AppTest and React tests exercised forecasts, monitoring and failed LLM history. EDA and SHAP are saved evidence. | P0 |
| 31 | Functional public repository access | PASS | PASS | PARTIAL | Earlier audit reported public main. Local origin is configured. This revision is unpublished and remote visibility was not rechecked. | P1 |
| 32 | Public dashboard URL | NOT VERIFIED | PARTIAL | BLOCKED | Candidate returned HTTP 303 to share.streamlit.io. Signed-out dashboard rendering unverified. | P1 |
| 33 | Reproducible setup and technical report | PARTIAL | PASS | PARTIAL | Private package restored into an empty temporary directory and all four hashes matched. No clean hosted dependency installation was run. | P2 |
| 34 | Agent performance, alert quality and fallback evidence | PARTIAL | PASS | PARTIAL | Historical benchmark evidence retained. Genuine Groq success and confirmed incident-level evaluation remain open. | P2 |

See the [remaining work and authorization sequence](10PEARLS_REMAINING_WORK.md).
