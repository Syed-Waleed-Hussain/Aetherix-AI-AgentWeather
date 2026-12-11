# 10Pearls compliance audit

Audit date 2026-12-11 PKT. Baseline is the initial local `main` checkout. The matrix uses the requirements supplied with the audit request. It groups related checks into 34 equally weighted criteria. Each PASS earns one point. PARTIAL, FAIL, BLOCKED and NOT VERIFIED earn zero. Implementation requires working code and integration evidence. Operational coverage requires execution in the relevant environment. A local fixture can verify local behavior. A fixture earns no credit for live inputs, remote writes, production training, scheduled execution or public deployment.

| Score | Passes | Coverage |
|---|---:|---:|
| Original implementation | 13/34 | 38.2% |
| Final implementation | 31/34 | 91.2% |
| Final operational | 22/34 | 64.7% |

FAIL denotes an absent or defective implementation. PARTIAL denotes evidenced coverage of part of a criterion. BLOCKED denotes a specific prerequisite or access failure. NOT VERIFIED denotes a required observation that has not been established.

| ID | Requirement | Before | Implementation | Operational verification | Evidence and remaining limitation | Priority |
|---|---|---|---|---|---|---|
| 1 | Weather and air-quality ingestion | PASS | PASS | PASS | Provider adapters, UTC journal, recorded inputs flow through the current runner. | P0 |
| 2 | Required OpenWeather and AQICN providers | FAIL | PASS | BLOCKED | Current Weather 2.5 and AQICN token endpoints implemented. Payload contract tested. Keys missing and DNS unavailable. Historical Open-Meteo substitution requires acceptance. | P0 |
| 3 | UTC alignment, outages, missingness and source fusion | PARTIAL | PASS | PASS | Exact UTC alignment, current field-level source priority, preserved nulls and failure reasons. Fixture and real outage exercised. | P0 |
| 4 | Calendar, rolling and rate-of-change features | PASS | PASS | PASS | Shared create_features used by current inference and historical feature builds. Dataset suite passed. | P0 |
| 5 | Local raw and processed persistence | PARTIAL | PASS | PASS | Recorded-input run persisted 336 normalized source rows and one issued feature vintage in SQLite. | P0 |
| 6 | Raw and processed Hopsworks persistence | PARTIAL | PASS | BLOCKED | Authorized offline event groups and upsert read-back wired. Remote DNS 11001 prevented schema, quota and row count verification. | P1 |
| 7 | Historical backfill and shared features | PASS | PASS | PASS | Backfill and historical dataset tests. Preserved feature snapshot has 17,448 hourly rows. | P0 |
| 8 | 24-hour labels, leakage controls and targetless tail | PASS | PASS | PASS | Exact UTC targets and split purges tested. Recent rows remain available for inference. Refresh excludes modeled labels and future feature vintages. | P0 |
| 9 | Ridge, Random Forest and seasonal baseline | PASS | PASS | PASS | Saved scikit-learn selections loaded and inferred. Seasonal baseline issued saved model outputs on 24-hour horizons. | P0 |
| 10 | SARIMAX and PyTorch LSTM | PASS | PASS | PASS | Saved temperature artifacts verified with 24 finite outputs each. Legacy SARIMAX loader repaired. Experiments cover temperature only. | P0 |
| 11 | Time splits and per-metric evaluation | PASS | PASS | PASS | Chronological evaluations and archived holdout scores. Circular angle errors and probability scores preserve metric semantics. | P0 |
| 12 | Same-cohort validation-based promotion | PASS | PASS | PASS | Baseline uses validation and cohort checks. Refresh fixture rescores incumbent and challenger on identical unseen timestamps. | P0 |
| 13 | Feature Store training and safe candidate promotion | FAIL | PARTIAL | PARTIAL | Implemented and fixture-tested +24 h temperature refresh only. Other metric/horizon refreshes and SDK round-trip remain outstanding. | P1 |
| 14 | Model Registry integration | PARTIAL | PASS | BLOCKED | Local LSTM package verified. Refresh registers an improved candidate and checks the downloaded hash before activation. Versions unverified due to DNS. | P1 |
| 15 | One StateGraph and four agents | PASS | PASS | PASS | Four successful historical and recorded-input agent steps. Real outage produced a durable failed forecast and fallback report. | P0 |
| 16 | All eight metrics for 24 hours | PASS | PASS | PASS | Historical and recorded-input graph each issued 192 finite model predictions. Missing input appears as explicit coverage gaps. | P0 |
| 17 | Current inference with honest data status | FAIL | PASS | BLOCKED | Current graph and source provenance verified on recorded inputs. Genuine current attempt had no eligible input. Production domain shift is unqualified. | P0 |
| 18 | Hazards and three precaution audiences | PARTIAL | PASS | PASS | Eight metric rules. Circular shifts require strong winds. Tests cover range, adjacency and audience. Evaluation is an advisory benchmark. | P0 |
| 19 | Grounded weather reporting and deterministic fallback | PASS | PASS | PASS | Historical report and outage report generated from actual graph state. Provider failure fixtures preserve facts. | P0 |
| 20 | Free LLM call integration and safe logging | PARTIAL | PASS | PARTIAL | Groq chooses between two layouts. Allowlisted prompt, response, elapsed time and failure audited. Remote success blocked by missing credentials and DNS. | P0 |
| 21 | Input drift, performance drift and retraining signal | PARTIAL | PASS | PASS | Historical KS, missingness and matured-error paths ran. Current comparison reads SQLite forecasts and excludes modeled truth. Live drift remains unverified. | P1 |
| 22 | Durable SQLite forecast and agent ledger | PARTIAL | PASS | PASS | Forecast rows and first graph step committed together. Legacy rows backfilled and replay tested. Synthetic trials stay out of forecast ledger. | P0 |
| 23 | Hopsworks forecast, agent, LLM and drift logs | FAIL | PASS | BLOCKED | Separate offline groups, durable outbox and stable upsert IDs. SDK read-back blocked by DNS. | P1 |
| 24 | EDA across metrics and dashboard access | PARTIAL | PASS | PASS | Eight regenerated plots match bundled summaries. React and Streamlit show EDA. Full plot files available locally. | P0 |
| 25 | SHAP with provenance and supported-model limitations | FAIL | PASS | PASS | Exact interventional SHAP for +24 h Ridge AQI and wind speed. Up to 64 background and 64 evaluation hours. Additivity verified. | P0 |
| 26 | Hourly ingestion then graph execution | FAIL | PASS | NOT VERIFIED | Protected self-hosted workflow wired and YAML checked. Runner schedule has no verified execution. | P0 |
| 27 | Daily weather report | FAIL | PASS | NOT VERIFIED | Daily job persists a recent successful current report. Fixed-clock command fixture passed. Scheduled dispatch remains unverified. | P1 |
| 28 | Daily and drift-triggered model refresh | FAIL | PARTIAL | BLOCKED | Gated daily and performance drift paths cover +24 h temperature. Other targets, cohorts and an authorized production run remain open. | P1 |
| 29 | Workflow secrets, failure reporting and retries | PARTIAL | PASS | PARTIAL | Separate secret mapping, revision guard, failure summaries and outbox retry checked locally. GitHub environment and Actions history unverified. | P1 |
| 30 | React and Streamlit dashboard | PASS | PASS | PASS | Eight forecast series, report, alerts, agent activity and errors, drift, source status, EDA and SHAP verified locally. | P0 |
| 31 | Functional public repository access | PASS | PASS | PASS | GitHub connector confirmed public visibility, default main branch and readable remote README. It verified the existing revision. Workspace changes are unpublished. | P1 |
| 32 | Public dashboard URL | NOT VERIFIED | NOT VERIFIED | BLOCKED | Existing Streamlit address returned curl HTTP 000 with DNS error, and external web fetch could not verify the address. | P1 |
| 33 | Reproducible setup and technical report | PARTIAL | PASS | PASS | Snapshot setup and local artifact commands documented. Same checkpoint results require the trusted artifact set. | P2 |
| 34 | Agent performance, alert quality and fallback evidence | PARTIAL | PASS | PASS | Local execution timing, historical threshold quality and fallback cases recorded. Ground-truth hazard incidents and real LLM successes remain unavailable. | P2 |

See [Final verification](../FINAL_VERIFICATION.md) for commands and [remaining work](10PEARLS_REMAINING_WORK.md) for the next external checks.
