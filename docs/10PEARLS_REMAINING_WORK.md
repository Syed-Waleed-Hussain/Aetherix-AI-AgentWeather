# 10Pearls remaining work

| Priority | Remaining gap | Smallest next step | Required evidence |
|---|---|---|---|
| P0 | Original providers and live forecasts | Provide permitted Free OpenWeather and AQICN credentials and use a network with working DNS. Collect timestamped Karachi samples. Explicitly approve any Open-Meteo gap filling. | Normalized raw rows, current issue time, source metadata, 24 horizons by metric, and correctly marked gaps |
| P0 | Historical provider requirement | Obtain evaluator acceptance of preserved Open-Meteo/CAMS history or obtain authorized historical datasets from the named providers. | Approval or replacement lineage, matching features and a new validation cohort |
| P0 | AQICN archive rights and source coverage | Verify station attribution, availability, and storage rights before retaining station-derived cloud records. Qualify model behavior across first-party and modeled source changes. | Written usage basis and provenance, station continuity and coverage |
| P1 | Hopsworks read-only inventory | Restore DNS and run the inventory and sample read-back commands. Check project-specific Free quota in the console. | Group schemas and counts, registry versions, quota and job allowance |
| P1 | Hopsworks writes and schedules | Approve a small first run and provision the protected runner. Enable the lowest necessary flags. | Read-back of raw, features, forecasts and logs, plus hourly and daily run records |
| P1 | Full automated model refresh | Extend the bounded design past +24 h temperature and its Ridge/Random Forest candidates. Define minimum label, seasonal and same-cohort criteria per metric and horizon. | Scope-specific real validation, registry activation and incumbent-preservation evidence |
| P1 | Real Groq path | Provide an authorized free-tier key and supported model and invoke one report. | Successful response category and latency with no credentials or raw response in logs |
| P1 | Public deliverables | Validate the existing Streamlit candidate URL. Deploy and publish the audited revision only if separately approved. | A signed-out screenshot or rendered view at the verified URL and the published audit revision |
| P2 | Alert product validation | Compare advisories with instrumented observations and confirmed local incidents across seasons. Calibrate rare-event rules and investigate humidity misses. | Event-level precision and recall with time windows, sample sizes and a source-quality record |

The audit spent PKR 0. See [authorized commands](../DEPLOYMENT_GUIDE.md) and the [re-audit matrix](10PEARLS_COMPLIANCE_AUDIT.md).
