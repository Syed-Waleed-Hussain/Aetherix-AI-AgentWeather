# Deployment and operations

## Verified local deployment

Use the local steps in [README](README.md). Bind the inference API to loopback. The POST inference route requires the local feature file and trusted model bundle, explicit enablement, and a local API client. The default React and Streamlit snapshot paths expose historical evidence.

## Public historical demo

The address recorded in the previous README could not be verified on 11 December 2026. No public changes were made. After explicit deployment approval, use Streamlit Community Cloud with the authorized repository, branch main, entry point dashboard/app.py and Python 3.12. Select the free option and set AETHERIX_MODE=snapshot. The dashboard dependencies are next to the entry point. Open the assigned URL in a signed-out browser and verify the historical status, forecast curves, alerts, report, model evidence and monitoring. Capture the working URL only after the page renders. [Candidate Streamlit address](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/) · [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

The React dist bundle can serve the historical dashboard independently. Local FastAPI inference requires a separate trusted runtime and the model files. The audited public deployment scope is the read-only snapshot.

## Read-only Hopsworks preflight

Use the existing SDK environment or install requirements-day5-hopsworks.txt in a Python 3.12 virtual environment. Keep HOPSWORKS_PROJECT, HOPSWORKS_HOST and HOPSWORKS_API_KEY in the protected runner environment or ignored root .env. Verify the project remains on Free and record remaining storage and job allowance in the console. The CLI reports remote group schemas, offline counts and registry versions when reachable. Account-specific quota comes from the operator console. [Hopsworks Free plan](https://www.hopsworks.ai/pricing)

```powershell
.\.venv-hopsworks\Scripts\python.exe -m scripts.hopsworks_connection_check
.\.venv-hopsworks\Scripts\python.exe -m scripts.run_pipeline inventory
$env:AETHERIX_HOPSWORKS_LIVE_READ='1'
.\.venv-hopsworks\Scripts\python.exe -m unittest discover -s tests -p test_hopsworks_live.py
Remove-Item Env:AETHERIX_HOPSWORKS_LIVE_READ
```

The existing sample test requires a previously uploaded sample. The audit could reach none of the configured Hopsworks services because Windows DNS returned 11001.

## Explicitly authorized external writes

Use a runtime with both project requirements and the Hopsworks SDK. Install the SDK into the runner's .venv when the read-only tests and dependency checks pass. AQICN prohibits redistribution of cached or archived data. Confirm permitted station data storage and attribution before selecting cloud storage for station-derived records. The flag represents operator confirmation of those rights. [AQICN terms](https://aqicn.org/api/)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-day5-hopsworks.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly --execute-cloud --confirm-write --allow-aqicn-storage
.\.venv\Scripts\python.exe -m scripts.run_pipeline sync --execute-cloud --confirm-write --allow-aqicn-storage
.\.venv\Scripts\python.exe -m scripts.train_feature_store --trigger daily --execute-training --execute-cloud --confirm-write
```

Omit --allow-aqicn-storage for payloads with no AQICN-derived data. The first command queues a payload before sending. The sync command retries pending payloads with stable keys. The refresh command consumes recent eligible Feature Store vintages, limits training to +24 h temperature, and retains the incumbent if sample gates, comparison, registration or hash verification fail. The original classical, LSTM and SARIMAX artifacts stay in their versioned local directories. See operator flags for historical Feature Store and LSTM registry workflows.

```powershell
.\.venv-hopsworks\Scripts\python.exe -m scripts.sync_hopsworks_features --help
.\.venv-hopsworks\Scripts\python.exe -m scripts.prepare_model_registry --help
```

The bounded registry refresh performs no update when the validation cohort is too small. Set --trigger drift to additionally require persisted performance-drift evidence. Restore a previously verified activation receipt only together with its matching joblib file.

For the preserved historical inference feature group, start with the 24-row sample after write approval. For a full load, replace QUOTA_BYTES with the actual remaining Free storage from the console and verify offline job capacity before confirming. The LSTM registry command requires the saved local checkpoint.

```powershell
.\.venv-hopsworks\Scripts\python.exe -m scripts.sync_hopsworks_features --full --preflight
.\.venv-hopsworks\Scripts\python.exe -m scripts.sync_hopsworks_features --sample --execute --confirm-write
.\.venv-hopsworks\Scripts\python.exe -m scripts.sync_hopsworks_features --full --execute --confirm-write --confirm-free-plan --free-storage-remaining-bytes QUOTA_BYTES
.\.venv-hopsworks\Scripts\python.exe -m scripts.prepare_model_registry --execute --confirm-write
```

## GitHub Actions after scheduling authorization

Register an existing Windows self-hosted runner with the aetherix-weather label. Use a dedicated runner for the trusted main branch and a protected agentweather environment. Provision a persistent checkout with the same commit as GITHUB_SHA, a clean tracked tree, the trusted artifacts, PowerShell 7 and .venv. Both workflows verify the checkout before using it. Update the persistent checkout through the normal repository release process when main changes.

Set AETHERIX_WORKSPACE to that absolute checkout path. After approving the schedule, set AETHERIX_ENABLE_SCHEDULES=1. Map OpenWeather, AQICN, Groq and Hopsworks credentials to the workflow's GitHub secrets. Model, project and host values are configuration variables. Set AETHERIX_ALLOW_CLOUD_WRITES=1 and AETHERIX_ALLOW_TRAINING=1 only after separate approval. AETHERIX_ALLOW_AQICN_STORAGE, AETHERIX_ALLOW_OPEN_METEO_MODELED and AETHERIX_ALLOW_FREE_GROQ separately authorize those data and provider choices.

Hourly execution is scheduled at minute 17 UTC. Daily reporting and refresh are scheduled at 01:47 UTC (06:47 PKT). The hourly job evaluates the optional performance-drift trigger. GitHub schedules are best effort. Inspect workflow run summaries and verify the local ledger, retained daily report, cloud read-back and registry activation separately. This checkout has no verified hosted run.
