# Deployment and operations

## Verified local deployment

Use the local steps in [README](README.md). Bind the inference API to loopback. The POST inference route requires the local feature file and trusted model bundle, explicit enablement, and a local API client. The default React and Streamlit snapshot paths expose historical evidence.

## Public live feed

The [public-feed workflow](.github/workflows/public-feed.yml) runs the real pipeline each hour and publishes `latest.json` to a data-only `live-data` branch. Both dashboards read that file. It uses the free runner allowance for public repositories and never contacts Hopsworks. If a run fails, the previous forecast stays published and the dashboards mark it stale.

Activate it after the reviewed revision is on `main`:

1. Create a **draft** release tagged `model-baseline` and attach `outputs/baseline.zip`. Drafts are visible only to people with write access. Keep it a draft, because the archive holds the model files.
2. Add the repository secrets `OPENWEATHER_API_KEY` and `GROQ_API_KEY`. Without the first, modeled estimates are used and labeled.
3. Set the repository variable `AETHERIX_ALLOW_FREE_GROQ=1` to use Groq for the report.
4. Set the repository variable `AETHERIX_ENABLE_PUBLIC_FEED=1`.
5. Run **Public forecast feed** once from the Actions tab. Confirm that `live-data/latest.json` exists and that both dashboards show **Live pipeline forecast**.

GitHub skips many scheduled runs, so [Hourly feed timer](.github/workflows/feed-timer.yml) also starts the feed. Create an environment named `feed-hourly` with a 59 minute wait timer, then run the workflow once. Each run waits without using a runner, starts the feed and starts the next timer.

To stop it, clear `AETHERIX_ENABLE_PUBLIC_FEED`. The dashboards then move to stale and expired labels without further changes. GitHub can delay or drop scheduled runs, so the job tries every ten minutes and skips an hour that is already published. GitHub also disables schedules after 60 days without repository activity.

`VITE_FEED_URL` (React build) and `AETHERIX_FEED_URL` (Streamlit) override the feed address. Set either to `off` to show only the archive.

## Daily training and Hopsworks

[Daily and drift training](.github/workflows/train-models.yml) uses the same draft release and the same `AETHERIX_ENABLE_PUBLIC_FEED` switch as the feed. It passes replaced models to the feed through the Actions cache and does not contact Hopsworks. GitHub can skip its daily schedule, so the hourly timer also starts it when no daily run has succeeded in 23 hours. The run name shows what started it. A failed run opens a **Model training failed** issue.

Hopsworks work runs on the computer that holds the key in `.env`. It needs both `.venv` and `.venv-hopsworks`:

```powershell
.\.venv\Scripts\python.exe -m scripts.hopsworks_job hourly
.\.venv\Scripts\python.exe -m scripts.hopsworks_job daily
```

`hourly` stores one run in the six log tables. `daily` updates the training history, trains from it and registers the models. Uploads stop if the project leaves the free plan or reaches 200 MB or 200 jobs in a UTC day. Models that do not fit are registered on the next run.

A failed step stops only the steps that need its result. Uploads are tried three times and each step stops after 45 minutes. Batches that could not be sent wait in `outputs/hopsworks-batch/outbox` and go out together on the next run. The hourly job also rebuilds hours missed while the computer was off from the history of the `live-data` branch. Those rows have `run_origin` set to `github_public_feed`.

Check the state at any time, and test the registered models:

```powershell
.\.venv\Scripts\python.exe -m scripts.hopsworks_job status
.\.venv-hopsworks\Scripts\python.exe -m scripts.hopsworks_training download
.\.venv\Scripts\python.exe -m scripts.registry_inference
```

Do not run the download while a scheduled job is running. Two Hopsworks sessions at once break each other's certificates.

On Windows, Task Scheduler runs them as **Aetherix Hopsworks hourly** (10 minutes past each hour) and **Aetherix Hopsworks daily** (5:30 AM). They run only while the owner is signed in. Progress is written to `outputs/hopsworks-job.log`. To stop them, disable both tasks.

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

The existing sample test requires a previously uploaded sample. The 22 December read-only check matched the existing 24 rows. Six operational groups and both registry entries still need authorized creation.

## Explicitly authorized external writes

Before any write confirm a free project, free job allowance, storage and bandwidth in the operator console. Provide AETHERIX_FREE_QUOTA_DATE as the current UTC date YYYY-MM-DD, AETHERIX_FREE_BYTES as the approved remaining storage budget in bytes and AETHERIX_FREE_JOBS as the approved operation budget. Set them in the process environment. Use the same workspace for sequential runs. The local reservation journal charges four times estimated payload size and a job unit per group, registration or checkpoint operation. This is an additional limit, not a metering API. Count retries and external activity when choosing conservative values. Recheck before resuming after a failure.

Use a runtime with both project requirements and the Hopsworks SDK. Install the SDK into the runner's .venv when the read-only tests and dependency checks pass. AQICN prohibits redistribution of cached or archived data. Confirm permitted station data storage and attribution before selecting cloud storage for station-derived records. The flag represents operator confirmation of those rights. [AQICN terms](https://aqicn.org/api/)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-day5-hopsworks.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly --execute-cloud --confirm-write --allow-aqicn-storage
.\.venv\Scripts\python.exe -m scripts.run_pipeline sync --execute-cloud --confirm-write --allow-aqicn-storage
.\.venv\Scripts\python.exe -m scripts.train_feature_store --trigger daily --execute-training --execute-cloud --confirm-write
```

Without --allow-aqicn-storage, AQICN readings are left out of the payload and stay on this computer. The first command queues a payload before sending. The sync command retries pending payloads with stable keys. The refresh command consumes recent eligible Feature Store vintages, rotates through eight metrics at horizons 1 to 24, and retains the incumbent if sample gates, comparison, registration or hash verification fail. The original classical, LSTM and SARIMAX artifacts stay in their versioned local directories. See operator flags for historical Feature Store and LSTM registry workflows.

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

Use the [remaining-work checklist](docs/10PEARLS_REMAINING_WORK.md) for the private baseline path, protected environment, dated budgets and bootstrap. Both jobs run on ubuntu-latest with Python 3.12 and a shared concurrency group. They restore HopsFS state and retain a rolling SQLite window, pending batches, reports, refresh receipts, active artifacts and evaluation cursors. Only the older of two checkpoint slots is rewritten. Each write is downloaded and compared before success. A missing or corrupt latest checkpoint requires operator investigation. Keep the last verified slot and the authentication key available.

The hourly run starts at minute 17 UTC. The daily run starts at 01:47 UTC. Job limits are 20 and 30 minutes respectively. Smaller training step timeouts constrain CPU work. Check the actual transfer and materialization cost of a single authorized dispatch before allowing a recurring schedule. If allowances do not fit, leave schedules off.
