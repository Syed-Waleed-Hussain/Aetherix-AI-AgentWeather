# AETHERIX AI: AgentWeather

Hourly weather and air quality forecasts for Karachi, covering the next 24 hours. Built for the 10Pearls internship project.

**[Open the dashboard](https://aetherix-ai.vercel.app/)** or the [Streamlit version](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/), which sleeps when idle and then needs a click and about a minute to wake up. The full write-up is in the [project report](FINAL_PROJECT_REPORT.md).

[![Home page with the temperature forecast for the next 24 hours drawn over the colours of the Karachi sky](docs/home-page.jpg)](https://aetherix-ai.vercel.app/)

## What it does

The pipeline collects Karachi weather and air quality data, builds features, and forecasts the next 24 hours for temperature, humidity, precipitation, rain probability, wind speed and direction, UV index and AQI.

Four LangGraph agents run one after another and share the same state:

1. **Forecast** picks the best saved model for each metric and hour.
2. **Alert** checks fixed thresholds and writes advice for the general public, sensitive groups and outdoor workers.
3. **Weather Report** asks an LLM on Groq for a short news report. If the report contains a number that is not in the forecast, it is thrown away and a template is used.
4. **Drift** compares recent data with the training data and checks past forecasts against what actually happened.

```text
OpenWeather + AQICN + Open-Meteo
        |
   hourly features ---> Hopsworks
        |
Forecast -> Alert -> Weather Report -> Drift
        |
 SQLite ledger ---> public JSON feed ---> Vercel and Streamlit
```

Both dashboards read the same feed and have the same pages:

| Page | Shows |
|---|---|
| Overview | The next 24 hours at a glance, with the age and source of the data |
| Forecast | Each of the eight measures hour by hour |
| Alerts | Hours that reach an alert level, with advice for each audience |
| Report | The written report and how it was produced |
| Agents | What each agent did in the latest run, and when |
| Models | Test scores against the baseline, data analysis and SHAP explanations |
| Monitoring | Recent runs, drift and where the records are stored |

## Results

Temperature, 24 hours ahead, on 2,594 test cases:

| Model | MAE (°C) | RMSE (°C) |
|---|---:|---:|
| Same hour yesterday (baseline) | 0.578 | 0.854 |
| Random Forest | 0.594 | 0.852 |
| SARIMAX | 0.612 | 0.909 |
| LSTM | 0.731 | 1.058 |

Karachi's temperature changes little from one day to the next, so the simple baseline is hard to beat. The LSTM was the weakest of the four. Scores for every metric are in the [report](FINAL_PROJECT_REPORT.md#forecast-quality).

## Automation

| Job | Where it runs | What it does |
|---|---|---|
| Forecast feed | GitHub, hourly | Collects data, runs the four agents and updates both dashboards. Opens a GitHub issue when it finds drift |
| Training | GitHub, daily and when forecasts drift | Retrains all 192 metric and hour combinations on the newest data. Opens a GitHub issue if it fails |
| Hopsworks | My computer, hourly and daily scheduled tasks | Stores each run, keeps the training history and registers the models |

A new model replaces the live one only if its error is at least 2% lower on two weeks that neither model was trained on. It must also beat the "same hour yesterday" baseline. The [training run on the evening of 1 January](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/53157952896) replaced 44 of the 192, kept 100 and skipped 48 rain models, because there were too few rainy hours to judge them.

The Hopsworks key is not stored on GitHub, so two Windows scheduled tasks run these commands while my computer is on:

```powershell
.\.venv\Scripts\python.exe -m scripts.hopsworks_job hourly
.\.venv\Scripts\python.exe -m scripts.hopsworks_job daily
```

Before every upload they check that the project is still on the free plan and stop at 200 MB or 200 jobs a day. Failed uploads are tried again. After the computer has been off, the next hourly run fills in the missed hours from the public feed. `hopsworks_job status` shows recent runs, gaps and waiting uploads.

## Known limits

- **Air quality forecasts use modeled data.** AQICN has one active Karachi sensor, at the University of Karachi. Its AQI is measured on a different scale from the Open-Meteo estimates the models learned from, so the local pipeline records it for comparison only. AQICN does not allow its data to be republished, so it is not on the dashboards or in Hopsworks.
- **The weather training history is from Open-Meteo.** OpenWeather charges for past weather, and AQICN has no usable Karachi history. OpenWeather's past air pollution data is free, so a separate PM2.5 model is trained on 17,921 hours of it. That model beats the baseline 1, 6 and 12 hours ahead but not at 24, so the dashboards do not use it.
- **Hourly runs can be late.** GitHub starts scheduled jobs late or skips them, so a separate timer job starts the feed about once an hour and the daily training when it is overdue. The dashboards show the age of the forecast and mark it stale after 2 hours.
- **Rain amount is hard to predict.** The 24-hour forecast scores worse than always guessing the average (R² of -0.51). Rain probability does better.
- **High humidity is missed a day ahead.** The 24-hour forecast caught none of the 211 test hours at 90% or above. One hour ahead it caught 146.
- **Hopsworks is updated only while my computer is on.** Ten of the eleven model packages are registered there. The largest one, with the daily retrained models, waits for the next daily upload limit.

## Run it

You need Python 3.12 and Node 22. The commands are for Windows PowerShell.

Streamlit dashboard:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-web.txt -r dashboard/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

React dashboard:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Both open without API keys or model files. They read the public feed and fall back to a saved November forecast if it is unavailable.

To make a new forecast you also need the trained models, which are kept out of Git. Ask me for `baseline.zip`, put it in `outputs/`, and set `AETHERIX_BASELINE_SHA256` to the checksum in the [audit](docs/10PEARLS_COMPLIANCE_AUDIT.md). Then copy `.env.example` to `.env`, add your keys and run:

```powershell
.\.venv\Scripts\python.exe -m scripts.managed_state install
.\.venv\Scripts\python.exe -m scripts.run_pipeline hourly --allow-open-meteo-modeled --groq-free
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend run test
```

The Python suite also needs `requirements-day4b-cpu.txt` (PyTorch, CPU version). GitHub Actions runs both suites on every push. On 1 January 2027 it passed 210 Python tests, with 2 skipped, and 19 frontend tests.

## Folders

| Folder | Contents |
|---|---|
| `aetherix_weather/` | Data collection, features, models and the four agents |
| `scripts/` | Commands for backfill, training, the hourly pipeline and the feed |
| `dashboard/` | Streamlit app |
| `frontend/` | React app |
| `tests/` | Python tests |
| `.github/workflows/` | CI and the scheduled jobs |

More detail: [test evidence](FINAL_VERIFICATION.md) · [deployment](DEPLOYMENT_GUIDE.md) · [requirement checklist](docs/FINAL_SUBMISSION_CHECKLIST.md)

Weather data from [OpenWeather](https://openweathermap.org/) and [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
