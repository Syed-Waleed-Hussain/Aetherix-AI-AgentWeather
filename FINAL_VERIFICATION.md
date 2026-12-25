# Final verification | 25 December 2026

[Vercel dashboard](https://aetherix-ai.vercel.app/) · [Streamlit dashboard](https://aetherix-ai-agentweather-ehmuptrinjmjlnjuhnunin.streamlit.app/) · [Project report](FINAL_PROJECT_REPORT.md) · [Setup](README.md)

**Local forecast verified. Hosted automation remains incomplete.** This record distinguishes the saved local run, live provider checks, public demonstrations and GitHub execution history.

## Forecast and provider checks

| Check | Evidence |
|---|---|
| Local forecast | Request `a78ec8b5-c756-4348-af2a-a8c645a6df95`, issued 25 December 2026 at 10:00 UTC. Eight outputs × 24 hours = 192 predictions. Forecast, Alert, Weather Report and Drift all returned `ok`. |
| Input lineage | All issue-hour fields came from the explicitly enabled Open-Meteo modeled fallback. No alerts. Template report. No live Groq call recorded. |
| OpenWeather | Separate Windows live probe passed. Observation 10:49:03 UTC, age 191 seconds at receipt. |
| AQICN | Station 13747 was outside Karachi. Local station 11790 last reported on 4 March 2025. The stale reading was excluded. |
| Drift | 13 of 17 inputs flagged in December. No matched forecast errors and no retraining request. The public November snapshot separately reports 8 input flags and 56 forecast error flags. |
| Public access | Vercel loaded and Streamlit loaded after waking. Both showed an archived issue dated 11 November 2026 at 18:00 UTC. Neither published the December forecast. |

The local evidence files `outputs/live-test/last-hourly.json` and `outputs/agents/live-test.sqlite3` are ignored by Git. Reviewers can inspect the bundled [historical snapshot](dashboard/demo_snapshot.json), [EDA](dashboard/eda_summary.json) and [SHAP results](dashboard/shap_summary.json). Running the current pipeline again produces a new issue.

## Local verification

| Check | Result |
|---|---|
| Python suite | Earlier full suite before the smoke tests were added: 153 passed, 1 skipped. Final focused rerun: 28 passed. The opt-in Hopsworks live read was disabled. |
| Frontend | 15 Vitest tests passed. TypeScript and the Vite production build passed. |
| Model quality | Recalculated +24-hour scores and threshold counts from 2,594 archived cases per metric. The [report](FINAL_PROJECT_REPORT.md) includes precipitation R² of −0.5071 and 211 missed humidity exceedances. |
| Explainability | Ridge SHAP for wind speed and AQI used 64 background and 64 test rows each. Both maximum additivity errors were below 5 × 10⁻¹⁴. |
| Pilot | The local check accepted a single modeled +1-hour temperature event of 872 bytes, with a 3,488-byte budget reservation estimate. No remote read-back count is available. |

Run from the repository root with the project environments and frontend dependencies installed.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
git diff --check
```

## Hosted execution and outstanding checks

The [public repository](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather) was at `a537e9f`. [Push CI](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/51776335621) passed both test and frontend jobs. No schedule or manual dispatch was recorded for this commit at review. On `8b80ad5`, nine [hourly](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/51771120210) and three [daily](https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/actions/runs/51752620900) runs were skipped. See the [submission checklist](docs/FINAL_SUBMISSION_CHECKLIST.md) for gates and the local-only pilot dependencies.

Hopsworks SDK 5.2.3 targets `aetherix_agentweather`. The previously verified 24 rows belong to the historical Feature Group only. A fresh sandbox inventory failed at login with `ConnectionError`. Production event counts, registry activation and live dashboard updates remain unverified.

The one-record pilot remains **blocked** pending confirmation of free storage including overhead, one materialization job and up to three queries without charges. The local guard checks dated byte and job budgets. It cannot establish the provider's remaining query allowance. The pilot excludes AQICN raw data. Checkpoint archives require separate review because they can contain the local observation journal.
