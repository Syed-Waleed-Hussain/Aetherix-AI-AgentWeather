# Aetherix AI web workspace

The React application uses the same views in hosted and local modes. Without `VITE_API_URL` the site reads the public forecast feed, which is renewed every hour. If the feed cannot be loaded or fails validation, it shows the forecast of 11 November 2026 from `dashboard/demo_snapshot.json` and labels it **Historical**. Neither needs a backend.

## Public site

From the repository root in PowerShell:

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
```

Open [127.0.0.1:5173](http://127.0.0.1:5173/). Leave `VITE_API_URL` unset. Inference, SQLite replay, local validation tables, current cloud verification and local pipeline records require the local workspace. The bundled report and holdout scores remain available.

## Local full intelligence

Use Python 3.12 and the validated project artifacts. The local model loader checks the historical dataset hash, feature schema and scikit-learn version. A fresh Git checkout contains the demo snapshot. Copy or restore the existing trusted local dataset and fitted artifacts through the original project workflow to enable inference.

**Terminal 1 — API, from the repository root**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-web.txt
$env:AETHERIX_ENABLE_INFERENCE = '1'
$env:AETHERIX_FRONTEND_ORIGINS = 'http://127.0.0.1:5173,http://localhost:5173'
.\.venv\Scripts\python.exe -m uvicorn aetherix_weather.web_api:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

**Terminal 2 — React, from the repository root**

```powershell
Set-Location frontend
npm.cmd install
$env:VITE_API_URL = 'http://127.0.0.1:8000'
npm.cmd run dev
```

Open [the workspace](http://127.0.0.1:5173/dashboard). Use **Run forecast** and then open **Agents** to see what each agent did. The workflow runs against the latest issue hour in the frozen local dataset by default. Remove `AETHERIX_ENABLE_INFERENCE` to use the API read-only. The default replay store is `outputs/agents/decisions.sqlite3`; the operator can override it with `AETHERIX_AGENT_DB`. Keep the API on loopback with a single worker unless you design a separate authenticated service architecture. The archive and local workspace both display historical forecast data.

Reports generated through the adapter use the existing deterministic template by default. To opt in to the existing Groq layout locally, set `AETHERIX_ENABLE_GROQ_LAYOUT=1`, `GROQ_API_KEY` and `GROQ_MODEL` in the API process environment. The existing provider validates the layout and records any deterministic fallback. Use only `VITE_API_URL` in frontend configuration.

## Static deployment

- **Cloudflare Pages** — Connect the existing repository when ready. Use `frontend` as the root, `npm run build` as the build command, `dist` as the output, and Node 22 or newer. The checked-in `public/_redirects` handles workspace deep links. Direct Upload can use the built `frontend/dist` directory. [Cloudflare Pages Git integration](https://developers.cloudflare.com/pages/get-started/git-integration/)
- **Vercel** — Import the repository on the Hobby plan and select `frontend` as the project root, Vite as the framework, `npm run build` as the build command and `dist` as the output. Enable **Include source files outside of the Root Directory** so the build can read the checked-in snapshot from `dashboard`. The SPA rewrite serves workspace deep links. [Vercel Vite configuration](https://vercel.com/docs/frameworks/frontend/vite)

Keep `VITE_API_URL` unset in static deployments. After a manual deployment, open `/dashboard/forecast` directly, refresh it, and confirm that the status reads **Live** with an issue time from the last two hours.

## Verification

```powershell
# From frontend/
npm.cmd run typecheck
npm.cmd run test
npm.cmd run build
npm.cmd run preview

# From the repository root
.\.venv\Scripts\python.exe -m pytest -q tests
git diff --check
```

## Design

The pages share one visual idea: 24 hours of sky over Karachi, coloured from the calculated height of the sun, with the forecast temperature as the horizon. The sun position is computed in `src/sky.ts` and the band is drawn in `src/SkyBand.tsx`. The Streamlit app uses the same formula and colours.

The charts are plain SVG in `src/ForecastChart.tsx` and `src/LineChart.tsx`. They can be read with the arrow keys, and each has the values in a table as well. Colours and spacing are defined once at the top of `src/style.css`. The typeface is [Archivo](https://fonts.google.com/specimen/Archivo) under the SIL Open Font License, served from the site itself.
