# Aetherix AI web workspace

The React application uses the same views in hosted and local modes. Bundled mode imports the verified forecast directly from `dashboard/demo_snapshot.json`. It shows a Karachi forecast issued at 18:00 UTC / 23:00 PKT on 11 November 2026 with 24 hours across eight metrics. It has no backend dependency.

## Hosted demo preview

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

Open [the workspace](http://127.0.0.1:5173/dashboard). Use **Run 24-hour forecast** and then **Agent operations** to inspect the recorded node outcomes. The workflow runs against the latest issue hour in the frozen local dataset by default. Remove `AETHERIX_ENABLE_INFERENCE` to use the API read-only. The default replay store is `outputs/agents/decisions.sqlite3`; the operator can override it with `AETHERIX_AGENT_DB`. Keep the API on loopback with a single worker unless you design a separate authenticated service architecture. The archive and local workspace both display historical forecast data.

Reports generated through the adapter use the existing deterministic template by default. To opt in to the existing Groq layout locally, set `AETHERIX_ENABLE_GROQ_LAYOUT=1`, `GROQ_API_KEY` and `GROQ_MODEL` in the API process environment. The existing provider validates the layout and records any deterministic fallback. Use only `VITE_API_URL` in frontend configuration.

## Static deployment

- **Cloudflare Pages** — Connect the existing repository when ready. Use `frontend` as the root, `npm run build` as the build command, `dist` as the output, and Node 22 or newer. The checked-in `public/_redirects` handles workspace deep links. Direct Upload can use the built `frontend/dist` directory. [Cloudflare Pages Git integration](https://developers.cloudflare.com/pages/get-started/git-integration/)
- **Vercel** — Import the repository on the Hobby plan and select `frontend` as the project root, Vite as the framework, `npm run build` as the build command and `dist` as the output. Enable **Include source files outside of the Root Directory** so the build can read the checked-in snapshot from `dashboard`. The SPA rewrite serves workspace deep links. [Vercel Vite configuration](https://vercel.com/docs/frameworks/frontend/vite)

Keep `VITE_API_URL` unset in static deployments. After a manual deployment, open `/dashboard/forecast` directly, refresh it, and confirm that the mode is **Hosted demo** and the issue is labeled **HISTORICAL**.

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

The Three.js scene and charts load in separate chunks. The Earth artwork uses public-domain Natural Earth land polygons from the World Atlas dataset, with custom rendering and simulated atmospheric effects. [Natural Earth terms](https://www.naturalearthdata.com/about/terms-of-use/) [World Atlas](https://github.com/topojson/world-atlas)
