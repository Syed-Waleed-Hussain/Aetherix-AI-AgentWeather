"""Local FastAPI adapter. Launch with one worker on a loopback interface."""

from contextlib import asynccontextmanager
from functools import lru_cache
import os
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd

from dashboard.data import champion_rows, comparisons, current_status, read_object, replay, run_history

from .agent_reporting import AUDIENCES, PRECAUTIONS
from .web_models import (
    Alert, Drift, Evaluation, Forecast, Health, Metric, Mlops, Operations, Overview,
    Report, RunInput, RunSummary, RunView,
)

ROOT = Path(__file__).resolve().parents[1]


def create_app(root: Path = ROOT, db: Path | None = None) -> FastAPI:
    db = db or Path(os.getenv("AETHERIX_AGENT_DB", root / "outputs/agents/decisions.sqlite3"))
    artifacts = root / "artifacts"
    bundle = read_object(root / "dashboard/demo_snapshot.json")
    configured = os.getenv("AETHERIX_FRONTEND_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
    origins = [origin.strip() for origin in configured.split(",")
               if origin.strip().startswith(("http://", "https://")) and "*" not in origin]
    run_lock = Lock()
    source = None
    source_version = None
    local_inputs = [root / "data/processed/features.csv",
                    artifacts / "day3_5/selected_models.json", artifacts / "day3_5/selected_models.joblib"]
    versioned_inputs = [*local_inputs, artifacts / "day5c/champion_selection.json",
                        artifacts / "day3_5/test_predictions.csv"]

    @asynccontextmanager
    async def lifecycle(_app):
        yield
        evaluation.cache_clear()

    app = FastAPI(title="Aetherix AI Local Intelligence", lifespan=lifecycle)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], allow_credentials=False)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _error):
        return JSONResponse(status_code=422, content={"detail": "Invalid weather API input."})

    @app.exception_handler(Exception)
    async def unavailable(_request, _error):
        return JSONResponse(status_code=503, content={"detail": "Local weather data could not be read."})

    def enabled() -> bool:
        return os.getenv("AETHERIX_ENABLE_INFERENCE") == "1" and all(p.is_file() for p in local_inputs)

    def history(with_drift=False) -> list[dict]:
        try:
            rows = run_history(db)
            if with_drift:
                for row in rows:
                    row["drift_status"] = replay(db, row["request_id"]).get("drift", {}).get("status")
            return rows
        except (sqlite3.Error, ValueError) as exc:
            raise HTTPException(503, "Local run history could not be read.") from exc

    def saved(request_id: UUID | None = None) -> tuple[dict, str]:
        try:
            if request_id:
                result = replay(db, str(request_id))
                if not result:
                    raise HTTPException(404, "Saved run not found.")
                return result, "sqlite"
            for row in history():
                if (row["mode"] in {"local", "current"} and row["completed_at_utc"]
                        and row["forecast_status"] in {"ok", "partial"}):
                    result = replay(db, row["request_id"])
                    if result:
                        return result, "sqlite"
            if bundle:
                return bundle, "bundled"
            raise HTTPException(503, "No saved forecasts are available.")
        except (sqlite3.Error, ValueError) as exc:
            raise HTTPException(503, "Local forecast could not be read.") from exc

    def view(state: dict, origin: str) -> RunView:
        data = dict(state)
        data.update(
            source=origin, inference_enabled=enabled(), report=state.get("report") or None,
            forecast_status=state.get("statuses", {}).get("forecast"),
            drift_status=state.get("drift", {}).get("status"),
            data_status=("synthetic" if state["mode"] == "synthetic" else
                         "unavailable" if not state.get("issue_utc") or not state.get("predictions") else
                         current_status(state) if state["mode"] == "current" else "historical"),
            alerts=[dict(alert, precautions=dict(zip(AUDIENCES, PRECAUTIONS.get(alert["type"], ()))))
                    for alert in state.get("alerts", [])],
        )
        return RunView.model_validate(data)

    @lru_cache(maxsize=48)
    def evaluation(cohort, horizon):
        local = comparisons(artifacts, cohort, horizon)
        return local.astype(object).where(pd.notna(local), None).to_dict("records")

    @app.get("/api/health")
    def health() -> Health:
        return Health(inference_enabled=enabled())

    @app.get("/api/workspace")
    def workspace() -> RunView:
        return view(*saved())

    @app.get("/api/overview")
    def overview() -> Overview:
        return workspace()

    @app.get("/api/forecast")
    def forecast() -> Forecast:
        return workspace()

    @app.get("/api/alerts")
    def alerts() -> list[Alert]:
        return workspace().alerts

    @app.get("/api/report")
    def report() -> Report | None:
        return workspace().report

    @app.get("/api/agents")
    def agents() -> Operations:
        return workspace()

    @app.get("/api/drift")
    def drift() -> Drift:
        return workspace().drift

    @app.get("/api/models")
    def models(cohort: Literal["SARIMAX", "LSTM"] = "LSTM",
               horizon: Annotated[int, Query(ge=1, le=24)] = 1,
               metric: Metric = "temperature_c") -> Evaluation:
        local = evaluation(cohort, horizon)
        scores = local or bundle.get("evaluation", {}).get(cohort, {}).get(str(horizon), [])
        champions = champion_rows(artifacts, metric)
        candidates = artifacts / "day3_5/model_evaluation.csv"
        validation = []
        if candidates.is_file():
            table = pd.read_csv(candidates)
            selected = table.loc[table["split"].eq("validation") & table["metric"].eq("temperature_c")
                                 & table["horizon_hours"].eq(horizon), ["model", "n", "mae", "rmse", "r2"]]
            if selected["n"].nunique() == 1:
                validation = selected.astype(object).where(pd.notna(selected), None).to_dict("records")
        manifest = read_object(artifacts / "day5c/champion_selection.json")
        metadata = read_object(artifacts / ("day4b/lstm_metadata.json" if cohort == "LSTM"
                                            else "day4a/temperature/statistical_metadata.json"))
        classical = read_object(artifacts / "day3_5/selected_models.json").get("training_metadata", {})
        return Evaluation(
            cohort=cohort, horizon=horizon, scores=scores, source="local_artifacts" if local else "bundled",
            champions=[{"hour": row["Hour"], "name": row["Champion"], "metric": row["Validation metric"],
                        "score": row["Score"], "reason": row["Decision"]} for row in champions.to_dict("records")],
            validation_scores=validation,
            dataset_sha256=(metadata.get("dataset_sha256") if local else
                            bundle.get("model_provenance", {}).get("dataset_sha256")),
            validation_dataset_sha256=classical.get("dataset_sha256"),
            champion_dataset_sha256=manifest.get("dataset_sha256"),
        )

    @app.get("/api/model-evidence")
    def model_evidence() -> dict:
        plots = sorted(path.stem for path in (artifacts / "day3_5/eda").glob("*.png"))
        return {
            "eda": read_object(root / "dashboard/eda_summary.json"),
            "plots": plots,
            "shap": read_object(root / "dashboard/shap_summary.json").get("explanations", []),
        }

    @app.get("/api/model-evidence/plots/{name}")
    def evidence_plot(name: str) -> FileResponse:
        if not name or any(char not in "abcdefghijklmnopqrstuvwxyz_" for char in name):
            raise HTTPException(404, "EDA plot unavailable.")
        path = artifacts / "day3_5/eda" / f"{name}.png"
        if not path.is_file():
            raise HTTPException(404, "EDA plot unavailable.")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/agents/history")
    def runs() -> list[RunSummary]:
        return history(with_drift=True)

    @app.get("/api/agents/runs/{request_id}")
    def saved_run(request_id: UUID) -> RunView:
        return view(*saved(request_id))

    @app.get("/api/mlops")
    def mlops() -> Mlops:
        quality = read_object(root / "data/reports/quality_report.json")
        coverage = quality.get("actual_date_range_utc", {})
        return Mlops(
            dataset_available=local_inputs[0].is_file(), dataset_sha256=quality.get("dataset_version_sha256"),
            dataset_start_utc=coverage.get("start"), dataset_end_utc=coverage.get("end"),
            local_registry_package=(artifacts / "day5c/temperature_lstm_registry_metadata.json").is_file(),
            ingestion=read_object(root / "outputs/mlops/ingestion.json") or None,
            training_gate=read_object(root / "outputs/mlops/training-gate.json") or None,
        )

    @app.post("/api/agents/run")
    def run(payload: RunInput, request: Request) -> RunView:
        nonlocal source, source_version
        if not enabled():
            raise HTTPException(403, "Local run is disabled or model inputs are missing.")
        origin = request.headers.get("origin")
        if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
                or (origin is not None and origin not in origins)
                or request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"):
            raise HTTPException(403, "Inference is restricted to the local workspace.")
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "A forecast is already running.")
        try:
            from .agent_forecast import InputError, LocalForecastSource
            from .agent_reporting import groq_report_layout
            from .agent_workflow import DecisionStore, run_workflow

            def revision(path):
                info = path.stat() if path.is_file() else None
                return (info.st_mtime_ns, info.st_size) if info else None

            version = tuple(map(revision, versioned_inputs))
            if source is None or source_version != version:
                source = LocalForecastSource(root)
                source_version = version
            try:
                state = run_workflow(root, DecisionStore(db), horizon=payload.horizon,
                                     issue=payload.issue.isoformat() if payload.issue else None,
                                     audience=payload.audience, source=source,
                                     provider=groq_report_layout if os.getenv("AETHERIX_ENABLE_GROQ_LAYOUT") == "1" else None)
            except InputError as exc:
                raise HTTPException(422, "Issue time must be an exact hour with a UTC offset.") from exc
            return view(state, "sqlite")
        finally:
            run_lock.release()

    return app


app = create_app()
