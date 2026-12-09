"""Validate the React adapter using pinned public inputs and a temporary replay store."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from aetherix_weather.web_api import create_app
from aetherix_weather.web_models import RunView
from aetherix_weather.agent_workflow import DecisionStore, run_workflow

ROOT = Path(__file__).resolve().parents[1]
HOST = "http://127.0.0.1"


@pytest.fixture
def web(tmp_path, monkeypatch):
    db = tmp_path / "decisions.sqlite3"
    monkeypatch.delenv("AETHERIX_ENABLE_INFERENCE", raising=False)
    monkeypatch.setenv("AETHERIX_FRONTEND_ORIGINS", "http://127.0.0.1:5173")
    with TestClient(create_app(ROOT, db), base_url=HOST) as client:
        yield client, db


def test_read_endpoints_and_archived_coverage(web):
    client, _ = web
    for path in ("health", "overview", "forecast", "alerts", "report", "models", "agents",
                 "agents/history", "drift", "mlops"):
        assert client.get("/api/" + path).status_code == 200, path
    run = RunView.model_validate(client.get("/api/workspace").json())
    assert run.source == "bundled"
    assert run.data_status == "historical"
    assert len(run.predictions) == 192
    assert len({row.metric for row in run.predictions}) == 8
    assert run.issue_utc.isoformat() == "2026-11-11T18:00:00+00:00"
    assert run.report.provider == "template"
    assert run.alerts[0].precautions["outdoor_workers"]
    assert client.get("/api/mlops").json()["cloud_verification"] == "unverified"


def test_sqlite_replay_remains_explicitly_synthetic(web):
    client, db = web
    saved = run_workflow(ROOT, DecisionStore(db), synthetic=True, horizon=6)
    records = client.get("/api/agents/history").json()
    assert records[0]["request_id"] == saved["request_id"]
    row = client.get("/api/agents/runs/" + saved["request_id"]).json()
    assert row["data_status"] == "synthetic"
    assert len(row["decisions"]) == 4
    assert client.get("/api/workspace").json()["source"] == "bundled"


def test_validation_permissions_and_public_responses(web, monkeypatch):
    client, _ = web
    sentinel = "a-test-secret-marker-that-must-not-leak"
    monkeypatch.setenv("GROQ_API_KEY", sentinel)
    monkeypatch.setenv("HOPSWORKS_API_KEY", sentinel)
    assert client.post("/api/agents/run", json={}).status_code == 403
    invalid = client.post("/api/agents/run", json={"horizon": 25, "file": sentinel})
    assert invalid.status_code == 422
    assert sentinel not in invalid.text
    assert client.get("/api/models", params={"cohort": "anything"}).status_code == 422
    assert client.get("/api/agents/runs/invalid").status_code == 422
    assert client.get("/api/agents/runs/00000000-0000-0000-0000-000000000001").status_code == 404
    assert client.get("/api/health", headers={"Host": "untrusted.invalid"}).status_code == 400
    allowed = client.get("/api/workspace", headers={"Origin": "http://127.0.0.1:5173"})
    assert allowed.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert sentinel not in allowed.text
    denied = client.get("/api/mlops", headers={"Origin": "https://untrusted.invalid"})
    assert "access-control-allow-origin" not in denied.headers
    assert sentinel not in denied.text


def test_artifact_backed_langgraph_round_trip(tmp_path, monkeypatch):
    required = ("data/processed/features.csv", "artifacts/day3_5/selected_models.json",
                "artifacts/day3_5/selected_models.joblib", "artifacts/day5c/champion_selection.json",
                "artifacts/day3_5/test_predictions.csv")
    if not all((ROOT / name).is_file() for name in required):
        pytest.skip("Local fitted models and validated dataset are required.")
    monkeypatch.setenv("AETHERIX_ENABLE_INFERENCE", "1")
    monkeypatch.delenv("AETHERIX_ENABLE_GROQ_LAYOUT", raising=False)
    with TestClient(create_app(ROOT, tmp_path / "live.sqlite3"), base_url=HOST,
                    client=("127.0.0.1", 50123)) as client:
        blocked = client.post("/api/agents/run", json={}, headers={"Origin": "https://untrusted.invalid"})
        assert blocked.status_code == 403
        response = client.post("/api/agents/run", json={"issue": "2026-11-11T18:00:00Z", "horizon": 24})
        assert response.status_code == 200, response.text[:600]
        result = RunView.model_validate(response.json())
        assert result.mode == "local"
        assert result.data_status == "historical"
        assert len(result.predictions) == 192
        assert len(result.decisions) == 4
        assert result.report.provider == "template"
        assert result.drift.status
        replay = client.get("/api/agents/runs/" + str(result.request_id))
        assert replay.json()["predictions"] == response.json()["predictions"]
        assert client.get("/api/workspace").json()["request_id"] == str(result.request_id)
