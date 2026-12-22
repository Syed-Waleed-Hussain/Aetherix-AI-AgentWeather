"""Regression coverage for the current feature-to-ledger path and bounded model refresh."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import requests
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aetherix_weather.agent_drift import drift_result
from aetherix_weather.agent_forecast import prediction
from aetherix_weather.agent_reporting import calculate_alerts, validated_thresholds
from aetherix_weather.agent_workflow import DecisionStore, run_workflow
from aetherix_weather.cloud_events import export_records, persist
from aetherix_weather.api import OpenMeteoAPIError
from aetherix_weather.current_pipeline import fuse, modeled_hours, persist_raw
from aetherix_weather.current_providers import ProviderUnavailable, aqicn, openweather
from aetherix_weather.statistical import load_sarimax_artifact
from aetherix_weather.web_api import create_app
from scripts.explain_models import linear_shap
from scripts.train_feature_store import candidate, register_and_activate

ROOT = Path(__file__).resolve().parents[1]
ISSUE = pd.Timestamp("2026-10-01T12:00:00Z")


def observation(source, stamp=ISSUE, **fields):
    return {"source": source, "timestamp_utc": stamp.isoformat(), "source_timestamp": stamp.isoformat(),
            "ingested_at_utc": ISSUE.isoformat(), **fields}


def test_provider_units_station_age_and_redaction(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "key-for-unit-test")
    monkeypatch.setenv("AQICN_API_TOKEN", "token-for-unit-test")
    t = ISSUE.to_pydatetime()
    weather = {"dt": int(t.timestamp()), "main": {"temp": 31, "humidity": 80}, "wind": {"speed": 5}}
    station = {"status": "ok", "data": {"time": {"iso": t.isoformat()}, "aqi": 105, "idx": 102,
                                       "iaqi": {"pm25": {"v": 62}}}}
    session = SimpleNamespace(get=lambda url, **_: SimpleNamespace(
        status_code=200, json=lambda: weather if "openweathermap" in url else station
    ))
    assert openweather(session, t)["wind_speed_kmh"] == 18
    assert openweather(session, t)["precipitation_mm"] is None
    item = aqicn(session, t)
    assert item["us_aqi"] == 105 and "pm2_5_ug_m3" not in item
    with pytest.raises(ProviderUnavailable, match="aqicn_stale_or_future"):
        aqicn(session, t + timedelta(hours=3))

    def leaked(*_args, **_kwargs):
        raise requests.Timeout("url with token-for-unit-test")

    session.get = leaked
    with pytest.raises(ProviderUnavailable, match="aqicn_network_error") as exc:
        aqicn(session, t)
    assert "token-for-unit-test" not in str(exc.value)


def test_current_fusion_and_forecast_audit(tmp_path):
    modeled = observation("open_meteo_modeled", temperature_c=25, uv_index=5)
    real = observation("openweather", temperature_c=30)
    air = observation("aqicn", us_aqi=145)
    raw = [("weather", modeled), ("weather", real), ("air", air)]
    db = tmp_path / "data.sqlite3"
    begin = ISSUE - pd.Timedelta(48, unit="h")
    stored = persist_raw(db, raw + raw, begin.isoformat(), ISSUE.isoformat())
    assert len(stored) == 3
    strict = fuse(stored, begin, ISSUE, False)[-1]
    records = fuse(stored, begin, ISSUE, True)
    assert strict["uv_index"] is None
    assert records[-1]["field_lineage"]["uv_index"]["source"] == "open_meteo_modeled"
    with pytest.raises(ValueError, match="UTC bucket"):
        fuse([("weather", real | {"source_timestamp": begin.isoformat()})], begin, ISSUE, True)
    assert records[-1]["temperature_c"] == 30 and records[-1]["uv_index"] == 5
    assert records[-1]["field_sources"] == {
        "temperature_c": "openweather", "uv_index": "open_meteo_modeled", "us_aqi": "aqicn",
    }

    def forecast(_requested, horizon):
        assert horizon == 24
        return {"issue_utc": ISSUE.isoformat(), "predictions": [
            prediction("temperature_c", hour, ISSUE, 30.0, {"name": "fixture"}) for hour in range(1, 25)
        ], "forecast_fallbacks": [], "coverage_gaps": [],
            "model_provenance": {"mode": "current_modeled_inputs", "sources": records[-1]["field_sources"]}}

    source = SimpleNamespace(forecast=forecast, monitor=lambda _store: drift_result([], [], ISSUE.isoformat()))
    store = DecisionStore(db)
    state = run_workflow(tmp_path, store, current=True, source=source, provider=lambda _: "conditions_first")
    assert len(store.replay(state["request_id"])) == 4
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM forecast_ledger").fetchone()[0] == 24
    assert state["llm_audit"]["response"] == "conditions_first"
    assert state["llm_audit"]["latency_ms"] >= 0
    groups = export_records(stored, records[-1:], state)
    assert {name: len(rows) for name, rows in groups.items()} == {
        "raw_observations": 3, "processed_features": 1, "forecast_ledger": 24,
        "agent_log": 4, "llm_log": 1, "drift_log": 1,
    }
    with pytest.raises(PermissionError, match="explicit|confirmation"):
        persist(groups)
    with pytest.raises(PermissionError, match="AQICN"):
        persist(groups, authorized=True)
    client = TestClient(create_app(tmp_path, db), base_url="http://localhost")
    view = client.get(f"/api/agents/runs/{state['request_id']}").json()
    assert view["data_status"] in {"archived_current", "modeled_inputs"}
    assert len(view["predictions"]) == 24


def test_modeled_fallback_reads_full_history_and_excludes_future_hours(monkeypatch):
    end = ISSUE.to_pydatetime()
    start = end - timedelta(hours=71)
    times = [(start + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(72)]
    payload = {"timezone": "GMT", "hourly": {"time": times, "temperature_2m": [26] * 72}}

    def request(_session, _url, params, timeout):
        assert params["start_hour"] == start.strftime("%Y-%m-%dT%H:%M")
        assert params["end_hour"] == end.strftime("%Y-%m-%dT%H:%M")
        return payload

    monkeypatch.setattr("aetherix_weather.current_pipeline.request_json", request)
    fields = {"temperature_2m": "temperature_c"}
    rows = modeled_hours(object(), end + timedelta(minutes=17), "fixture", fields)
    assert len(rows) == 72 and rows[-1]["timestamp_utc"] == end.isoformat()
    times[-1] = (end + timedelta(hours=1)).isoformat(timespec="minutes")
    with pytest.raises(OpenMeteoAPIError, match="mismatched UTC hours"):
        modeled_hours(object(), end + timedelta(minutes=17), "fixture", fields)


def test_contextual_wind_shift_wraps_and_has_audience_specific_precautions():
    rows = [prediction(metric, hour, ISSUE, value, {"name": "fixture"})
            for metric, hour, value in (
                ("wind_direction_degrees", 1, 355), ("wind_direction_degrees", 2, 5),
                ("wind_direction_degrees", 3, 170), ("wind_speed_kmh", 2, 55), ("wind_speed_kmh", 3, 55),
                ("relative_humidity_percent", 1, 98), ("rain_occurred", 1, .96),
            )]
    alerts = calculate_alerts(rows, validated_thresholds({}), "outdoor_workers")
    assert {alert["type"] for alert in alerts} == {"wind_shift", "strong_wind", "rain_likely", "high_humidity"}
    wind = next(alert for alert in alerts if alert["type"] == "wind_shift")
    assert wind["peak"] == 165 and wind["severity"] == "high" and "secure" in wind["precaution"]


def test_real_explanation_contract_and_shap_additivity():
    X = pd.DataFrame({"first": np.arange(10), "second": np.arange(10) ** 2})
    model = make_pipeline(StandardScaler(), Ridge()).fit(X, X["first"] ** 2)
    base, values, residual = linear_shap(model, X.iloc[:4], X.iloc[4:])
    np.testing.assert_allclose(base + values.sum(axis=1), model.predict(X.iloc[4:]))
    assert residual < 1e-10
    with pytest.raises(ValueError, match="feature order"):
        linear_shap(model, X, X[["second", "first"]])
    app = create_app(ROOT, Path(tempfile.gettempdir()) / "aetherix-nonexistent-evidence.sqlite3")
    with TestClient(app, base_url="http://localhost") as client:
        evidence = client.get("/api/model-evidence").json()
        assert evidence["eda"]["dataset"]["row_count"] > 0
        assert {row["metric"] for row in evidence["shap"]} == {"us_aqi", "wind_speed_kmh"}
        assert client.get("/api/model-evidence/plots/private_secret").status_code == 404


def test_training_on_a_common_purged_cohort_and_registry_gate(tmp_path):
    times = pd.date_range(ISSUE, periods=280, freq="h")
    rows = [observation("openweather", stamp, temperature_c=12 + i * 0.1,
                        field_sources={"temperature_c": "openweather"}) for i, stamp in enumerate(times)]
    source = SimpleNamespace(
        selections={("temperature_c", 24): {"feature_columns": ["temperature_c"]}},
        frame=pd.DataFrame({"_timestamp_utc": [ISSUE - pd.Timedelta(1, unit="h")]}),
        dataset_hash="fixture-digest", _forecast_value=lambda *_: 15.0,
    )
    report, estimator = candidate(source, rows, {})
    assert report["status"] == "validated_candidate"
    assert report["incumbent_metrics"]["mae"] > report["validation_score"]
    assert report["train"] == 172 and report["validation"] >= 24
    assert report["validation_timestamps_sha256"]
    assert estimator is not None and not list(tmp_path.iterdir())
    with pytest.raises(PermissionError):
        register_and_activate(object(), tmp_path, report, estimator)
    assert candidate(source, rows, report)[0]["status"] == "no_new_data"
    for row in rows:
        row["field_sources"]["temperature_c"] = "open_meteo_modeled"
    assert candidate(source, rows, {})[0]["status"] == "no_observed_temperature_targets"


def test_registry_round_trip_failure_preserves_activation_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.train_feature_store.reserve", lambda *_: None)
    evidence = {"validation_score": 0.5, "selection_metric": "mae", "metric": "temperature_c",
                "status": "validated_candidate", "validation": 24, "validation_timestamps_sha256": "fixture",
                "incumbent_metrics": {"mae": 1}, "candidates": {"ridge": {"mae": 0.5}},
                "model": "ridge", "horizon": 24}
    class Registry:
        def __init__(self):
            self.payload = None
            self.fail_readback = True
            self.python = self
            self.version = 3
            self.description = ""

        def get_models(self, _name):
            return [self] if self.payload else []

        def create_model(self, _name, *, description, metrics):
            self.description = description
            assert metrics == {"validation_mae": 0.5}
            return self

        def save(self, path):
            self.metadata = (Path(path) / "metadata.json").read_bytes()
            self.payload = (Path(path) / "candidate.joblib").read_bytes()
            return self

        def get_model(self, _name, *, version):
            assert version == self.version
            return self

        def download(self, directory):
            (Path(directory) / "candidate.joblib").write_bytes(
                b"invalid model download" if self.fail_readback else self.payload
            )
            (Path(directory) / "metadata.json").write_bytes(self.metadata)
            return directory

    registry = Registry()
    receipt = tmp_path / "active.json"
    receipt.write_text('{"artifact":"previous.joblib"}', encoding="utf-8")
    estimator = Ridge().fit(pd.DataFrame({"temperature_c": [20, 25, 30]}), [18, 23, 31])
    with pytest.raises(ValueError, match="digest differs"):
        register_and_activate(registry, tmp_path, evidence, estimator, authorized=True)
    assert json.loads(receipt.read_text())["artifact"] == "previous.joblib"
    assert not list(tmp_path.glob("*.joblib"))
    registry.fail_readback = False
    register_and_activate(registry, tmp_path, evidence, estimator, authorized=True)
    active = json.loads(receipt.read_text())
    assert active["registry_version"] == 3 and (tmp_path / active["artifact"]).is_file()


def test_ledger_export_stable_after_replay(tmp_path):
    store = DecisionStore(tmp_path / "ledger.sqlite3")
    state = run_workflow(tmp_path, store, synthetic=True)
    assert export_records([], [], state) == export_records([], [], store.replay(state["request_id"])[-1])
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("SELECT count(*) FROM forecast_ledger").fetchone()[0] == 0


def test_existing_sqlite_snapshots_populate_ledger_once(tmp_path):
    path = tmp_path / "existing.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE agent_steps (request_id TEXT, step INT, agent TEXT, state_json TEXT)")
        state = {"mode": "local", "issue_utc": ISSUE.isoformat(), "predictions": [
            prediction("temperature_c", 24, ISSUE, 27, {"name": "prior_champion"})
        ]}
        connection.execute("INSERT INTO agent_steps VALUES ('prior', 1, 'forecast', ?)", (json.dumps(state),))
    DecisionStore(path)
    DecisionStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT request_id, horizon, value FROM forecast_ledger").fetchall() == [
            ("prior", 24, 27.0)
        ]


def test_legacy_sarimax_artifact_can_forecast(tmp_path):
    import joblib
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fitted = SARIMAX(np.arange(1.0, 51.0), order=(1, 0, 0)).filter([0.95, 1.0])
    path = tmp_path / "legacy.joblib"
    joblib.dump(fitted, path)
    np.testing.assert_allclose(load_sarimax_artifact(path).forecast(24), fitted.forecast(24))
