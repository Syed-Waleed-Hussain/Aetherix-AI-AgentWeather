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
LOCAL = {"name": "Karachi, Pakistan", "geo": [24.86, 67.01]}


@pytest.mark.parametrize("scenario", ["wrong_city", "stale", "fresh", "absent", "mismatch", "redirect", "community"])
def test_karachi_station_search(monkeypatch, scenario):
    monkeypatch.setenv("AQICN_API_TOKEN", "fixture")
    far = {"name": "Karachi", "geo": [23.041137, 72.456691]}
    calls = []

    def get(url, params, **kwargs):
        calls.append(url)
        if "/map/bounds/" in url:
            hits = [{"uid": 13747, "lat": 23.04, "lon": 72.46, "station": {"name": "Karachi"}},
                    {"uid": -7, "lat": 24.94, "lon": 67.11, "station": {"name": "University of Karachi"}}]
            return SimpleNamespace(status_code=200, json=lambda: {
                "status": "ok", "data": hits if scenario == "community" else hits[:1]})
        if "/feed/A7/" in url:
            body = {"idx": -7, "city": {"name": "University of Karachi", "geo": [24.94, 67.11]}, "aqi": 114,
                    "time": {"iso": ISSUE.isoformat()}}
            return SimpleNamespace(status_code=200, json=lambda: {"status": "ok", "data": body})
        if "/search/" in url:
            assert params["keyword"] == "Karachi"
            hits = [{"uid": 13747, "station": far}, {"uid": 4, "station": LOCAL}]
            if scenario == "fresh":
                hits.append({"uid": 5, "station": LOCAL})
            if scenario == "wrong_city":
                hits = hits[:1]
            return SimpleNamespace(status_code=200, json=lambda: {
                "status": "ok", "data": [] if scenario == "absent" else hits})
        geo = "/geo:" in url
        assert geo or "/@4/" in url or "/@5/" in url
        uid = 13747 if geo else (4 if "/@4/" in url else 5)
        age = 7201 if uid == 4 and scenario in ("fresh", "stale", "community") else 60
        body = {"idx": 99 if scenario == "mismatch" and not geo else uid,
                "city": far if geo or scenario == "redirect" else LOCAL, "aqi": 70,
                "time": {"iso": (ISSUE - timedelta(seconds=age)).isoformat()}}
        return SimpleNamespace(status_code=200, json=lambda: {"status": "ok", "data": body})

    session = SimpleNamespace(get=get)
    info = {}
    if scenario == "fresh":
        row = aqicn(session, ISSUE, diagnostics=info)
        assert row["station_id"] == 5 and info["station_coordinates"] == LOCAL["geo"]
        assert info["rejected"][1]["error"] == "aqicn_stale"
    elif scenario == "community":
        row = aqicn(session, ISSUE, diagnostics=info)
        assert row["station_id"] == -7 and row["us_aqi"] == 114
        assert sum("/@4/" in url for url in calls) == 1
    else:
        reason = {"stale": "aqicn_stale", "mismatch": "aqicn_station_mismatch",
                  "absent": "aqicn_station_unavailable"}.get(scenario, "aqicn_no_verified_karachi_station")
        with pytest.raises(ProviderUnavailable, match=reason):
            aqicn(session, ISSUE, diagnostics=info)
    assert info["rejected"][0]["distance_km"] > 500
    assert all("@13747" not in url for url in calls)


def test_provider_read_timeout_is_tried_once_more(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture")
    monkeypatch.setattr("aetherix_weather.current_providers.sleep", lambda _: None)
    replies = [requests.ReadTimeout(), SimpleNamespace(
        status_code=200, json=lambda: {"dt": int(ISSUE.timestamp()), "main": {"temp": 28}})]

    def get(*_args, **_kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert openweather(SimpleNamespace(get=get), ISSUE)["temperature_c"] == 28
    replies[:] = [requests.ReadTimeout(), requests.ReadTimeout()]
    with pytest.raises(ProviderUnavailable, match="openweather_network_error"):
        openweather(SimpleNamespace(get=get), ISSUE)


def test_unverified_cached_station_cannot_override_modeled_air():
    rows = [("air", observation("aqicn", station_id=13747, us_aqi=99)),
            ("air", observation("open_meteo_modeled", us_aqi=72))]
    latest = fuse(rows, ISSUE - timedelta(hours=48), ISSUE, True)[-1]
    assert latest["us_aqi"] == 72 and latest["field_sources"]["us_aqi"] == "open_meteo_modeled"


def test_provider_missing_fields_offset_and_future(monkeypatch):
    monkeypatch.setenv("AQICN_API_TOKEN", "fixture")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture")
    data = {"dt": ISSUE.timestamp()}
    session = SimpleNamespace(get=lambda *_a, **_k: SimpleNamespace(status_code=200, json=lambda: data))
    with pytest.raises(ProviderUnavailable, match="no_valid_fields"):
        openweather(session, ISSUE)
    clock = {"s": "2026-10-01 16:45:00", "tz": "+05:00"}
    data = {"status": "ok", "data": {"time": clock, "aqi": "87", "idx": 2, "city": LOCAL}}
    row = aqicn(session, ISSUE)
    assert row["timestamp_utc"] == "2026-10-01T11:00:00+00:00"
    clock["iso"] = "2026-10-01T17:01:00+05:00"
    with pytest.raises(ProviderUnavailable, match="aqicn_future"):
        aqicn(session, ISSUE)
    clock.clear()
    with pytest.raises(ProviderUnavailable, match="invalid_timestamp"):
        aqicn(session, ISSUE)


@pytest.mark.parametrize("seconds,error", [(0, None), (7200, None), (7201, "stale"), (-1, "future")])
def test_provider_utc_age_and_station_diagnostics(monkeypatch, seconds, error):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture")
    monkeypatch.setenv("AQICN_API_TOKEN", "fixture")
    stamp = ISSUE.to_pydatetime() - timedelta(seconds=seconds)
    pkt = timezone(timedelta(hours=5))
    weather = {"dt": int(stamp.timestamp()), "timezone": 18000, "main": {"temp": 27}}
    air = {"status": "ok", "data": {"idx": 123, "city": LOCAL,
           "aqi": 74, "time": {"iso": stamp.astimezone(pkt).isoformat()}}}
    session = SimpleNamespace(get=lambda url, **kw: SimpleNamespace(
        status_code=200, headers={"Date": "Thu, 01 Oct 2026 11:59:59 GMT"},
        json=lambda: weather if "openweathermap" in url else air))
    for provider in (openweather, aqicn):
        info = {}
        now = ISSUE.to_pydatetime().astimezone(pkt)
        if error:
            with pytest.raises(ProviderUnavailable, match=f"^{provider.__name__}_{error}$"):
                provider(session, now, diagnostics=info)
            if provider is aqicn:
                info = info["rejected"][0]
        else:
            row = provider(session, now, diagnostics=info)
            assert row["source_timestamp"] == stamp.isoformat()
            assert row["ingested_at_utc"] == ISSUE.isoformat()
        assert info["age_seconds"] == seconds
        assert info["local_minus_http_seconds"] == 1
        if provider is aqicn:
            assert info["station_id"] == 123 and info["station_coordinates"] == [24.86, 67.01]


def test_live_response_uses_receipt_clock_and_preserves_modeled_provenance(monkeypatch):
    from aetherix_weather.current_pipeline import collect
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture")
    monkeypatch.setenv("AQICN_API_TOKEN", "fixture")
    received = ISSUE.to_pydatetime() + timedelta(seconds=3)
    monkeypatch.setattr("aetherix_weather.current_providers.datetime",
                        type("Clock", (datetime,), {"now": staticmethod(lambda tz: received)}))
    weather = {"dt": int(ISSUE.timestamp()) + 2, "main": {"temp": 28}}
    air = {"status": "ok", "data": {"idx": 3, "city": LOCAL, "aqi": 90, "time": {"iso": "2026-10-01T09:00:00Z"}}}
    session = SimpleNamespace(get=lambda url, **kw: SimpleNamespace(
        status_code=200, json=lambda: weather if "openweathermap" in url else air))
    monkeypatch.setattr("aetherix_weather.current_pipeline.modeled_hours",
                        lambda *args: [observation("open_meteo_modeled", us_aqi=81, uv_index=4)])
    rows, failures = collect(session, ISSUE, True)
    assert failures == {"air": "aqicn_stale"}
    latest = fuse(rows, ISSUE - timedelta(hours=48), ISSUE, True)[-1]
    assert latest["field_sources"] == {"temperature_c": "openweather", "us_aqi": "open_meteo_modeled",
                                       "uv_index": "open_meteo_modeled"}


def test_station_reading_stays_out_of_forecast_inputs_and_uploads(monkeypatch, tmp_path):
    from aetherix_weather import current_pipeline
    from scripts import run_pipeline

    station = observation("aqicn", station_id=-7, us_aqi=114, station_coordinates=[24.94, 67.11])
    monkeypatch.setattr(current_pipeline, "openweather", lambda _: observation("openweather", temperature_c=28))
    monkeypatch.setattr(current_pipeline, "aqicn", lambda _: station)
    monkeypatch.setattr(current_pipeline, "modeled_hours",
                        lambda *args: [observation("open_meteo_modeled", us_aqi=83)])
    rows, failures = current_pipeline.collect(None, ISSUE, True)
    raw = persist_raw(tmp_path / "runs.sqlite3", rows, ISSUE.isoformat(), ISSUE.isoformat())
    features = fuse(raw, ISSUE - timedelta(hours=48), ISSUE, True)
    assert failures == {} and features[-1]["us_aqi"] == 83
    assert features[-1]["field_sources"]["us_aqi"] == "open_meteo_modeled"
    assert run_pipeline.station_check(raw, features) == {
        "station_id": -7, "observed_utc": ISSUE.isoformat(), "us_aqi": 114, "modeled_us_aqi": 83}

    saved = {}
    state = {"request_id": "r", "issue_utc": ISSUE.isoformat(), "predictions": [], "statuses": {"forecast": "ok"}}
    monkeypatch.setattr(run_pipeline, "run_hourly", lambda *a, **k: (raw, features, state, failures))
    monkeypatch.setattr(run_pipeline, "complete_forecast", lambda *a: True)
    monkeypatch.setattr(run_pipeline, "write_json_atomic", lambda *a: None)
    monkeypatch.setattr(run_pipeline, "export_records", lambda raw, *a: saved.update(raw=raw))
    monkeypatch.setattr("sys.argv", ["run_pipeline", "hourly", "--queue-only", "--out", str(tmp_path)])
    assert run_pipeline.main() == 0
    assert {row["source"] for _, row in saved["raw"]} == {"openweather", "open_meteo_modeled"}


def test_hourly_grid_rejects_duplicates_stale_and_misaligned_values():
    from scripts.run_pipeline import complete_forecast
    from aetherix_weather.agent_forecast import UNITS
    rows = [prediction(metric, hour, ISSUE, 0., {}) for metric in UNITS for hour in range(1, 25)]
    state = {"issue_utc": ISSUE.isoformat(), "predictions": rows}
    assert len(rows) == 192 and complete_forecast(state, ISSUE)
    assert not complete_forecast(state, ISSUE + timedelta(hours=1))
    for bad in [rows[0], rows[-1] | {"valid_at_utc": ISSUE.isoformat()},
                rows[-1] | {"value": float("nan")}, rows[-1] | {"unit": "wrong"}]:
        assert not complete_forecast(state | {"predictions": rows[:-1] + [bad]})


def test_modeled_missing_uv_and_wrong_units_preserve_valid_fields(monkeypatch):
    times = [(ISSUE - timedelta(hours=i)).isoformat() for i in reversed(range(72))]
    payload = {"timezone": "GMT", "hourly_units": {"temperature_2m": "°F", "precipitation": "mm"},
               "hourly": {"time": times, "temperature_2m": [80] * 72, "precipitation": [0] * 72}}
    monkeypatch.setattr("aetherix_weather.current_pipeline.request_json", lambda *_a, **_k: payload)
    from aetherix_weather.current_pipeline import WEATHER
    row = modeled_hours(None, ISSUE, "fixture", WEATHER)[-1]
    assert row["source"] == "open_meteo_modeled" and row["precipitation_mm"] == 0
    assert "temperature_c" not in row and "uv_index" not in row


def observation(source, stamp=ISSUE, **fields):
    return {"source": source, "timestamp_utc": stamp.isoformat(), "source_timestamp": stamp.isoformat(),
            "ingested_at_utc": ISSUE.isoformat(), **fields}


def test_provider_units_station_age_and_redaction(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "key-for-unit-test")
    monkeypatch.setenv("AQICN_API_TOKEN", "token-for-unit-test")
    t = ISSUE.to_pydatetime()
    weather = {"dt": int(t.timestamp()), "main": {"temp": 31, "humidity": 80}, "wind": {"speed": 5}}
    station = {"status": "ok", "data": {"time": {"iso": t.isoformat()}, "aqi": 105, "idx": 102, "city": LOCAL,
                                       "iaqi": {"pm25": {"v": 62}}}}
    session = SimpleNamespace(get=lambda url, **_: SimpleNamespace(
        status_code=200, json=lambda: weather if "openweathermap" in url else station
    ))
    assert openweather(session, t)["wind_speed_kmh"] == 18
    assert openweather(session, t)["precipitation_mm"] is None
    item = aqicn(session, t)
    assert item["us_aqi"] == 105 and "pm2_5_ug_m3" not in item
    with pytest.raises(ProviderUnavailable, match="aqicn_stale"):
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
    air = observation("aqicn", us_aqi=145, station_id=2, station_coordinates=LOCAL["geo"])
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
    narrative = "Karachi stays at 30.0 °C through the coming 24 hours, and no alert thresholds are reached in the forecast."
    state = run_workflow(tmp_path, store, current=True, source=source, provider=lambda _: narrative)
    assert len(store.replay(state["request_id"])) == 4
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM forecast_ledger").fetchone()[0] == 24
    assert state["llm_audit"]["response"] == narrative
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
