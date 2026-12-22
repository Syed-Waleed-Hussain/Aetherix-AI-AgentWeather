"""Offline production-path checks. No remote writes, external messages or full training."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import shutil
import sqlite3

import pandas as pd
import pytest

from aetherix_weather.agent_forecast import UNITS
from aetherix_weather.agent_workflow import DecisionStore
from aetherix_weather.cloud_events import verified
from aetherix_weather.current_pipeline import persist_raw, persist_features
from aetherix_weather.quota import reserve
from scripts import managed_state, notify_drift
from scripts.train_feature_store import candidate


@pytest.fixture
def budget(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIX_BUDGET_FILE", str(tmp_path / "budget.json"))
    monkeypatch.setenv("AETHERIX_FREE_QUOTA_DATE", datetime.now(timezone.utc).date().isoformat())
    monkeypatch.setenv("AETHERIX_FREE_BYTES", "1000000")
    monkeypatch.setenv("AETHERIX_FREE_JOBS", "3")


def test_daily_quota_fails_closed(budget, monkeypatch):
    reserve(200000, 2)
    with pytest.raises(PermissionError):
        reserve(60000, 1)
    with pytest.raises(PermissionError):
        reserve(1, 2)
    monkeypatch.setenv("AETHERIX_FREE_QUOTA_DATE", "2020-01-01")
    with pytest.raises(PermissionError):
        reserve(0, 1)


def test_checkpoint_roundtrip_and_corruption(tmp_path, monkeypatch, budget):
    root, remote = tmp_path / "first", tmp_path / "remote"
    remote.mkdir()
    for name in managed_state.BASE:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    digest = managed_state.package(root, remote / "baseline.zip")
    monkeypatch.setenv("AETHERIX_BASELINE_SHA256", digest)
    api = SimpleNamespace(
        list=lambda _: [p.name for p in remote.iterdir()],
        download=lambda name, dest: shutil.copy(remote / Path(name).name, dest),
        upload=lambda name, dest, overwrite: shutil.copy(name, remote),
    )
    db = root / "outputs/agents/decisions.sqlite3"
    DecisionStore(db)
    now = datetime.now(timezone.utc).isoformat()
    persist_raw(db, [], now, now)
    persist_features(db, {"timestamp_utc": now, "feature_generated_at_utc": now})
    pending = root / "outputs/pipeline/outbox/pending.json"
    pending.parent.mkdir(parents=True)
    pending.write_text("{}")
    key = "a" * 32
    for index in range(3):
        (tmp_path / str(index)).mkdir()
    managed_state.save(api, root, tmp_path / "0", 1, key)
    target = tmp_path / "second"
    assert managed_state.restore(api, target, tmp_path / "1", key) == 1
    assert (target / pending.relative_to(root)).read_text() == "{}"
    with sqlite3.connect(target / db.relative_to(root)) as connection:
        assert connection.execute("SELECT count(*) FROM processed_features").fetchone() == (1,)
    (remote / "state1.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verification"):
        managed_state.restore(api, tmp_path / "third", tmp_path / "2", key)


def test_readback_matches_timestamp_content_and_unique_identity():
    data = pd.DataFrame([{"event_id": "one", "event_timestamp": pd.Timestamp("2026-12-22", tz="UTC"),
                          "record_json": "{}"}])
    assert verified(data, data)
    assert not verified(data, pd.concat([data, data]))
    assert not verified(data, data.assign(record_json="different"))
    assert not verified(data, data.assign(event_timestamp=pd.Timestamp("2026-12-21")))


def test_notification_is_opt_in_and_counts_only(monkeypatch):
    sent = []
    def post(url, **kwargs):
        sent.append(kwargs["json"])
        return SimpleNamespace(status_code=200, text="ok")
    monkeypatch.setattr(notify_drift.requests, "post", post)
    state = {"mode": "current", "drift": {"affected_models": ["sensitive"]}}
    notify_drift.notify(state, "")
    assert not sent
    notify_drift.notify(state, "https://hooks.slack.com/services/test", True)
    assert len(sent) == 1 and "sensitive" not in str(sent)


@pytest.mark.parametrize("metric", UNITS)
def test_bounded_refresh_metric_contract(metric):
    times = pd.date_range("2026-01-01", periods=180, freq="h", tz="UTC")
    column = "precipitation_mm" if metric == "rain_occurred" else metric
    rows = [{"timestamp_utc": stamp.isoformat(), column: i % 2,
             "field_sources": {column: "aqicn" if metric == "us_aqi" else "openweather"},
             "field_lineage": {column: {"station_id": 123}}} for i, stamp in enumerate(times)]
    source = SimpleNamespace(selections={(metric, 2): {"feature_columns": [column]}},
                             frame=pd.DataFrame({"_timestamp_utc": [times[0]]}),
                             dataset_hash="local", _forecast_value=lambda *_: 0.0)
    report, model = candidate(source, rows, {}, metric, 2)
    score = {"rain_occurred": "brier_score", "wind_direction_degrees": "circular_mae_degrees"}.get(metric, "mae")
    assert report["selection_metric"] == score
    assert model is not None and report["validation_score"] < report["incumbent_metrics"][score]
    for row in rows:
        row["field_sources"][column] = "open_meteo_modeled"
    assert candidate(source, rows, {}, metric, 2)[1] is None



def test_event_group_retry_preserves_all_six_groups(budget, monkeypatch):
    import sys
    from aetherix_weather import cloud_events as events

    class Group:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.frame = pd.DataFrame()

        def __getitem__(self, key):
            return self.frame[key]

        def insert(self, frame, **kwargs):
            assert kwargs["operation"] == "upsert" and not kwargs["overwrite"]
            self.frame = pd.concat([self.frame, frame]).drop_duplicates("event_id")

        def filter(self, expression):
            return SimpleNamespace(read=lambda **_: self.frame[expression])

    groups = {}

    def group(**kwargs):
        return groups.setdefault(kwargs["name"], Group(**kwargs))

    fs = SimpleNamespace(get_or_create_feature_group=group)
    monkeypatch.setattr(events, "_connect_to_project", lambda: SimpleNamespace(get_feature_store=lambda: fs))
    monkeypatch.setitem(sys.modules, "hsfs.feature", SimpleNamespace(Feature=SimpleNamespace))
    monkeypatch.setenv("AETHERIX_FREE_JOBS", "12")
    batch = {key: [events.event(key, "2026-12-22T00:00:00Z", {"key": key})] for key in events.GROUPS}
    for _ in range(2):
        events.persist(batch, authorized=True)
    assert len(groups) == 6 and all(len(group.frame) == 1 for group in groups.values())
