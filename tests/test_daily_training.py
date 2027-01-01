"""Daily training: no leakage, fair replacement, safe activation and a cost guard that fails closed."""

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from aetherix_weather import quota, training_hours
from aetherix_weather.agent_forecast import LocalForecastSource
from scripts import hopsworks_training, train_daily, train_openweather_air

ROOT = Path(__file__).resolve().parents[1]
FREE = {"yarnUsedQuotaInSecs": 0, "yarnQuotaInSecs": 100, "hdfsQuota": -1, "featurestoreQuota": -1}


def hours(count, start="2026-01-01T00:00:00+00:00"):
    stamps = pd.date_range(start, periods=count, freq="h")
    data = {"timestamp_utc": [stamp.isoformat() for stamp in stamps]}
    for column in (*training_hours.WEATHER, *training_hours.AIR):
        data[column] = 20 + np.sin(np.arange(count) / 7)
    return pd.DataFrame(data | {"weather_source": "w", "air_quality_source": "a"})[list(training_hours.COLUMNS)]


def test_windows_never_share_targets_and_keep_the_last_two_weeks_for_the_decision():
    for horizon in (1, 24):
        train, choose, decide = train_daily.windows(5000, horizon)
        assert train[-1] + horizon < choose[0] and choose[-1] + horizon < decide[0]
        assert decide[-1] + horizon == 4999 and decide[0] == 5000 - 336
    with pytest.raises(ValueError):
        train_daily.windows(1000, 1)


def scope(incumbent_error):
    count = 4000
    rng = np.random.default_rng(1)
    signal = rng.normal(size=count).cumsum() / 20
    X = pd.DataFrame({"next": np.roll(signal, -1), "noise": rng.normal(size=count), "temperature_c": signal})
    current = SimpleNamespace(predict=lambda rows: rows["next"].to_numpy() + incumbent_error)
    return train_daily.evaluate_scope("temperature_c", 1, X, signal, current)


def test_model_is_replaced_only_when_it_beats_the_live_one_on_unseen_hours():
    report, estimator = scope(incumbent_error=5.0)
    assert report["status"] == "replaced" and estimator is not None
    assert report["validation_score"] < report["incumbent_score"]
    report, estimator = scope(incumbent_error=0.0)
    assert report["status"] == "kept_current_model" and estimator is None


def test_dry_weeks_cannot_replace_a_rain_model():
    X = pd.DataFrame({"a": np.zeros(4000)})
    few = np.zeros(4000)
    few[::60] = 1  # About five rainy hours in each two-week window.
    for rain in (np.zeros(4000), few):
        report, estimator = train_daily.evaluate_scope("rain_occurred", 1, X, rain, None)
        assert report["status"] == "insufficient_wet_and_dry_hours" and estimator is None


def test_recent_hours_continue_the_history_and_stop_at_the_first_incomplete_hour():
    base = hours(48, "2026-01-01T19:00:00+00:00")
    new = hours(48, "2026-01-03T19:00:00+00:00")
    records = [{"timestamp_utc": r["timestamp_utc"], "source": "w", **{c: r[c] for c in training_hours.WEATHER}}
               for r in new.to_dict("records")]
    records[30]["temperature_c"] = None
    air = [{"timestamp_utc": r["timestamp_utc"], "source": "a", **{c: r[c] for c in training_hours.AIR}}
           for r in new.to_dict("records")]
    asked = []

    def client(rows):
        return SimpleNamespace(fetch=lambda start, end: asked.append((start, end)) or SimpleNamespace(records=rows))

    result = training_hours.append_recent(base, date(2026, 1, 11), client(records), client(air))
    assert asked[0] == (date(2026, 1, 4), date(2026, 1, 5))
    assert len(result) == 48 + 30
    unchanged = training_hours.append_recent(base, date(2026, 1, 5), client(records), client(air))
    assert unchanged is base
    with pytest.raises(ValueError, match="consecutive"):
        training_hours.validate_hours(base.drop(index=5))


def test_activated_model_is_loaded_by_the_live_forecast(tmp_path):
    columns = ["next", "noise", "temperature_c"]
    report, estimator = scope(incumbent_error=5.0)
    source = LocalForecastSource(tmp_path)
    source.__dict__["dataset_hash"] = "fixture"
    source.__dict__["selections"] = {("temperature_c", 1): {"feature_columns": columns}}
    train_daily.activate(source, report, estimator, columns, "2026-01-01T00:00:00+00:00", "rows")
    loaded, receipt = source.refresh_for("temperature_c", 1)
    assert list(loaded.feature_names_in_) == columns and receipt["registry_version"] is None
    artifact = source.scope_path("temperature_c", 1) / receipt["artifact"]
    artifact.write_bytes(b"changed")
    source.refreshes.clear()
    with pytest.raises(ValueError, match="SHA-256"):
        source.refresh_for("temperature_c", 1)


def test_drift_training_only_covers_the_models_that_drifted(tmp_path):
    path = tmp_path / "latest.json"
    path.write_text(json.dumps({"run": {"drift": {"affected_models": [
        {"metric": "us_aqi", "horizon": 3, "model": "ridge"}]}}}))
    assert train_daily.drift_scopes(path) == [("us_aqi", 3)]


def test_automatic_guard_checks_the_plan_live_and_keeps_daily_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIX_BUDGET_FILE", str(tmp_path / "budget.json"))
    monkeypatch.setenv("AETHERIX_QUOTA_MODE", "auto")
    monkeypatch.setattr(quota, "live_project", lambda: ("NOLIMIT", FREE))
    quota.reserve(1000, 1)
    with pytest.raises(PermissionError, match="allowance"):
        quota.reserve(quota.AUTO_BYTES, 1)
    with pytest.raises(PermissionError, match="allowance"):
        quota.reserve(0, quota.AUTO_JOBS)
    for plan, change in (("PREPAID", {}), ("NOLIMIT", {"yarnUsedQuotaInSecs": 95}), ("NOLIMIT", {"hdfsQuota": 10})):
        monkeypatch.setattr(quota, "live_project", lambda: (plan, FREE | change))
        with pytest.raises(PermissionError):
            quota.reserve(0, 1)
    assert json.loads((tmp_path / "budget.json").read_text())["jobs"] == 1


def test_feature_store_comparison_rejects_changed_or_missing_hours():
    columns = {"temperature_c": "double", "weather_source": "string"}
    base = hours(10)
    assert hopsworks_training.same(base, base.copy(), columns)
    changed = base.copy()
    changed.loc[3, "temperature_c"] += 0.1
    assert not hopsworks_training.same(base, changed, columns)
    assert not hopsworks_training.same(base, base.iloc[:-1], columns)


def test_openweather_history_drops_negative_readings_and_uses_only_past_values(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture")
    entries = [{"dt": 1767225600 + 3600 * i, "components": {"pm2_5": -9999 if i == 2 else float(i)}}
               for i in range(60)]
    monkeypatch.setattr(train_openweather_air, "_fetch", lambda *_: {"list": entries})
    stamp = pd.Timestamp("2026-01-01", tz="UTC")
    history = train_openweather_air.fetch_history(None, stamp, stamp)
    assert np.isnan(history["pm2_5"][2])
    X, pm = train_openweather_air.inputs(history)
    assert X["pm2_5_lag_24h"].iloc[50] == pm.iloc[26]


def test_training_workflow_needs_no_hopsworks_key_and_hands_models_to_the_feed():
    text = (ROOT / ".github/workflows/train-models.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert "HOPSWORKS" not in text and "schedule" in workflow[True]
    assert workflow["jobs"]["train"]["permissions"] == {"contents": "write", "issues": "write"}
    feed = (ROOT / ".github/workflows/public-feed.yml").read_text(encoding="utf-8")
    assert "path: outputs/model_refresh" in text and "path: outputs/model_refresh" in feed
    assert "gh workflow run train-models.yml" in feed


def test_local_hopsworks_job_runs_one_at_a_time_and_a_failure_blocks_only_its_dependents(tmp_path, monkeypatch):
    from scripts import hopsworks_job
    monkeypatch.setattr(hopsworks_job, "ROOT", tmp_path)
    calls, failing = [], {"data"}

    def run(command, env, timeout, **_):
        assert env["AETHERIX_QUOTA_MODE"] == "auto" and timeout == hopsworks_job.STEP_SECONDS
        calls.append(command[3] if len(command) > 3 else command[2])
        return SimpleNamespace(returncode=int(calls[-1] in failing))

    monkeypatch.setattr(hopsworks_job.subprocess, "run", run)
    assert hopsworks_job.main(["daily"]) == 1
    # Training needs fresh hours. PM2.5 and the registry do not.
    assert calls == ["data", "scripts.train_openweather_air", "air", "models"]
    calls.clear()
    failing.clear()
    held = hopsworks_job.lock(tmp_path / "outputs/hopsworks-job.lock")
    assert hopsworks_job.main(["hourly"]) == 0 and not calls
    monkeypatch.setattr(hopsworks_job.time, "sleep", lambda _: held.close())
    assert hopsworks_job.main(["daily"]) == 0 and held.closed and len(calls) == 5
    assert "Nothing was started" in (tmp_path / hopsworks_job.LOG).read_text(encoding="utf-8")


def test_stalled_step_is_stopped_and_waiting_uploads_still_run(tmp_path, monkeypatch, capsys):
    from scripts import hopsworks_job
    monkeypatch.setattr(hopsworks_job, "ROOT", tmp_path)
    calls = []

    def run(command, **_):
        calls.append(command[3] if command[2].endswith("run_pipeline") else command[2])
        if calls[-1] == "hourly":
            raise hopsworks_job.subprocess.TimeoutExpired("x", 1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(hopsworks_job.subprocess, "run", run)
    assert hopsworks_job.main(["hourly"]) == hopsworks_job.TIMED_OUT
    assert calls == ["hourly", "scripts.feed_catchup", "sync"]
    log = tmp_path / hopsworks_job.LOG
    log.write_text("2026-12-31 20:21:00 hourly finished with exit code 0\n"
                   "2027-01-01 11:22:31 hourly finished with exit code 2\n", encoding="utf-8")
    capsys.readouterr()
    assert hopsworks_job.main(["status"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["failed"] == 1 and len(shown["gaps_without_a_run"]) == 1


def test_revised_and_new_hours_are_found():
    columns = {"pm2_5": "double", "note": "string"}
    stored = pd.DataFrame({"timestamp_utc": ["a", "b", "c"], "pm2_5": [1.0, 2.0, np.nan], "note": list("xyz")})
    frame = pd.DataFrame({"timestamp_utc": ["b", "c", "d"], "pm2_5": [2.5, np.nan, 4.0], "note": list("yzw")})
    assert list(hopsworks_training.changed(frame, stored, columns)["timestamp_utc"]) == ["b", "d"]
    assert hopsworks_training.changed(frame, frame, columns).empty


def test_unreadable_table_is_not_treated_as_new(monkeypatch):
    def broken(*_):
        raise ConnectionError

    monkeypatch.setattr(hopsworks_training, "read", broken)
    monkeypatch.setattr(hopsworks_training, "table", lambda *_: None)
    name = "aetherix_training_hours"
    assert hopsworks_training.read_stored(SimpleNamespace(get_feature_groups=lambda _: []), name).empty
    with pytest.raises(ConnectionError):
        hopsworks_training.read_stored(SimpleNamespace(get_feature_groups=lambda _: [SimpleNamespace(version=1)]), name)
    # An older version of the table does not count as the current one.
    store = SimpleNamespace(get_feature_groups=lambda _: [SimpleNamespace(version=1)])
    assert hopsworks_training.read_stored(store, "aetherix_openweather_air").empty


def test_stored_hours_are_never_rewritten(monkeypatch, capsys):
    name, gases = "aetherix_openweather_air", hopsworks_training.GASES
    now = pd.Timestamp.now(tz="UTC").floor("h")
    stamps = [(now - pd.Timedelta(days=d)).isoformat() for d in (20, 10, 1)]
    remote = pd.DataFrame({"timestamp_utc": stamps[:1], **{g: [1.0] for g in gases}})
    sent = []

    def insert(payload, **_):
        sent.append(payload)
        remote.loc[len(remote)] = [payload["event_timestamp"].iloc[0].isoformat(), *payload[list(gases)].iloc[0]]

    monkeypatch.setattr(hopsworks_training, "read_stored", lambda *_: remote.copy())
    monkeypatch.setattr(hopsworks_training, "read", lambda *_: remote.copy())
    monkeypatch.setattr(hopsworks_training, "table", lambda *_: SimpleNamespace(insert=insert))
    monkeypatch.setattr(hopsworks_training, "_quiet_sdk_call", lambda call: call())
    monkeypatch.setattr(hopsworks_training, "reserve", lambda *_: None)
    monkeypatch.setattr(hopsworks_training, "sleep", lambda _: None)
    history = pd.DataFrame({"timestamp_utc": stamps, **{g: [5.0, 2.0, 3.0] for g in gases}})
    monkeypatch.setattr(hopsworks_training.pd, "read_csv", lambda _: history.copy())
    hopsworks_training.sync_air(None)
    hopsworks_training.sync_air(None)
    # Only the settled new hour is sent, once. The revised first hour keeps its stored value.
    assert len(sent) == 1 and list(sent[0]["event_timestamp"].map(pd.Timestamp.isoformat)) == stamps[1:2]
    assert remote["pm2_5"].tolist() == [1.0, 2.0]
    assert "1 stored hours differ" in capsys.readouterr().out


def test_boosting_learns_the_change_and_survives_saving(tmp_path):
    import joblib
    from aetherix_weather.boosting import AnchoredBoosting
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temperature_c": rng.uniform(0, 40, 2000), "other": rng.normal(size=2000)})
    y = X["temperature_c"] + 2 * (X["other"] > 0)
    model = AnchoredBoosting("temperature_c").fit(X, y.mask(X.index < 10))
    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    assert list(loaded.feature_names_in_) == ["temperature_c", "other"]
    assert np.abs(loaded.predict(X) - y).mean() < 0.1
    # The anchor lets it follow a level it never saw.
    assert abs(loaded.predict(pd.DataFrame({"temperature_c": [60.0], "other": [1.0]}))[0] - 62) < 0.5
    assert (AnchoredBoosting().fit(X, np.maximum(X["other"], 0)).predict(X) >= 0).all()
    assert "boosting" in dict(train_daily.candidates("temperature_c"))
    assert "boosting" not in dict(train_daily.candidates("rain_occurred"))


def test_pm25_model_is_kept_unless_a_new_one_is_clearly_better():
    stamps = pd.date_range("2026-01-01", periods=900, freq="h", tz="UTC")
    rng = np.random.default_rng(2)
    history = pd.DataFrame({"timestamp_utc": stamps, **{g: 20 + rng.normal(size=900).cumsum() / 9
                                                        for g in train_openweather_air.GASES}})
    models, first = train_openweather_air.train(history)
    assert all(row["replaced"] for row in first)
    again, second = train_openweather_air.train(history, models)
    assert not any(row["replaced"] for row in second)
    assert all(again[key]["model"] is models[key]["model"] for key in models)


def test_timer_starts_daily_training_only_when_none_is_done():
    import re
    import shutil
    import subprocess
    import time
    timer = yaml.safe_load((ROOT / ".github/workflows/feed-timer.yml").read_text(encoding="utf-8"))
    script = timer["jobs"]["tick"]["steps"][-1]["run"]
    assert "started_by=timer" in script
    if not shutil.which("jq"):
        pytest.skip("jq is not installed.")
    query = re.search(r"jq '(.*?)'\)", script, re.DOTALL)[1]

    def due(*rows):
        runs = [{"status": status, "conclusion": result, "displayTitle": title, "createdAt": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - hours * 3600))} for status, result, title, hours in rows]
        return subprocess.run(["jq", query], input=json.dumps(runs), capture_output=True, text=True,
                              check=True).stdout.strip() == "true"

    daily, drift = "Training (daily, started by timer)", "Training (drift, started by drift_agent)"
    assert due() and due(("completed", "success", daily, 24)) and due(("completed", "success", drift, 5))
    assert due(("completed", "failure", daily, 4))
    assert not due(("completed", "success", daily, 10))
    assert not due(("completed", "failure", daily, 1)) and not due(("in_progress", "", drift, 5))


def test_registration_continues_with_smaller_models_when_one_exceeds_the_daily_limit(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["x", "models", "--confirm-write"])
    monkeypatch.setattr(hopsworks_training, "_connect_to_project",
                        lambda: SimpleNamespace(get_model_registry=lambda: None))
    monkeypatch.setattr(hopsworks_training, "packages", lambda: [("large", [], {}), ("small", [], {})])
    done = []

    def register(_, name, *__):
        if name == "large":
            raise quota.DailyLimit("limit")
        done.append(name)

    monkeypatch.setattr(hopsworks_training, "register", register)
    assert hopsworks_training.main() == 0 and done == ["small"]
    assert "large: waits for the next run" in capsys.readouterr().out


def test_feed_timer_stops_without_its_wait_and_drift_opens_one_issue():
    timer = (ROOT / ".github/workflows/feed-timer.yml").read_text(encoding="utf-8")
    job = yaml.safe_load(timer)["jobs"]["tick"]
    assert job["environment"] == "feed-hourly" and "AETHERIX_ENABLE_PUBLIC_FEED" in job["if"]
    assert timer.index("exit 1") < timer.index("gh workflow run feed-timer.yml")
    feed = (ROOT / ".github/workflows/public-feed.yml").read_text(encoding="utf-8")
    assert "issues: write" in feed and '"$open" == 0' in feed
