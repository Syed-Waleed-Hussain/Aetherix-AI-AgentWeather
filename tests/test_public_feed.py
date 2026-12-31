"""Public feed sanitization, client validation, freshness labels and publishing contract."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

from aetherix_weather.agent_drift import drift_result
from aetherix_weather.agent_forecast import UNITS, prediction
from aetherix_weather.agent_workflow import DecisionStore, run_workflow
from dashboard.data import current_status, data_status
from dashboard.live_feed import FEED_URL, data_facts, load_feed, valid_feed
from scripts.public_feed import build_feed

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ISSUE = pd.Timestamp.now(tz="UTC").floor("h")


def ledger(tmp_path, air="open_meteo_modeled", hours=24):
    stamp = ISSUE.isoformat()
    result = {
        "issue_utc": stamp, "coverage_gaps": [], "forecast_fallbacks": [],
        "weather_aqi_inputs": {"temperature_c": 20.0},
        "predictions": [prediction(m, h, ISSUE, 1., {"name": "fixture", "private_path": "C:/secret"})
                        for m in UNITS for h in range(1, hours + 1)],
        "model_provenance": {"mode": "current_modeled_inputs",
                             "sources": {"temperature_c": "openweather", "us_aqi": air},
                             "field_lineage": {"temperature_c": {"source": "openweather", "source_timestamp": stamp}}},
    }
    source = SimpleNamespace(forecast=lambda *_: result, monitor=lambda _: drift_result([], [], stamp))
    path = tmp_path / "ledger.sqlite3"
    run_workflow(tmp_path, DecisionStore(path), current=True, source=source)
    return path


def test_feed_is_complete_allowlisted_and_keeps_real_timestamps(tmp_path):
    feed = build_feed(ledger(tmp_path))
    assert valid_feed(feed) and len(feed["run"]["predictions"]) == 192
    assert pd.Timestamp(feed["run"]["issue_utc"]) == ISSUE == pd.Timestamp(feed["latest_data_utc"])
    assert len(feed["run"]["decisions"]) == 4 and feed["history"][0]["request_id"] == feed["run"]["request_id"]
    assert "private_path" not in json.dumps(feed)


def test_feed_refuses_station_data_incomplete_runs_and_credentials(tmp_path, monkeypatch):
    with pytest.raises(PermissionError, match="AQICN"):
        build_feed(ledger(tmp_path / "a", air="aqicn"))
    with pytest.raises(ValueError, match="complete"):
        build_feed(ledger(tmp_path / "b", hours=23))
    monkeypatch.setenv("GROQ_API_KEY", "openweathermap.org")
    with pytest.raises(PermissionError, match="credential"):
        build_feed(ledger(tmp_path / "c"))


def test_client_rejects_tampered_or_unavailable_feeds(tmp_path, monkeypatch):
    feed = build_feed(ledger(tmp_path))

    def broken(change):
        copy = deepcopy(feed)
        change(copy)
        return copy

    for change in (
        lambda f: f["run"]["predictions"].pop(),
        lambda f: f["run"]["predictions"][0].update(valid_at_utc=ISSUE.isoformat()),
        lambda f: f["run"]["predictions"][0].update(value=None),
        lambda f: f["run"].update(mode="synthetic"),
        lambda f: f.update(published_at_utc=(ISSUE + timedelta(hours=9)).isoformat()),
        lambda f: f.update(schema_version=2),
        lambda f: f.pop("latest_data_utc"),
    ):
        assert not valid_feed(broken(change))
    assert not valid_feed([]) and not valid_feed({})

    # Relabelling an old forecast as new breaks the valid-time grid.
    assert not valid_feed(broken(lambda f: f["run"].update(issue_utc=(ISSUE - timedelta(hours=1)).isoformat())))

    monkeypatch.setenv("AETHERIX_FEED_URL", FEED_URL)
    body = json.dumps(feed).encode()
    assert load_feed(lambda *_a, **_k: SimpleNamespace(status_code=200, content=body)) == feed
    assert load_feed(lambda *_a, **_k: SimpleNamespace(status_code=404, content=b"")) == {}
    assert load_feed(lambda *_a, **_k: SimpleNamespace(status_code=200, content=b"<html>")) == {}

    def offline(*_a, **_k):
        raise requests.ConnectionError

    assert load_feed(offline) == {}
    monkeypatch.setenv("AETHERIX_FEED_URL", "off")
    assert load_feed(lambda *_a, **_k: pytest.fail("Network used")) == {}


@pytest.mark.parametrize("hours,status,label", [
    (0, "modeled_inputs", "Fresh"), (1.9, "modeled_inputs", "Fresh"), (2.1, "stale_current", "Stale"),
    (23.9, "stale_current", "Stale"), (24.1, "archived_current", "Expired"), (-1, "archived_current", "Expired"),
])
def test_freshness_depends_on_issue_age(hours, status, label):
    issue = datetime.now(timezone.utc) - timedelta(hours=hours)
    state = {"mode": "current", "issue_utc": issue.isoformat(), "predictions": [1], "completed_at_utc": None,
             "model_provenance": {"mode": "current_modeled_inputs",
                                  "sources": {"temperature_c": "openweather", "us_aqi": "open_meteo_modeled"}}}
    assert current_status(state) == status
    facts = data_facts(state, {"any": 1})
    assert facts["Freshness"].startswith(label) and facts["Modeled inputs"] == "Air quality"
    assert ("Live" in facts["Data mode"]) == (status != "archived_current")
    assert data_status(state).startswith({"Fresh": "CURRENT", "Stale": "STALE", "Expired": "HISTORICAL"}[label])


def test_bundled_archive_is_labelled_historical():
    facts = data_facts(json.loads((ROOT / "dashboard/demo_snapshot.json").read_text(encoding="utf-8")))
    assert facts["Data mode"] == "Historical demonstration" and facts["Freshness"].startswith("Expired")


def test_streamlit_renders_a_live_feed(tmp_path, monkeypatch):
    import asyncio

    testing = pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import local_script_runner

    monkeypatch.setattr(local_script_runner, "asyncio", SimpleNamespace(new_event_loop=asyncio.BaseEventLoop))
    monkeypatch.setenv("AETHERIX_MODE", "snapshot")
    monkeypatch.delenv("AETHERIX_SNAPSHOT_PATH", raising=False)
    feed = build_feed(ledger(tmp_path))
    monkeypatch.setattr("dashboard.live_feed.load_feed", lambda: feed)
    import streamlit as st
    st.cache_data.clear()
    app = testing.AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert not app.exception
    assert any("CURRENT" in item.value for item in app.markdown)
    assert any("Live pipeline forecast" in item.value for item in app.caption)
    for page in app.sidebar.radio[0].options[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
        if page == "Model Performance":
            assert len(app.dataframe[0].value) == 2
    st.cache_data.clear()


def test_publishing_workflow_is_gated_free_and_append_only():
    path = ROOT / ".github/workflows/public-feed.yml"
    text = path.read_text(encoding="utf-8")
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    job = workflow["jobs"]["publish"]
    assert "vars.AETHERIX_ENABLE_PUBLIC_FEED == '1'" in job["if"] and "refs/heads/main" in job["if"]
    assert job["runs-on"] == "ubuntu-latest" and workflow["permissions"] == {"contents": "read"}
    assert "--force" not in text and "HOPSWORKS" not in text and "AQICN_API_TOKEN" not in text
    assert "git push --quiet origin live-data" in text
    assert "\"$GITHUB_EVENT_NAME\" == schedule && \"$published\"" in text  # Manual runs never skip.
    assert "scripts.managed_state install" in text and "deploymentEnabled" in text
    vercel = json.loads((ROOT / "frontend/vercel.json").read_text(encoding="utf-8"))
    assert vercel["git"]["deploymentEnabled"]["live-data"] is False
