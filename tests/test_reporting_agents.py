"""News report grounding, LLM recovery, audience advice and drift-event contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from aetherix_weather import agent_reporting as reporting
from aetherix_weather.agent_drift import _feature_drift, drift_events, drift_result, seasonal_reference
from aetherix_weather.agent_forecast import UNITS, prediction
from aetherix_weather.agent_workflow import DecisionStore, run_workflow

ISSUE = pd.Timestamp("2026-12-31T11:00:00Z")
GOOD = ("Karachi is set for a mild evening, with temperatures easing to 13.0 °C before climbing to 24.0 °C. "
        "No rain is expected and air quality should hold near 95 on the US AQI scale through the period.")


def state(**overrides):
    levels = {"temperature_c": (24, 13), "us_aqi": (95, 90)}
    rows = [prediction(metric, hour, ISSUE, float(levels.get(metric, (0, 0))[hour % 2]), {"name": "fixture"})
            for metric in UNITS for hour in range(1, 25)]
    return {"city": "karachi", "mode": "current", "issue_utc": ISSUE.isoformat(), "horizon": 24,
            "predictions": rows, "alerts": [], "coverage_gaps": [], "model_provenance": {}} | overrides


def reply(status=200, text=GOOD):
    return SimpleNamespace(status_code=status, headers={},
                           json=lambda: {"choices": [{"message": {"content": text}}]})


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-for-test")
    monkeypatch.setenv("GROQ_MODEL", "retired-model")
    monkeypatch.setattr(reporting, "sleep", lambda _: None)


def test_grounded_narrative_is_used_and_facts_are_still_listed():
    report, failure = reporting.build_report(state(), lambda _: GOOD)
    assert failure is None and report["provider"] == "groq_report"
    assert GOOD in report["text"] and "13.00" in report["text"]
    audit = report["llm_audit"]
    assert audit["status"] == "ok" and audit["response"] == GOOD and "13" in audit["prompt"]
    assert audit["called_at_utc"] and audit["latency_ms"] >= 0


@pytest.mark.parametrize("text", [
    GOOD.replace("24.0", "41.0"), GOOD + " A severe storm warning is in force.",
    "Too short.", GOOD + " See https://example.com", GOOD * 20, None,
])
def test_ungrounded_narrative_is_rejected_but_audited(text):
    report, failure = reporting.build_report(state(), lambda _: text)
    assert failure == "groq_ungrounded_response" and report["provider"] == "template_fallback"
    assert "temperature" in report["text"].lower()
    if text and len(text) > 20:
        assert text not in report["text"]
    assert report["llm_audit"]["status"] == "failed" and report["llm_audit"]["response"] is None
    assert report["llm_audit"]["rejected_response"] == (text or "")[:2000]


def test_retired_model_falls_back_to_a_supported_one_and_logs_each_attempt(groq, monkeypatch):
    models = []

    def post(_url, json, **_):
        models.append(json["model"])
        return reply(404) if json["model"] == "retired-model" else reply()

    monkeypatch.setattr(requests, "post", post)
    report, failure = reporting.build_report(state(), reporting.groq_news_report)
    assert failure is None and models == ["retired-model", reporting.DEFAULT_GROQ_MODEL]
    attempts = report["llm_audit"]["attempts"]
    assert [(row["model"], row["status"], row["failure"]) for row in attempts] == [
        ("retired-model", "failed", "groq_model_unavailable"), (reporting.DEFAULT_GROQ_MODEL, "ok", None)]
    assert "secret-for-test" not in json.dumps(report)


def test_every_failed_attempt_is_logged(groq, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *_a, **_k: reply(503))
    report, failure = reporting.build_report(state(), reporting.groq_news_report)
    assert failure == "groq_http_error"
    assert [row["failure"] for row in report["llm_audit"]["attempts"]] == ["groq_http_error"] * 2


def test_alerts_carry_advice_for_all_three_audiences():
    rows = [prediction("temperature_c", 1, ISSUE, 43.0, {"name": "fixture"})]
    alert, = reporting.calculate_alerts(rows, reporting.validated_thresholds({}), "general")
    assert set(alert["precautions"]) == set(reporting.AUDIENCES)
    assert len(set(alert["precautions"].values())) == 3
    assert alert["precaution"] == alert["precautions"]["general"]
    report, _ = reporting.build_report(state(alerts=[alert]))
    assert all(text in report["text"] for text in alert["precautions"].values())


def test_template_reads_in_karachi_time_without_iso_timestamps():
    text = reporting.build_report(state())[0]["text"]
    assert "16:00 PKT, 31 Dec 2026" in text and "T11:00" not in text
    assert "0.0–0.0 %" in text  # Rain probability is shown as a percentage.


def test_collection_warmup_does_not_flag_lag_or_calendar_features():
    hours = pd.date_range("2025-01-01", periods=9000, freq="h", tz="UTC")
    rng = np.random.default_rng(1)

    def frame(stamps, warm):
        data = pd.DataFrame({"_timestamp_utc": stamps, "temperature_c": rng.normal(20, 2, len(stamps)),
                             "day_of_year_sin": np.sin(stamps.dayofyear / 58)})
        for lag in (24, 48):
            data[f"temperature_c_lag_{lag}h"] = rng.normal(20, 2, len(stamps))
            if not warm:
                data.loc[:lag - 1, f"temperature_c_lag_{lag}h"] = np.nan
        return data

    recent = frame(pd.date_range("2026-12-28", periods=72, freq="h", tz="UTC"), warm=False)
    checks = _feature_drift(frame(hours, warm=True), recent)
    assert {row["feature"] for row in checks} == {
        "temperature_c", "temperature_c_lag_24h", "temperature_c_lag_48h"}
    assert not any(abs(row["missing_rate_change"]) > 0 for row in checks)
    recent.loc[60:, "temperature_c_lag_24h"] = np.nan
    lagged = next(r for r in _feature_drift(frame(hours, warm=True), recent) if r["feature"].endswith("24h"))
    assert lagged["flagged"], "A real outage after the warm-up must still be reported."


def test_reference_uses_the_same_season_of_the_training_data():
    stamps = pd.date_range("2025-01-01", periods=24 * 365, freq="h", tz="UTC")
    training = pd.DataFrame({"_timestamp_utc": stamps, "temperature_c": 25 - 10 * np.cos(stamps.dayofyear / 58.1)})
    recent = training.iloc[-72:].assign(_timestamp_utc=stamps[-72:] + pd.Timedelta(365, unit="D"))
    matched = seasonal_reference(training, recent)
    assert {1, 12} <= set(matched["_timestamp_utc"].dt.month) <= {11, 12, 1}
    assert matched["temperature_c"].max() < 20
    assert len(seasonal_reference(training.iloc[3000:3500], recent)) == 500


def test_each_drift_flag_becomes_a_typed_event(tmp_path):
    features = [{"feature": "uv_index", "ks": .4, "missing_rate_change": 0., "flagged": True},
                {"feature": "us_aqi", "ks": .1, "missing_rate_change": .5, "flagged": True},
                {"feature": "temperature_c", "ks": .1, "missing_rate_change": 0., "flagged": False}]
    errors = [{"metric": "us_aqi", "horizon": 3, "model": "ridge", "ratio": 2., "recent_holdout_error": 8.,
               "reference_validation_error": 4., "flagged": True}]
    events = drift_events(drift_result(features, errors, ISSUE.isoformat()))
    assert [(e["metric"], e["drift_type"], e["score"], e["threshold"]) for e in events] == [
        ("uv_index", "data_distribution", .4, .25), ("us_aqi", "data_missingness", .5, .10),
        ("us_aqi", "model_error", 2., 1.5)]
    assert all(e["time_utc"] == ISSUE.isoformat() and e["action"] for e in events)
    assert "training" in events[-1]["action"]
    saved = run_workflow(tmp_path, DecisionStore(tmp_path / "db.sqlite3"), synthetic=True)
    from aetherix_weather.cloud_events import export_records
    rows = [json.loads(row["record_json"]) for row in export_records([], [], saved)["drift_log"]]
    assert rows.pop(0)["drift_type"] == "summary"
    assert rows and {"time_utc", "metric", "drift_type", "score", "threshold", "action"} <= set(rows[0])


def test_flat_series_reaches_the_writer_without_a_false_peak_time():
    flat = [row | {"value": 0.0} if row["metric"] == "precipitation_mm" else row for row in state()["predictions"]]
    facts = reporting.report_facts(state(predictions=flat))
    sent = json.loads(reporting.news_prompt(facts).split("FACTS: ")[1])["outlook"]
    assert sent["precipitation_mm"] == {"high": 0.0, "unit": "mm", "same_all_hours": True}
    assert "low_at" in sent["temperature_c"] and "low" in facts["outlook"]["precipitation_mm"]


def test_cloud_tools_import_without_modeling_packages():
    import subprocess
    import sys
    code = "import sys; sys.modules.update(scipy=None, joblib=None, sklearn=None); import scripts.run_pipeline"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_pasted_keys_with_stray_whitespace_still_work(groq, monkeypatch):
    from aetherix_weather import current_providers
    monkeypatch.setenv("GROQ_API_KEY", " secret-for-test\n")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "\tweather-key\n")
    sent = {}
    monkeypatch.setattr(reporting.requests, "post",
                        lambda _url, headers, **_: sent.update(headers) or reply())
    reporting.groq_news_report("prompt")
    assert sent["Authorization"] == "Bearer secret-for-test"

    def fetch(_session, _url, params, *_):
        sent.update(params)
        raise current_providers.ProviderUnavailable("stop")

    monkeypatch.setattr(current_providers, "_fetch", fetch)
    with pytest.raises(current_providers.ProviderUnavailable):
        current_providers.openweather(None)
    assert sent["appid"] == "weather-key"
