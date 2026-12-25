"""Exercise both scheduled CLI paths in the existing credential-free CI suite."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys

import pytest
import requests
import yaml

from aetherix_weather import current_pipeline as current
from aetherix_weather.agent_forecast import UNITS
from scripts import run_pipeline as cli


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 25, 10, 17, tzinfo=timezone.utc)


def test_hourly_then_daily_offline(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external operation")

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "datetime", Clock)
    monkeypatch.setattr(cli, "persist", forbidden)
    monkeypatch.setattr(requests.Session, "request", forbidden)
    for name in ("OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "HOPSWORKS_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def modeled(session, now, url, fields):
        end = now.replace(minute=0)
        return [{"timestamp_utc": stamp.isoformat(), "source_timestamp": stamp.isoformat(),
                 "ingested_at_utc": now.isoformat(), "source": "open_meteo_modeled",
                 **{name: 0. if name == "precipitation_mm" else 12. for name in fields.values()}}
                for stamp in (end - timedelta(hours=i) for i in range(72))]

    class SeasonalSource(current.CurrentForecastSource):
        def __init__(self, root, records):
            super().__init__(root, records)
            self.dataset_hash = "offline-fixture"
            self.manifest = None
            self.selections = {(metric, hour): {"selected_model": "seasonal_naive",
                                                "feature_columns": ["temperature_c"]}
                               for metric in UNITS for hour in range(1, 25)}
            self.frame = self.recent.copy()
            self.metadata = {"split": {"train_end_index_exclusive": len(records)}}

    monkeypatch.setattr(current, "modeled_hours", modeled)
    monkeypatch.setattr(current, "CurrentForecastSource", SeasonalSource)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["run_pipeline", *args])
        code = cli.main()
        return code, capsys.readouterr().out

    out = tmp_path / "outputs/pipeline"
    code, output = run("hourly", "--queue-only", "--allow-open-meteo-modeled")
    assert code == 0, output
    summary = json.loads(output)
    assert summary["complete"] and summary["predictions"] == 192
    assert list(summary["agents"].values()) == ["ok"] * 4
    assert set(summary["provider_failures"]) == {"weather", "air"}
    state = json.loads((out / "last-hourly.json").read_text(encoding="utf8"))["state"]
    assert state["model_provenance"]["mode"] == "current_modeled_inputs"
    assert state["report"]["provider"] == "template"
    queued = out / "outbox" / (summary["request_id"] + ".json")
    assert len(json.loads(queued.read_text(encoding="utf8"))["forecast_ledger"]) == 192
    assert run("report")[0] == 0
    report = json.loads((out / "reports/2026-12-25.json").read_text(encoding="utf8"))
    assert report["request_id"] == summary["request_id"] and report["report"] == state["report"]
    monkeypatch.setattr(Clock, "now", lambda tz: datetime(2026, 12, 26, 11, tzinfo=tz))
    code, output = run("report")
    assert code == 1 and "last 24 hours" in output
    assert not (out / "reports/2026-12-26.json").exists()
    code, output = run("hourly")
    assert code == 1 and json.loads(output)["agents"]["forecast"] == "failed"
    assert queued.exists()


@pytest.mark.parametrize("hourly", [True, False])
def test_production_workflow_contract(hourly):
    folder = Path(__file__).resolve().parents[1] / ".github/workflows"
    file = "hourly-ingestion.yml" if hourly else "daily-training-gate.yml"
    text = (folder / file).read_text(encoding="utf-8-sig")
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    assert workflow["on"]["schedule"] == [{"cron": "17 * * * *" if hourly else "47 1 * * *"}]
    job = workflow["jobs"]["pipeline"]
    assert job["if"] == (
        "github.ref == 'refs/heads/main' && ((github.event_name == 'schedule' && "
        "vars.AETHERIX_ENABLE_SCHEDULES == '1') || (github.event_name == 'workflow_dispatch' && "
        "vars.AETHERIX_ALLOW_DISPATCH == '1')) && vars.AETHERIX_ALLOW_CLOUD_WRITES == '1' && "
        "vars.AETHERIX_FREE_RUNNER == '1'")
    secrets = {"AETHERIX_STATE_KEY", "HOPSWORKS_API_KEY"}
    variables = {"HOPSWORKS_PROJECT", "HOPSWORKS_HOST"} | {
        "AETHERIX_" + k for k in ("ENABLE_SCHEDULES", "ALLOW_DISPATCH", "ALLOW_CLOUD_WRITES",
                                  "FREE_RUNNER", "ALLOW_TRAINING", "FREE_QUOTA_DATE", "FREE_BYTES",
                                  "FREE_JOBS", "BASELINE_SHA256", "BOOTSTRAP")}
    if hourly:
        secrets.update({"OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "GROQ_API_KEY", "AETHERIX_TEAM_WEBHOOK"})
        variables.update({"AETHERIX_ALLOW_OPEN_METEO_MODELED", "AETHERIX_ALLOW_FREE_GROQ",
                          "AETHERIX_ALLOW_AQICN_STORAGE", "GROQ_MODEL", "AETHERIX_NOTIFY"})
        assert "vars.AETHERIX_ALLOW_AQICN_STORAGE == '1' && secrets.AQICN_API_TOKEN || ''" in text
    assert set(re.findall(r"secrets\.(\w+)", text)) == secrets
    assert set(re.findall(r"vars\.(\w+)", text)) == variables
    assert "python -m pip check" in text
    for step in job["steps"]:
        if "scripts.train_feature_store" in step.get("run", ""):
            assert "env.AETHERIX_TRAIN == '1'" in step["if"]
    assert job["steps"][-1]["if"] == "failure()"
    assert "GITHUB_STEP_SUMMARY" in job["steps"][-1]["run"]
