"""Local-only staging for one modeled forecast. No SDK connection or checkpoint."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from uuid import UUID

from aetherix_weather.cloud_events import GROUPS, event
from scripts.run_pipeline import complete_forecast


def batch(state, db):
    provenance = state["model_provenance"]
    sources = provenance["sources"]
    if (state["mode"] != "current" or not complete_forecast(state)
            or provenance["mode"] != "current_modeled_inputs"
            or sources.get("us_aqi") != "open_meteo_modeled"
            or set(sources.values()) != {"open_meteo_modeled"}
            or db.execute("SELECT 1 FROM raw_observations WHERE source != 'open_meteo_modeled' LIMIT 1").fetchone()
            or not db.execute("SELECT 1 FROM raw_observations WHERE utc_hour=? AND kind='air'",
                              (state["issue_utc"],)).fetchone()):
        raise ValueError("Require a complete forecast and an isolated modeled-only journal.")
    request = str(UUID(state["request_id"]))
    issue = state["issue_utc"]
    stored = {(m, h): (v, json.loads(model)["name"]) for m, h, v, model in db.execute(
        "SELECT metric,horizon,value,model_json FROM forecast_ledger "
        "WHERE request_id=? AND issue_utc=? AND mode='current'", (request, issue))}
    issued = datetime.fromisoformat(state["decisions"][0]["finished_at_utc"]).astimezone(timezone.utc)
    groups = {name: [] for name in GROUPS}
    for row in state["predictions"]:
        metric, hour = row["metric"], row["horizon"]
        name = row["model"]["name"]
        if (not re.fullmatch(r"ridge_alpha_[0-9.]+|random_forest(_classifier)?|seasonal_naive", name)
                or stored.get((metric, hour)) != (row["value"], name)):
            raise ValueError("Unverified ledger entry.")
        payload = {k: row[k] for k in ("metric", "horizon", "unit", "value", "valid_at_utc")}
        payload.update(request_id=request, issue_utc=issue, issued_at_utc=issued.isoformat(),
                       model={"name": name}, mode="current", sources={k: "open_meteo_modeled"
                       for k in ("temperature_c", "relative_humidity_percent", "wind_speed_kmh",
                                 "wind_direction_degrees", "uv_index", "us_aqi", "precipitation_mm") if k in sources})
        groups["forecast_ledger"].append(event(f"pilot|{request}|{metric}|{hour}", issue, payload))
    return groups


def main():
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    state = json.loads((outputs / "live-test/last-hourly.json").read_text(encoding="utf-8"))["state"]
    uri = (outputs / "agents/live-test.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        groups = batch(state, db)
    folder = outputs / "pilot-review/outbox"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "forecast.json"
    data = json.dumps(groups, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Another forecast is staged.")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("Local only:", len(groups["forecast_ledger"]), "records,", len(data), "bytes")


if __name__ == "__main__":
    main()
