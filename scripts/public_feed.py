"""Build the sanitized public forecast feed from the newest complete pipeline run."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from aetherix_weather.storage import write_json_atomic
from aetherix_weather.web_models import RunView
from dashboard.data import replay, run_history
from dashboard.live_feed import MAX_BYTES, valid_feed
from scripts.run_pipeline import complete_forecast

ROOT = Path(__file__).resolve().parents[1]
SECRETS = ("OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "GROQ_API_KEY", "HOPSWORKS_API_KEY",
           "AETHERIX_STATE_KEY", "AETHERIX_TEAM_WEBHOOK", "GH_TOKEN", "GITHUB_TOKEN")


def build_feed(db: Path, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    runs = [row for row in run_history(db) if row["mode"] == "current" and row["completed_at_utc"]]
    latest = next((row for row in runs if row["forecast_status"] == "ok"), None)
    state = replay(db, latest["request_id"]) if latest else {}
    if not state or not complete_forecast(state):
        raise ValueError("No complete current forecast is available.")
    provenance = state["model_provenance"]
    if "aqicn" in provenance["sources"].values():
        # AQICN terms do not allow redistribution of station readings.
        raise PermissionError("Station-derived AQICN data cannot be published.")
    # The response schema is the allowlist. Unknown state fields are dropped here.
    run = RunView.model_validate(state | {
        "source": "feed", "inference_enabled": False, "data_status": "current",
        "forecast_status": state["statuses"].get("forecast"), "drift_status": state["drift"].get("status"),
        "llm_failure": state["llm_audit"].get("failure"), "llm_latency_ms": state["llm_audit"].get("latency_ms"),
    }).model_dump(mode="json")
    calls, events = [], []
    for row in runs[:24]:
        saved = replay(db, row["request_id"])
        audit = saved.get("llm_audit") or {}
        for attempt in audit.get("attempts") or ([audit] if audit else []):
            calls.append({key: attempt.get(key) for key in
                          ("called_at_utc", "model", "status", "failure", "latency_ms")})
        events.extend(saved.get("drift", {}).get("events", []))
    audit = state["llm_audit"]
    feed = {
        "schema_version": 1, "published_at_utc": now.isoformat(),
        "latest_data_utc": max((entry["source_timestamp"] for entry in provenance["field_lineage"].values()),
                               key=datetime.fromisoformat),
        "attribution": ["Weather data provided by OpenWeather (openweathermap.org)",
                        "Weather and CAMS air-quality estimates by Open-Meteo.com (CC BY 4.0)"],
        "run": run, "history": runs[:24], "llm_calls": calls[:48], "drift_events": events[:200],
        "llm_audit": {key: audit.get(key) for key in ("prompt", "response", "status", "failure", "model")},
    }
    text = json.dumps(feed, allow_nan=False)
    if any(value and value in text for value in (os.environ.get(name, "").strip() for name in SECRETS)):
        raise PermissionError("Refusing to publish a credential.")
    if len(text.encode()) > MAX_BYTES or not valid_feed(feed, now):
        raise ValueError("The feed failed its own client validation.")
    return feed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "outputs/agents/decisions.sqlite3")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/public-feed/latest.json")
    parser.add_argument("--trim", action="store_true", help="Keep only the rolling window in the run database.")
    args = parser.parse_args()
    try:
        feed = build_feed(args.db)
        write_json_atomic(args.out, feed)
        if args.trim:
            from scripts.managed_state import recent_database
            copy = args.db.with_suffix(".rolling")
            copy.unlink(missing_ok=True)
            recent_database(args.db, copy)
            copy.replace(args.db)
    except Exception as exc:
        print(f"Public feed not written ({type(exc).__name__}).")
        return 1
    print(json.dumps({"issue_utc": feed["run"]["issue_utc"], "latest_data_utc": feed["latest_data_utc"],
                      "predictions": len(feed["run"]["predictions"]), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
