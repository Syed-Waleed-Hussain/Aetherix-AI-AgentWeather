"""Run current collection, feature engineering and the four-agent forecast graph."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from aetherix_weather.cloud_events import export_records, inventory, merge_batches, persist, _connect_to_project
from aetherix_weather.storage import write_json_atomic
from dashboard.data import replay, run_history

ROOT = Path(__file__).resolve().parents[1]
MAX_PENDING = 48  # Two days of hourly runs in one upload.


def complete_forecast(state, expected_issue=None):
    """Check the complete time grid, including replayed runs, before publication."""
    from aetherix_weather.agent_forecast import UNITS

    if not state.get("issue_utc") or state.get("coverage_gaps"):
        return False
    issue = datetime.fromisoformat(state["issue_utc"])
    if (issue.utcoffset() != timedelta(0) or issue.minute or issue.second or issue.microsecond
            or (expected_issue is not None and issue != expected_issue)):
        return False
    remaining = {(metric, hour) for metric in UNITS for hour in range(1, 25)}
    for row in state["predictions"]:
        metric, hour = row["metric"], row["horizon"]
        if (type(hour) is not int or (metric, hour) not in remaining
                or row["unit"] != UNITS[metric] or not math.isfinite(row["value"])
                or row["valid_at_utc"] != (issue + timedelta(hours=hour)).isoformat()):
            return False
        remaining.remove((metric, hour))
    return not remaining


def run_hourly(root, db, now, *, modeled=False, groq=False):
    import requests

    from aetherix_weather.agent_reporting import groq_news_report
    from aetherix_weather.agent_workflow import DecisionStore, run_workflow
    from aetherix_weather.current_pipeline import CurrentForecastSource, collect, fuse, persist_features, persist_raw

    with requests.Session() as session:
        fetched, failures = collect(session, now, modeled)
    end = now.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=167)
    raw = persist_raw(db, fetched, start.isoformat(), end.isoformat())
    features = fuse(raw, start, end, modeled)
    features[-1]["provider_failures"] = failures
    features[-1]["feature_generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    persist_features(db, features[-1])
    store = DecisionStore(db)
    state = run_workflow(root, store, current=True, source=CurrentForecastSource(root, features),
                         provider=groq_news_report if groq else None)
    def identity(kind, row):
        return kind, row["source"], row["source_timestamp"], row.get("station_id")

    keys = {identity(*entry) for entry in fetched}
    canonical = [entry for entry in raw if identity(*entry) in keys]
    return canonical, features, state, failures


def station_check(raw, features):
    """Put the measured AQI next to the modeled AQI of the same hour."""
    station = next((row for kind, row in raw if kind == "station"), None)
    if station is None:
        return None
    modeled = next((row.get("us_aqi") for row in features if row["timestamp_utc"] == station["timestamp_utc"]), None)
    return {"station_id": station["station_id"], "observed_utc": station["source_timestamp"],
            "us_aqi": station["us_aqi"], "modeled_us_aqi": modeled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("hourly", "report", "inventory", "sync", "pilot"))
    parser.add_argument("--db", type=Path, default=ROOT / "outputs/agents/decisions.sqlite3")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/pipeline")
    parser.add_argument("--allow-open-meteo-modeled", action="store_true")
    parser.add_argument("--groq-free", action="store_true")
    parser.add_argument("--queue-only", action="store_true")
    parser.add_argument("--execute-cloud", action="store_true")
    parser.add_argument("--confirm-write", action="store_true")
    parser.add_argument("--allow-aqicn-storage", action="store_true")
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", interpolate=False)
    if args.queue_only and (args.action != "hourly" or args.execute_cloud):
        parser.error("Queue-only is for local hourly staging.")
    if args.execute_cloud != args.confirm_write:
        parser.error("Use --execute-cloud and --confirm-write together.")
    if args.action == "sync" and not args.execute_cloud:
        parser.error("Sync requires both cloud authorization flags.")

    try:
        now = datetime.now(timezone.utc)
        if args.action == "pilot":
            import os
            from aetherix_weather.cloud_events import reviewed_pilot
            counts = {}
            try:
                batch = reviewed_pilot(ROOT / "outputs/pilot-review/outbox/forecast.json")
                if args.allow_aqicn_storage:
                    raise PermissionError("No station data allowed.")
                if not args.execute_cloud:
                    print("LOCAL PASS, payload bytes:", len(json.dumps(batch).encode()), "remote read-back: not run")
                    return 0
                for key in ("AETHERIX_FREE_QUOTA_DATE", "AETHERIX_FREE_BYTES", "AETHERIX_FREE_JOBS"):
                    if not os.getenv(key):
                        os.environ[key] = input(f"Confirmed free budget {key} (blank aborts): ").strip()
                        if not os.environ[key]:
                            raise PermissionError("Missing allowance.")
                persist(batch, authorized=args.confirm_write, read_counts=counts)
            except Exception as exc:
                print("FAIL", type(exc).__name__, "read-back rows:", counts.get("forecast_ledger", "unavailable"))
                return 1
            print("PASS verified read-back rows:", counts["forecast_ledger"])
            return 0
        if args.action == "inventory":
            print(json.dumps(inventory(_connect_to_project())))
            return 0
        outbox = args.out / "outbox"
        if args.action == "hourly":
            raw, features, state, failures = run_hourly(ROOT, args.db, now,
                                                         modeled=args.allow_open_meteo_modeled,
                                                         groq=args.groq_free)
            healthy = (state["statuses"]["forecast"] == "ok"
                       and complete_forecast(state, now.replace(minute=0, second=0, microsecond=0))
                       and "failed" not in state["statuses"].values())
            station = station_check(raw, features)
            snapshot = args.out / "last-hourly.json"
            write_json_atomic(snapshot, {"provider_failures": failures, "station": station, "state": state})
            if args.execute_cloud or args.queue_only:
                # AQICN does not allow its readings to be redistributed, so they stay on this computer.
                if not args.allow_aqicn_storage:
                    raw = [(kind, row) for kind, row in raw if row["source"] != "aqicn"]
                # Save the exact payload first. Retries reuse the original IDs.
                write_json_atomic(outbox / f'{state["request_id"]}.json', export_records(raw, features[-1:], state))
            print(json.dumps({"request_id": state["request_id"], "provider_failures": failures,
                              "station": station, "issue_utc": state["issue_utc"], "complete": healthy,
                              "predictions": len(state["predictions"]), "agents": state["statuses"]}))
        elif args.action == "report":
            latest = next((run for run in run_history(args.db)
                           if run["mode"] == "current" and run["forecast_status"] == "ok" and run["completed_at_utc"]), None)
            state = replay(args.db, latest["request_id"]) if latest else {}
            issue = state.get("issue_utc")
            healthy = bool(issue and timedelta(0) <= now - datetime.fromisoformat(issue) <= timedelta(days=1)
                           and complete_forecast(state) and state.get("report"))
            if not healthy:
                print("No successful current forecast issued within the last 24 hours.")
                return 1
            write_json_atomic(args.out / "reports" / f"{now.date()}.json",
                              {"issue_utc": issue, "request_id": latest["request_id"], "report": state["report"]})
        else:
            healthy = True
        if args.execute_cloud:
            try:
                # One write per table for the whole backlog keeps the number of remote jobs at six.
                pending = sorted(outbox.glob("*.json"), key=lambda p: p.stat().st_mtime)[:MAX_PENDING]
                if pending:
                    persist(merge_batches(json.loads(path.read_text(encoding="utf-8")) for path in pending),
                            authorized=True, allow_aqicn_storage=args.allow_aqicn_storage)
                    print(f"{len(pending)} runs stored and verified.")
                for path in pending:
                    path.unlink()
                if any(outbox.glob("*.json")):
                    print("More pending batches remain.")
                    return 2
            except Exception as exc:
                print(f"Cloud sync incomplete ({type(exc).__name__}). Pending payload retained.")
                return 2 if healthy else 1
        return int(not healthy)
    except Exception as exc:
        # SDK and provider exceptions may contain request URLs. Print only a safe category.
        print(f"{args.action} failed ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
