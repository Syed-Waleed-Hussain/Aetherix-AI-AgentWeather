"""Run current collection, feature engineering and the four-agent forecast graph."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from aetherix_weather.cloud_events import export_records, inventory, persist, _connect_to_project
from aetherix_weather.storage import write_json_atomic
from dashboard.data import replay, run_history

ROOT = Path(__file__).resolve().parents[1]


def run_hourly(root, db, now, *, modeled=False, groq=False):
    import requests

    from aetherix_weather.agent_reporting import groq_report_layout
    from aetherix_weather.agent_workflow import DecisionStore, run_workflow
    from aetherix_weather.current_pipeline import CurrentForecastSource, collect, fuse, persist_features, persist_raw

    with requests.Session() as session:
        fetched, failures = collect(session, now, modeled)
    end = now.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=167)
    raw = persist_raw(db, fetched, start.isoformat(), end.isoformat())
    features = fuse(raw, start, end, modeled)
    features[-1]["provider_failures"] = failures
    features[-1]["feature_generated_at_utc"] = now.isoformat()
    persist_features(db, features[-1])
    store = DecisionStore(db)
    state = run_workflow(root, store, current=True, source=CurrentForecastSource(root, features),
                         provider=groq_report_layout if groq else None)
    def identity(kind, row):
        return kind, row["source"], row["source_timestamp"], row.get("station_id")

    keys = {identity(*entry) for entry in fetched}
    canonical = [entry for entry in raw if identity(*entry) in keys]
    return canonical, features, state, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("hourly", "report", "inventory", "sync"))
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
        if args.action == "inventory":
            print(json.dumps(inventory(_connect_to_project())))
            return 0
        outbox = args.out / "outbox"
        if args.action == "hourly":
            raw, features, state, failures = run_hourly(ROOT, args.db, now,
                                                         modeled=args.allow_open_meteo_modeled,
                                                         groq=args.groq_free)
            healthy = (state["statuses"]["forecast"] == "ok" and len(state["predictions"]) == 192
                       and "failed" not in state["statuses"].values())
            snapshot = args.out / "last-hourly.json"
            write_json_atomic(snapshot, {"provider_failures": failures, "state": state})
            if args.execute_cloud or args.queue_only:
                # Save the exact payload first. Retries reuse the original IDs.
                write_json_atomic(outbox / f'{state["request_id"]}.json', export_records(raw, features[-1:], state))
            print(json.dumps({"request_id": state["request_id"], "provider_failures": failures,
                              "predictions": len(state["predictions"]), "agents": state["statuses"]}))
        elif args.action == "report":
            latest = next((run for run in run_history(args.db)
                           if run["mode"] == "current" and run["forecast_status"] == "ok" and run["completed_at_utc"]), None)
            state = replay(args.db, latest["request_id"]) if latest else {}
            issue = state.get("issue_utc")
            healthy = bool(issue and timedelta(0) <= now - datetime.fromisoformat(issue) <= timedelta(days=1)
                           and len(state.get("predictions", [])) == 192 and state.get("report"))
            if not healthy:
                print("No successful current forecast issued within the last 24 hours.")
                return 1
            write_json_atomic(args.out / "reports" / f"{now.date()}.json",
                              {"issue_utc": issue, "request_id": latest["request_id"], "report": state["report"]})
        else:
            healthy = True
        if args.execute_cloud:
            try:
                for pending in sorted(outbox.glob("*.json"), key=lambda p: p.stat().st_mtime)[:3]:
                    persist(json.loads(pending.read_text(encoding="utf-8")), authorized=True,
                            allow_aqicn_storage=args.allow_aqicn_storage)
                    pending.unlink()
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
