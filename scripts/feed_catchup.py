"""Queue the hours this computer missed, using the forecasts GitHub published meanwhile.

The live-data branch keeps every published hour. Hours that already have a local run are skipped.
"""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime

from aetherix_weather.cloud_events import event, export_records
from aetherix_weather.storage import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "refs/remotes/origin/live-data"
MAX_HOURS = 36  # The rest follows on the next hourly run.
ORIGIN = "github_public_feed"


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True, timeout=120,
                          env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.decode("utf-8")


def hour(stamp):
    return datetime.fromisoformat(stamp).strftime("%Y-%m-%dT%H")


def local_hours(db):
    """Hours with a complete local run. Its batch is already stored or waiting."""
    with closing(sqlite3.connect(db, timeout=5)) as connection:
        return {hour(row[0]) for row in connection.execute(
            "SELECT issue_utc FROM forecast_ledger WHERE mode = 'current' "
            "GROUP BY request_id HAVING count(*) = 192")}


def records(feed):
    """Turn one published forecast into the same event rows a local run produces."""
    run = feed["run"]
    started, ended = (datetime.fromisoformat(run[key]) for key in ("started_at_utc", "completed_at_utc"))
    calls = [call for call in feed["llm_calls"]
             if call.get("called_at_utc") and started <= datetime.fromisoformat(call["called_at_utc"]) <= ended]
    audit = {key: feed["llm_audit"].get(key) for key in ("prompt", "response")} | {"attempts": calls}
    state = run | {
        "predictions": [row | {"run_origin": ORIGIN} for row in run["predictions"]],
        "decisions": [row | {"run_origin": ORIGIN} for row in run["decisions"]],
        "llm_audit": audit if calls else {},
    }
    groups = export_records([], [], state)
    # Only the OpenWeather reading is lost for good. The next local run collects 72 modeled hours.
    lineage = run["model_provenance"]["field_lineage"]
    fields = [name for name, entry in lineage.items()
              if entry["source"] == "openweather" and run["weather_aqi_inputs"].get(name) is not None]
    if fields:
        entry = lineage[fields[0]]
        groups["raw_observations"].append(event(
            f'weather|openweather|{entry["source_timestamp"]}', run["issue_utc"],
            {"kind": "weather", "timestamp_utc": run["issue_utc"], **entry, "run_origin": ORIGIN,
             **{name: run["weather_aqi_inputs"][name] for name in fields}}))
    return groups


def queue_missed(db, out):
    marker = out / "feed-catchup.json"
    git("fetch", "--quiet", "origin", f"+refs/heads/live-data:{BRANCH}")
    last = json.loads(marker.read_text(encoding="utf-8"))["last_commit"] if marker.exists() else None
    span = [f"{last}..{BRANCH}"] if last else ["--since=7.days", BRANCH]
    known, queued = local_hours(db), 0
    for commit in git("log", "--reverse", "--format=%H", *span, "--", "latest.json").split():
        feed = json.loads(git("show", f"{commit}:latest.json"))
        issued = hour(feed["run"]["issue_utc"])
        if issued not in known:
            if queued == MAX_HOURS:
                break
            write_json_atomic(out / "outbox" / f'{feed["run"]["request_id"]}.json', records(feed))
            known.add(issued)
            queued += 1
        write_json_atomic(marker, {"last_commit": commit})
    return queued


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "outputs/agents/decisions.sqlite3")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/hopsworks-batch")
    args = parser.parse_args()
    try:
        print(f"{queue_missed(args.db, args.out)} missed hours queued from the public feed.")
    except Exception as exc:
        print(f"Catch-up not finished ({type(exc).__name__}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
