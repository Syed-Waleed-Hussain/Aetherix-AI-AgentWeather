"""Run the Hopsworks work from this computer, where the Hopsworks key is kept.

hourly  collect data, run the four agents, add hours missed while this computer was off, and
        store everything in the six log tables
daily   update the training history, train from the Feature Store and register the models
status  show results, gaps and waiting uploads from the log
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = "outputs/hopsworks-batch"
LOG = "outputs/hopsworks-job.log"
DAILY_WAIT_SECONDS = 45 * 60
STEP_SECONDS = 45 * 60  # A stalled connection once held the lock for 90 minutes.
TIMED_OUT = 124


def python(environment):
    return str(ROOT / environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))


def steps(action):
    """Return each command with the earlier step it depends on. Other steps run even if one fails."""
    models, cloud = python(".venv"), python(".venv-hopsworks")
    if action == "hourly":
        return [
            ([models, "-m", "scripts.run_pipeline", "hourly", "--allow-open-meteo-modeled", "--groq-free",
              "--queue-only", "--out", BATCH], None),
            ([models, "-m", "scripts.feed_catchup", "--out", BATCH], None),
            ([cloud, "-m", "scripts.run_pipeline", "sync", "--execute-cloud", "--confirm-write", "--out", BATCH], None),
        ]
    return [
        ([cloud, "-m", "scripts.hopsworks_training", "data", "--confirm-write"], None),
        ([models, "-m", "scripts.train_daily", "--hours", "outputs/training/hours.csv"], 0),
        ([models, "-m", "scripts.train_openweather_air"], None),
        ([cloud, "-m", "scripts.hopsworks_training", "air", "--confirm-write"], 2),
        ([cloud, "-m", "scripts.hopsworks_training", "models", "--confirm-write"], None),
    ]


def lock(path):
    """Two Hopsworks sessions at once delete each other's certificate files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def report(log, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    log.write(line + "\n")
    log.flush()
    if sys.stdout:  # The scheduled tasks run without a console.
        print(line)


def run(action, log):
    # The daily job waits for a running hourly job. A skipped hourly run is replaced by the next one.
    deadline = time.monotonic() + (DAILY_WAIT_SECONDS if action == "daily" else 0)
    while (held := lock(ROOT / "outputs/hopsworks-job.lock")) is None:
        if time.monotonic() >= deadline:
            report(log, "Another Hopsworks job is running. Nothing was started.")
            return 0
        time.sleep(15)
    environment = os.environ | {"AETHERIX_QUOTA_MODE": "auto", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}
    codes = []
    with held:
        for command, needed in steps(action):
            name = " ".join(command[2:4])
            if needed is not None and codes[needed]:
                report(log, f"Skipped {name} because an earlier step failed.")
                codes.append(codes[needed])
                continue
            report(log, f"Running {name}")
            try:
                code = subprocess.run(command, cwd=ROOT, env=environment, check=False, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=STEP_SECONDS,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            except subprocess.TimeoutExpired:
                code = TIMED_OUT
            if code:
                report(log, f"{name} failed (exit {code}). The next run tries again.")
            codes.append(code)
    return next((code for code in codes if code), 0)


def status():
    """Summarize the log: results, hours without a run, and uploads that still wait."""
    path, finished = ROOT / LOG, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else ():
        match = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (hourly|daily) finished with exit code (-?\d+)", line)
        if match:
            finished.append((datetime.fromisoformat(match[1]), match[2], int(match[3])))
    hourly = [stamp for stamp, action, _ in finished if action == "hourly"]
    gaps = [f"{a:%Y-%m-%d %H:%M} to {b:%Y-%m-%d %H:%M}" for a, b in zip(hourly, hourly[1:])
            if (b - a).total_seconds() > 2 * 3600]
    last = {action: next((f"{stamp} exit {code}" for stamp, kind, code in reversed(finished) if kind == action), None)
            for action in ("hourly", "daily")}
    return {"runs": len(finished), "failed": sum(code != 0 for *_, code in finished), "last": last,
            "gaps_without_a_run": gaps, "runs_waiting_for_upload": len(list((ROOT / BATCH / "outbox").glob("*.json")))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("hourly", "daily", "status"))
    args = parser.parse_args(argv)
    if args.action == "status":
        print(json.dumps(status(), indent=1))
        return 0
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / LOG).open("a", encoding="utf-8") as log:
        code = run(args.action, log)
        report(log, f"{args.action} finished with exit code {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
