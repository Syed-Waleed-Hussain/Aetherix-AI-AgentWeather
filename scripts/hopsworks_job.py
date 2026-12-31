"""Run the Hopsworks work from this computer, where the Hopsworks key is kept.

hourly  collect data, run the four agents and store the run in the six log tables
daily   update the training history, train from the Feature Store and register the models
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = "outputs/hopsworks-batch"
LOG = "outputs/hopsworks-job.log"
DAILY_WAIT_SECONDS = 45 * 60


def python(environment):
    return str(ROOT / environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))


def steps(action):
    models, cloud = python(".venv"), python(".venv-hopsworks")
    if action == "hourly":
        return [
            [models, "-m", "scripts.run_pipeline", "hourly", "--allow-open-meteo-modeled", "--groq-free",
             "--queue-only", "--out", BATCH],
            [cloud, "-m", "scripts.run_pipeline", "sync", "--execute-cloud", "--confirm-write", "--out", BATCH],
        ]
    return [
        [models, "-m", "scripts.train_openweather_air"],
        [cloud, "-m", "scripts.hopsworks_training", "data", "--confirm-write"],
        [models, "-m", "scripts.train_daily", "--hours", "outputs/training/hours.csv"],
        [cloud, "-m", "scripts.hopsworks_training", "models", "--confirm-write"],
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
    with held:
        for command in steps(action):
            report(log, f"Running {' '.join(command[2:4])}")
            code = subprocess.run(command, cwd=ROOT, env=environment, check=False, stdout=log,
                                  stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            if code:
                report(log, f"Stopped at {command[2]} (exit {code}). The next run tries again.")
                return code
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("hourly", "daily"))
    args = parser.parse_args(argv)
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / LOG).open("a", encoding="utf-8") as log:
        code = run(args.action, log)
        report(log, f"{args.action} finished with exit code {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
