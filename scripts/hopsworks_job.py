"""Run the Hopsworks work from this computer, where the Hopsworks key is kept.

hourly  collect data, run the four agents and store the run in the six log tables
daily   update the training history, train from the Feature Store and register the models
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BATCH = "outputs/hopsworks-batch"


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("hourly", "daily"))
    args = parser.parse_args(argv)
    held = lock(ROOT / "outputs/hopsworks-job.lock")
    if held is None:
        print("Another Hopsworks job is running. Nothing was started.")
        return 0
    environment = os.environ | {"AETHERIX_QUOTA_MODE": "auto", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with held:
        for command in steps(args.action):
            code = subprocess.run(command, cwd=ROOT, env=environment, check=False).returncode
            if code:
                print(f"Stopped at {command[2]} (exit {code}). The next run tries again.")
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
