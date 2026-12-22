"""Package trusted inputs and transfer authenticated rolling state via private HopsFS."""

import argparse
import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.quota import reserve
from scripts.sync_hopsworks_features import _connect_to_project, _quiet_sdk_call

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "Resources/aetherix"
BASE = ("data/processed/features.csv", "artifacts/day3_5/selected_models.json",
        "artifacts/day3_5/selected_models.joblib", "artifacts/day5c/champion_selection.json")
SLOTS = ("state0.zip", "state1.zip")
LIMIT = 64 * 1024 * 1024


def package(root, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=3) as archive:
        for name in BASE:
            archive.write(root / name, name)
    return sha256_file(path)


def unpack(root, path, *, baseline=False):
    with ZipFile(path) as archive:
        if baseline and sorted(archive.namelist()) != sorted(BASE):
            raise ValueError("Unexpected baseline files.")
        for name in archive.namelist():
            dest = (root / name).resolve()
            if not dest.is_relative_to(root.resolve()) or dest.exists():
                raise ValueError("Unsafe or occupied restore destination.")
            if not baseline and not name.startswith(("outputs/pipeline/", "outputs/model_refresh/",
                                                      "outputs/agents/decisions.sqlite3")):
                raise ValueError("Unexpected state path.")
        archive.extractall(root)


def signature(path, key):
    if len(key) < 32:
        raise ValueError("Missing checkpoint authentication key.")
    with path.open("rb") as stream:
        return hmac.new(key.encode(), stream.read(), hashlib.sha256).hexdigest()


def recent_database(source, target):
    """Build a rolling copy. Leave both the source and cloud event history intact."""
    from aetherix_weather.agent_workflow import DecisionStore
    from aetherix_weather.current_pipeline import persist_raw
    DecisionStore(target)
    persist_raw(target, [], "", "")
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("ATTACH DATABASE ? AS prior", (str(source),))
        db.execute("""INSERT INTO main.agent_steps SELECT * FROM prior.agent_steps
                      WHERE request_id IN (SELECT request_id FROM prior.agent_steps
                      GROUP BY request_id ORDER BY max(rowid) DESC LIMIT 72) ORDER BY rowid""")
        db.execute("""INSERT INTO main.forecast_ledger SELECT * FROM prior.forecast_ledger
                      WHERE julianday(issue_utc) >= julianday('now', '-9 days') ORDER BY rowid""")
        db.execute("""INSERT INTO main.raw_observations SELECT * FROM prior.raw_observations
                      WHERE julianday(utc_hour) >= julianday('now', '-8 days')""")
        db.execute("""CREATE TABLE main.processed_features AS SELECT * FROM prior.processed_features
                      WHERE julianday(utc_hour) >= julianday('now', '-8 days')""")
        db.execute("CREATE UNIQUE INDEX vintage ON processed_features(utc_hour, generated_at)")


def snapshot(root, path):
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=3) as archive:
        for pattern in ("agents/decisions.sqlite3", "pipeline/**/*.json", "model_refresh/**/*.json"):
            for item in (root / "outputs").glob(pattern):
                if item.suffix == ".sqlite3":
                    with TemporaryDirectory() as directory:
                        copy = Path(directory) / item.name
                        recent_database(item, copy)
                        archive.write(copy, item.relative_to(root).as_posix())
                    continue
                archive.write(item, item.relative_to(root).as_posix())
                if item.name == "active.json":
                    receipt = json.loads(item.read_text())
                    artifact = item.parent / receipt["artifact"]
                    if artifact.name != receipt["artifact"] or sha256_file(artifact) != receipt["artifact_sha256"]:
                        raise ValueError("Invalid activation artifact.")
                    archive.write(artifact, artifact.relative_to(root).as_posix())
    if path.stat().st_size > LIMIT:
        raise ValueError("Checkpoint exceeds configured capacity.")


def restore(api, root, tmp, key):
    baseline = Path(api.download(f"{REMOTE}/baseline.zip", str(tmp)))
    digest = os.environ["AETHERIX_BASELINE_SHA256"]
    if sha256_file(baseline) != digest:
        raise ValueError("Baseline digest mismatch.")
    unpack(root, baseline, baseline=True)
    files = {Path(f).name for f in api.list(REMOTE)}
    candidates = []
    for slot in SLOTS:
        if slot in files and slot + ".json" in files:
            meta = json.loads(Path(api.download(f"{REMOTE}/{slot}.json", str(tmp))).read_text())
            candidates.append((meta["generation"], slot, meta))
    if not candidates:
        if os.getenv("AETHERIX_BOOTSTRAP") != "1" or any(n.startswith("state") for n in files):
            raise ValueError("Missing prior state. Explicit bootstrap required.")
        signature(baseline, key)
        return 0
    generation, slot, meta = max(candidates)
    path = Path(api.download(f"{REMOTE}/{slot}", str(tmp)))
    if not hmac.compare_digest(signature(path, key), meta["mac"]):
        raise ValueError("Checkpoint verification failed.")
    unpack(root, path)
    if (root / "outputs/pipeline/generation.json").read_text() != str(generation):
        raise ValueError("Generation mismatch.")
    return generation


def save(api, root, tmp, generation, key):
    slot = tmp / SLOTS[generation % 2]
    marker = root / "outputs/pipeline/generation.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(generation))
    snapshot(root, slot)
    reserve(slot.stat().st_size + 1024, 1)
    # Include the reservation itself in the next runner's budget.
    final = tmp / "final"
    final.mkdir()
    slot = final / slot.name
    snapshot(root, slot)
    meta = slot.with_suffix(".zip.json")
    meta.write_text(json.dumps({"generation": generation, "mac": signature(slot, key)}))
    verify = tmp / "verify"
    verify.mkdir()
    for item in (slot, meta):
        api.upload(str(item), REMOTE, overwrite=True)
        copy = Path(api.download(f"{REMOTE}/{item.name}", str(verify)))
        if sha256_file(copy) != sha256_file(item):
            raise ValueError("Remote checkpoint verification failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("package", "install", "restore", "save"))
    parser.add_argument("--confirm-write", action="store_true")
    args = parser.parse_args()
    if args.action == "package":
        print(package(ROOT, ROOT / "outputs/baseline.zip"))
        return
    if args.action == "install":
        archive = ROOT / "outputs/baseline.zip"
        if sha256_file(archive) != os.environ["AETHERIX_BASELINE_SHA256"]:
            raise ValueError("Baseline digest mismatch.")
        unpack(ROOT, archive, baseline=True)
        return
    if args.action == "save" and not (args.confirm_write and os.getenv("AETHERIX_CLOUD") == "1"):
        parser.error("Separate cloud authorization required.")
    key = os.environ["AETHERIX_STATE_KEY"]
    marker = ROOT / "outputs/pipeline/generation.json"
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        api = _quiet_sdk_call(_connect_to_project().get_dataset_api)
        if args.action == "restore":
            generation = _quiet_sdk_call(lambda: restore(api, ROOT, tmp, key))
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(generation))
            reserve(0, 1)
        else:
            _quiet_sdk_call(lambda: save(api, ROOT, tmp, int(marker.read_text()) + 1, key))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Managed state failed ({type(exc).__name__}).") from None
