"""Keep the training history and every trained model in Hopsworks.

data    add new hours to the Feature Store, then read the whole history back for training
air     add OpenWeather air-pollution hours once the provider has stopped revising them
models  register the model packages and check each one by downloading it again
download  fetch the registered packages for an inference test
"""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pandas as pd

from aetherix_weather.cloud_events import retry
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.quota import DailyLimit, reserve
from aetherix_weather.storage import write_json_atomic
from aetherix_weather.training_hours import AIR, COLUMNS, SOURCES, WEATHER, append_recent, baseline_hours, validate_hours
from scripts.sync_hopsworks_features import _connect_to_project, _quiet_sdk_call

ROOT = Path(__file__).resolve().parents[1]
HOURS = ROOT / "outputs/training/hours.csv"
AIR_HISTORY = ROOT / "artifacts/openweather_air/history.csv"
GASES = ("pm2_5", "pm10", "co", "no2", "o3", "so2")
TABLES = {
    "aetherix_training_hours": ("Hourly Karachi training history from Open-Meteo.",
                                {**{c: "double" for c in (*WEATHER, *AIR)}, **{c: "string" for c in SOURCES}}),
    "aetherix_openweather_air": ("Hourly Karachi air-pollution history from OpenWeather.",
                                 {c: "double" for c in GASES}),
}


# Updating a stored row crashes the Hopsworks write job and blocks the table, so rows are only added.
# Version 1 of the air table holds early values that OpenWeather revised later. It is no longer written.
VERSIONS = {"aetherix_training_hours": 1, "aetherix_openweather_air": 2}
SETTLED = pd.Timedelta("7D")  # OpenWeather revised up to four days of history.


def table(store, name):
    from hsfs.feature import Feature
    description, columns = TABLES[name]
    schema = {"event_timestamp": "timestamp", **columns}
    group = _quiet_sdk_call(lambda: store.get_or_create_feature_group(
        name=name, version=VERSIONS[name], description=description, primary_key=["event_timestamp"],
        event_time="event_timestamp", online_enabled=False, time_travel_format="HUDI", stream=True,
        statistics_config=False, features=[Feature(name=k, type=v) for k, v in schema.items()]))
    if {f.name: f.type for f in group.features} != schema or group.online_enabled is not False:
        raise ValueError(f"{name} has a different schema.")
    return group


def read(group, columns):
    frame = _quiet_sdk_call(lambda: group.read(online=False, dataframe_type="pandas"))
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["timestamp_utc", *columns])
    frame["event_timestamp"] = pd.to_datetime(frame["event_timestamp"], utc=True)
    frame = frame.sort_values("event_timestamp").reset_index(drop=True)
    if not frame["event_timestamp"].is_unique:
        raise ValueError("Duplicate hours in the Feature Store.")
    frame["timestamp_utc"] = [stamp.isoformat() for stamp in frame["event_timestamp"]]
    return frame[["timestamp_utc", *columns]]


def same(expected, actual, columns):
    if len(expected) != len(actual) or list(expected["timestamp_utc"]) != list(actual["timestamp_utc"]):
        return False
    return all(np.allclose(expected[c].astype(float), actual[c].astype(float), rtol=1e-10, equal_nan=True)
               if kind == "double" else list(expected[c]) == list(actual[c]) for c, kind in columns.items())


def changed(frame, stored, columns):
    """Return the hours that are new, or that the provider has revised since the last upload."""
    old = stored.set_index("timestamp_utc").reindex(frame["timestamp_utc"])
    differs = ~frame["timestamp_utc"].isin(stored["timestamp_utc"]).to_numpy()
    for column, kind in columns.items():
        if kind == "double":
            differs |= ~np.isclose(frame[column].astype(float), old[column].astype(float), rtol=1e-10, equal_nan=True)
        else:
            differs |= frame[column].to_numpy() != old[column].to_numpy()
    return frame.loc[differs]


def read_stored(store, name):
    """An unreadable table must stop the job. Only a table that was never created counts as empty."""
    columns = TABLES[name][1]
    if not any(g.version == VERSIONS[name] for g in _quiet_sdk_call(lambda: store.get_feature_groups(name)) or []):
        return pd.DataFrame(columns=["timestamp_utc", *columns])
    return read(table(store, name), columns)


def add_hours(store, name, frame):
    """Upload new hours, then compare the whole table. Stored hours are never rewritten."""
    columns = TABLES[name][1]
    stored = read_stored(store, name)
    differs = changed(frame, stored, columns)
    fresh = differs.loc[~differs["timestamp_utc"].isin(stored["timestamp_utc"])]
    group = table(store, name)
    if len(fresh):
        reserve(len(fresh.to_csv(index=False).encode()), 1)
        payload = fresh.assign(event_timestamp=pd.to_datetime(fresh["timestamp_utc"], utc=True))
        payload = payload[["event_timestamp", *columns]].astype(
            {c: "Float64" for c, kind in columns.items() if kind == "double" and fresh[c].isna().any()})
        _quiet_sdk_call(lambda: group.insert(payload, overwrite=False, operation="upsert", storage="offline",
                                             write_options={"start_offline_materialization": True,
                                                            "wait_for_job": True}))
    expected = (pd.concat([stored, fresh]) if len(stored) else fresh).sort_values("timestamp_utc").reset_index(drop=True)
    for delay in (0, 5, 15):
        sleep(delay)
        actual = read(group, columns)
        if same(expected, actual, columns):
            print(f"{name}: {len(actual)} rows verified, {len(fresh)} new. "
                  f"{len(differs) - len(fresh)} stored hours differ from the provider now and were kept.")
            return actual
    raise ValueError(f"{name} does not match after the upload.")


def sync_hours(store):
    name = "aetherix_training_hours"
    stored = read_stored(store, name)
    # After the first upload the Feature Store is the source, not the local CSV file.
    start = validate_hours(stored[list(COLUMNS)]) if len(stored) else baseline_hours(ROOT)
    hours = add_hours(store, name, append_recent(start))
    HOURS.parent.mkdir(parents=True, exist_ok=True)
    validate_hours(hours[list(COLUMNS)]).to_csv(HOURS, index=False)


def sync_air(store):
    air = pd.read_csv(AIR_HISTORY)
    air["timestamp_utc"] = [stamp.isoformat() for stamp in pd.to_datetime(air["timestamp_utc"], utc=True)]
    settled = pd.to_datetime(air["timestamp_utc"], utc=True) < pd.Timestamp.now(tz="UTC") - SETTLED
    add_hours(store, "aetherix_openweather_air", air.loc[settled].reset_index(drop=True))


def packages():
    """Yield name, files and numeric metrics for every trained model family."""
    folder = ROOT / "artifacts/sarimax_compact"
    if folder.exists():
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        yield "aetherix_sarimax_models", sorted(folder.iterdir()), {
            f"test_mae_{r['metric']}_h24": r["test_mae_h24"] for r in report["models"]}
    folder = ROOT / "artifacts/openweather_air"
    if folder.exists():
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        yield "aetherix_openweather_pm25", [folder / "models.joblib", folder / "report.json"], {
            f"test_mae_h{r['horizon']:02}": r["test"]["mae"] for r in report["horizons"]}
    details = ROOT / "artifacts/day3_5/selected_models.json"
    for path in sorted((ROOT / "artifacts/classical_compact").glob("*.joblib")):
        rows = [r for r in json.loads(details.read_text(encoding="utf-8"))["selected_models"]
                if r["metric"] == path.stem]
        yield f"aetherix_{path.stem}_models", [path, details], {
            f"validation_h{r['horizon_hours']:02}": r["validation_score"] for r in rows}
    # Last, because this package changes daily and would use the limit before the one-time models.
    folder, latest = ROOT / "outputs/model_refresh", ROOT / "outputs/training/latest.json"
    active = sorted(folder.rglob("active.json"))
    if active and latest.exists():
        receipts = [json.loads(path.read_text(encoding="utf-8")) for path in active]
        files = [latest, *(path.parent / r["artifact"] for path, r in zip(active, receipts)), *active]
        yield "aetherix_daily_models", files, {
            "replaced_models": float(len(receipts)),
            "mean_improvement_percent": 100 * float(np.mean(
                [1 - r["validation_score"] / r["incumbent_score"] for r in receipts]))}


def register(registry, name, files, metrics):
    with TemporaryDirectory() as directory:
        stage = Path(directory) / "package"
        for path in files:
            # active.json repeats in each model folder, so keep the folder name.
            relative = path.relative_to(ROOT / "outputs/model_refresh") if "model_refresh" in path.parts else Path(path.name)
            (stage / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / relative)
        digests = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json_atomic(stage / "sha256.json", digests)
        fingerprint = sha256_file(stage / "sha256.json")
        found = next((m for m in _quiet_sdk_call(lambda: registry.get_models(name))
                      if fingerprint in (m.description or "")), None)
        version = found.version if found else None
        if version is None:
            reserve(sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()), 1)
            version = _quiet_sdk_call(lambda: registry.python.create_model(
                name, metrics=metrics, description=f"Files listed in sha256.json. Fingerprint {fingerprint}",
            ).save(str(stage))).version
        copy = Path(_quiet_sdk_call(lambda: registry.get_model(name, version=version).download(
            str(Path(directory) / "check"))))
        if any(sha256_file(copy / path) != digest for path, digest in digests.items()):
            raise ValueError(f"{name} v{version} differs after download.")
    print(f"{name}: version {version} {'already registered' if found else 'registered'} and verified, "
          f"{len(digests)} files.")


def download(registry, folder):
    """Fetch the newest version of every package for scripts.registry_inference. This uploads nothing."""
    listing = {}
    for name, *_ in [("aetherix_temperature_lstm",), *packages()]:
        versions = _quiet_sdk_call(lambda: registry.get_models(name))
        if not versions:
            print(f"{name}: not registered.")
            continue
        newest = max(versions, key=lambda model: model.version)
        target = folder / name
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        path = Path(_quiet_sdk_call(lambda: newest.download(str(target))))
        digests = path / "sha256.json"
        for file, digest in (json.loads(digests.read_text(encoding="utf-8")) if digests.exists() else {}).items():
            if sha256_file(path / file) != digest:
                raise ValueError(f"{name} v{newest.version} is damaged.")
        listing[name] = {"version": newest.version, "path": str(path), "metrics": newest.training_metrics,
                         "checked_by_sha256": digests.exists()}
        print(f"{name}: version {newest.version} downloaded.", flush=True)
    write_json_atomic(folder / "listing.json", listing)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("data", "air", "models", "download"))
    parser.add_argument("--confirm-write", action="store_true", help="Needed for every action except download.")
    parser.add_argument("--only", help="Register one package by name.")
    args = parser.parse_args()
    if args.action != "download" and not args.confirm_write:
        parser.error("Uploads need --confirm-write.")
    if args.action in ("data", "air"):
        sync = sync_hours if args.action == "data" else sync_air
        retry(lambda: sync(_quiet_sdk_call(_connect_to_project().get_feature_store)))
        return 0
    registry = _quiet_sdk_call(_connect_to_project().get_model_registry)
    if args.action == "download":
        download(registry, ROOT / "outputs/registry-check")
        return 0
    for name, files, metrics in packages():
        if args.only not in (None, name):
            continue
        try:
            register(registry, name, files, metrics)
        except DailyLimit:
            print(f"{name}: waits for the next run because today's upload limit is used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
