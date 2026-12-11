"""Bounded Feature Store refresh for the 24-hour temperature champion."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn

from aetherix_weather.agent_forecast import LocalForecastSource
from aetherix_weather.cloud_events import _connect_to_project, _quiet_sdk_call, read_events
from aetherix_weather.dataset import create_targets
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.model_registry import feature_schema_hash
from aetherix_weather.modeling import _fit_candidate, _metrics, _target_values
from aetherix_weather.storage import write_json_atomic
from dashboard.data import read_object

ROOT = Path(__file__).resolve().parents[1]
METRIC = "temperature_c"
HORIZON = 24
MIN_TRAIN = 48
MIN_VALIDATION = 24
MAX_ROWS = 24 * 30
REGISTRY_NAME = "aetherix_weather_refresh"


def candidate(source, records, active):
    # Only timestamped actual temperature is eligible as ground truth.
    rows = sorted(records, key=lambda row: row["timestamp_utc"])[-MAX_ROWS:]
    if len(rows) < MIN_TRAIN + MIN_VALIDATION + 2 * HORIZON:
        return {"status": "insufficient_new_rows"}, None
    original = source.selections[(METRIC, HORIZON)]
    columns = original["feature_columns"]
    issue_times = pd.to_datetime([row["timestamp_utc"] for row in rows], utc=True)
    if not issue_times.is_unique or not issue_times.is_monotonic_increasing:
        raise ValueError("Refresh input must have one feature row per UTC hour.")
    cutoff = issue_times[-1]
    if active and cutoff <= pd.Timestamp(active["last_observed_utc"]):
        return {"status": "no_new_data"}, None
    split = int(len(rows) * 0.7)
    actual_rows = [
        row if row.get("field_sources", {}).get(METRIC) == "openweather" else {**row, METRIC: None}
        for row in rows
    ]
    mature = pd.DataFrame(create_targets(actual_rows))
    if "target_temperature_h24" not in mature:
        return {"status": "no_observed_temperature_targets"}, None
    target, valid = _target_values(mature, METRIC, HORIZON)
    times = issue_times + pd.Timedelta(HORIZON, unit="h")
    valid &= np.asarray([pd.notna(row.get(METRIC)) for row in rows])
    train = np.flatnonzero(valid & (times < issue_times[split]))
    next_validation = pd.Timestamp(active["last_observed_utc"] if active else source.frame["_timestamp_utc"].iloc[-1])
    validation = np.flatnonzero(valid & (issue_times >= issue_times[split]) & (issue_times > next_validation))
    if len(train) < MIN_TRAIN or len(validation) < MIN_VALIDATION:
        return {"status": "insufficient_unseen_observed_targets", "train": len(train),
                "validation": len(validation)}, None
    frame = pd.DataFrame(rows)
    X = frame.reindex(columns=columns).astype(float)
    if active:
        estimator, _ = source.refresh
        incumbent = estimator.predict(X.iloc[validation])
    else:
        incumbent = np.array([source._forecast_value(METRIC, HORIZON, int(index), original, frame)
                              for index in validation])
    same = np.isfinite(incumbent)
    validation, incumbent = validation[same], incumbent[same]
    if len(validation) < MIN_VALIDATION:
        return {"status": "insufficient_matched_predictions"}, None
    actual = target[validation]
    reference = _metrics(METRIC, actual, incumbent)
    best, best_estimator = reference["mae"], None
    summary = {"status": "retained_incumbent", "train": len(train), "validation": len(validation),
               "validation_timestamps_sha256": hashlib.sha256(issue_times[validation].asi8.tobytes()).hexdigest(),
               "last_observed_utc": cutoff.isoformat(), "incumbent_metrics": reference, "candidates": {}}
    for name, alpha in (("ridge_alpha_1", 1.0), ("random_forest", None)):
        estimator = _fit_candidate(name, alpha, METRIC, X.iloc[train], target[train])
        scores = _metrics(METRIC, actual, estimator.predict(X.iloc[validation]))
        summary["candidates"][name] = scores
        if scores["mae"] < best:
            best, best_estimator = scores["mae"], estimator
            summary.update(status="validated_candidate", model=name, validation_score=best)
    summary.update(feature_schema_sha256=feature_schema_hash(columns), feature_columns=columns,
                   metric=METRIC, horizon=HORIZON, source_dataset_sha256=source.dataset_hash,
                   training_rows_sha256=hashlib.sha256(
                       json.dumps([rows[i] for i in train], sort_keys=True, allow_nan=False).encode()
                   ).hexdigest(), scikit_learn_version=sklearn.__version__)
    return summary, best_estimator


def register_and_activate(registry, output, report, estimator, *, authorized=False):
    if not authorized:
        raise PermissionError("Registry activation requires explicit authorization.")
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        artifact = stage / "candidate.joblib"
        joblib.dump(estimator, artifact)
        digest = sha256_file(artifact)
        receipt = report | {"artifact_sha256": digest, "artifact": f"{digest}.joblib"}
        write_json_atomic(stage / "metadata.json", receipt)
        versions = _quiet_sdk_call(lambda: registry.get_models(REGISTRY_NAME))
        model = next((item for item in versions if digest in (item.description or "")), None)
        if model is None:
            model = _quiet_sdk_call(lambda: registry.python.create_model(
                REGISTRY_NAME, description=f"24h temperature refresh SHA-256 {digest}",
                metrics={"validation_mae": report["validation_score"]},
            ).save(str(stage)))
        with TemporaryDirectory(dir=output) as download:
            remote = _quiet_sdk_call(lambda: registry.get_model(REGISTRY_NAME, version=model.version))
            folder = Path(_quiet_sdk_call(lambda: remote.download(download)))
            if sha256_file(folder / "candidate.joblib") != digest:
                raise ValueError("Registry artifact digest differs from the validated artifact.")
        os.replace(artifact, output / receipt["artifact"])
        write_json_atomic(output / "active.json", receipt | {"registry_version": model.version})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-training", action="store_true", required=True)
    parser.add_argument("--execute-cloud", action="store_true", required=True)
    parser.add_argument("--confirm-write", action="store_true", required=True)
    parser.add_argument("--trigger", choices=("daily", "drift"), default="daily")
    args = parser.parse_args()
    output = ROOT / "outputs/model_refresh"
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.trigger == "drift":
            recent = read_object(ROOT / "outputs/pipeline/last-hourly.json").get("state", {})
            if not recent.get("drift", {}).get("retraining_review_requested"):
                print("No performance-drift retraining trigger.")
                return 0
        project = _connect_to_project()
        events = read_events(_quiet_sdk_call(project.get_feature_store), "processed_features",
                             datetime.now(timezone.utc) - timedelta(days=30))
        by_hour = {}
        for event_id, row in events:
            if not row.get("field_sources"):
                continue
            # Prefer the earliest published feature vintage for a historical issue.
            vintage = row.get("feature_generated_at_utc")
            if not vintage:
                continue
            hour = row["timestamp_utc"]
            if pd.Timestamp(vintage) >= pd.Timestamp(hour) + pd.Timedelta(hours=1):
                continue
            key = (vintage, event_id)
            if hour not in by_hour or key < by_hour[hour][0]:
                by_hour[hour] = (key, row)
        source = LocalForecastSource(ROOT)
        report, estimator = candidate(source, [entry[1] for entry in by_hour.values()],
                                      read_object(output / "active.json"))
        if estimator is not None:
            register_and_activate(_quiet_sdk_call(project.get_model_registry), output, report, estimator,
                                  authorized=args.execute_cloud and args.confirm_write)
            report["status"] = "registered_and_activated"
        write_json_atomic(output / "last-evaluation.json", report)
        print(json.dumps({"status": report["status"]}))
        return 0
    except Exception as exc:
        print(f"Feature Store refresh failed ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
