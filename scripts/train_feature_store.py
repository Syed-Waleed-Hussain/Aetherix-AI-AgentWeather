"""Bounded Feature Store refresh for all forecast scopes."""

import argparse
import hashlib
import json
import os
from time import monotonic
from threadpoolctl import threadpool_limits
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn

from aetherix_weather.agent_forecast import LocalForecastSource, UNITS, prediction
from aetherix_weather.cloud_events import _connect_to_project, _quiet_sdk_call, read_events
from aetherix_weather.dataset import RAIN_OCCURRENCE_THRESHOLD_MM
from aetherix_weather.quota import reserve
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.model_registry import feature_schema_hash
from aetherix_weather.modeling import _candidate_predictions, _fit_candidate, _metrics, _selection_metric, seasonal_naive_values
from aetherix_weather.storage import write_json_atomic
from dashboard.data import read_object

ROOT = Path(__file__).resolve().parents[1]
METRIC = "temperature_c"
HORIZON = 24
MIN_TRAIN = 48
MIN_VALIDATION = 24
MAX_ROWS = 24 * 30
REGISTRY_NAME = "aetherix_weather_refresh"


def candidate(source, records, active, metric=METRIC, horizon=HORIZON):
    rows = sorted(records, key=lambda row: row["timestamp_utc"])[-MAX_ROWS:]
    if len(rows) < MIN_TRAIN + MIN_VALIDATION + 2 * horizon:
        return {"status": "insufficient_new_rows"}, None
    original = source.selections[metric, horizon]
    columns = original["feature_columns"]
    if getattr(source, "manifest", None) is not None:
        champion = source.manifest.get((metric, horizon), {})
        if (champion.get("model_name") != original["selected_model"]
                or champion.get("feature_schema_sha256") != feature_schema_hash(columns)
                or champion.get("metric") != _selection_metric(metric)
                or champion.get("dataset_sha256") != source.dataset_hash):
            return {"status": "incompatible_champion"}, None
    issue_times = pd.to_datetime([row["timestamp_utc"] for row in rows], utc=True)
    if not issue_times.is_unique or not issue_times.is_monotonic_increasing:
        raise ValueError("Refresh input must have one feature row per UTC hour.")
    cutoff = issue_times[-1]
    if active and cutoff <= pd.Timestamp(active["last_observed_utc"]):
        return {"status": "no_new_data"}, None
    column = "precipitation_mm" if metric == "rain_occurred" else metric
    provider = "aqicn" if metric == "us_aqi" else "openweather"
    # Match exact valid hours even across collection outages.
    truth = {stamp: row[column] for stamp, row in zip(issue_times, rows)
             if row.get("field_sources", {}).get(column) == provider and pd.notna(row.get(column))}
    if metric == "us_aqi":
        stations = {row.get("field_lineage", {}).get(column, {}).get("station_id")
                    for row in rows if row.get("field_sources", {}).get(column) == provider}
        if len(stations) != 1 or None in stations:
            return {"status": "unverified_station_continuity"}, None
    if not truth:
        return {"status": "no_observed_temperature_targets" if metric == METRIC else "no_observed_targets"}, None
    times = issue_times + np.timedelta64(horizon, "h")
    target = np.array([truth.get(stamp, np.nan) for stamp in times], dtype=float)
    valid = np.isfinite(target) & np.asarray([pd.notna(row.get(column)) for row in rows])
    direction = metric == "wind_direction_degrees"
    if direction:
        target = components(target)
    elif metric == "rain_occurred":
        target = (target > RAIN_OCCURRENCE_THRESHOLD_MM).astype(float)
    split = issue_times[int(len(rows) * 0.7)]
    train = np.flatnonzero(valid & (times < split))
    previous = pd.Timestamp(active["last_observed_utc"] if active else source.frame["_timestamp_utc"].iloc[-1])
    validation = np.flatnonzero(valid & (issue_times >= split) & (issue_times > previous))
    if len(train) < MIN_TRAIN or len(validation) < MIN_VALIDATION:
        return {"status": "insufficient_unseen_observed_targets", "train": len(train),
                "validation": len(validation)}, None
    if column == "precipitation_mm" and any(len(np.unique(target[idx] > 0)) < 2 for idx in (train, validation)):
        return {"status": "insufficient_wet_and_dry_labels"}, None
    frame = pd.DataFrame(rows)
    frame["_timestamp_utc"] = issue_times
    X = frame.reindex(columns=columns).astype(float)
    if active:
        estimator, _ = source.refresh_for(metric, horizon)
        incumbent = _candidate_predictions(estimator, metric, X.iloc[validation])
    elif original.get("selected_model") == "seasonal_naive":
        incumbent = seasonal_naive_values(frame, validation, horizon, metric)
        if direction:
            incumbent = components(incumbent)
    elif original.get("selected_model"):
        estimator = source.estimators[f"{metric}|h{horizon:02}"]
        if list(estimator.feature_names_in_) != columns:
            raise ValueError("Incompatible incumbent.")
        incumbent = _candidate_predictions(estimator, metric, X.iloc[validation])
    else:
        incumbent = np.array([source._forecast_value(metric, horizon, int(i), original, frame)
                              for i in validation])
        if direction:
            incumbent = components(incumbent)
    same = np.isfinite(incumbent).all(axis=1) if direction else np.isfinite(incumbent)
    if direction:
        same &= np.linalg.norm(incumbent, axis=1) >= 1e-10
    validation, incumbent = validation[same], incumbent[same]
    if len(validation) < MIN_VALIDATION or (column == "precipitation_mm"
                                            and len(np.unique(target[validation] > 0)) < 2):
        return {"status": "insufficient_matched_predictions"}, None
    actual = target[validation]
    score = _selection_metric(metric)

    def evaluate(values):
        if not direction:
            values = np.asarray([prediction(metric, horizon, cutoff, float(v), {})["value"] for v in values])
        return _metrics(metric, actual, values)

    reference = evaluate(incumbent)
    best, best_estimator = reference[score], None
    summary = {"status": "retained_incumbent", "train": len(train), "validation": len(validation),
               "validation_timestamps_sha256": hashlib.sha256(issue_times[validation].asi8.tobytes()).hexdigest(),
               "selection_metric": score, "last_observed_utc": cutoff.isoformat(),
               "incumbent_metrics": reference, "candidates": {}}
    options = ([("random_forest_classifier", None)] if metric == "rain_occurred"
               else [("ridge_alpha_1", 1.0), ("random_forest", None)])
    for name, alpha in options:
        estimator = _fit_candidate(name, alpha, metric, X.iloc[train], target[train])
        values = _candidate_predictions(estimator, metric, X.iloc[validation])
        if direction and (np.linalg.norm(values, axis=1) < 1e-10).any():
            continue
        scores = evaluate(values)
        summary["candidates"][name] = scores
        if scores[score] < best:
            best, best_estimator = scores[score], estimator
            summary.update(status="validated_candidate", model=name, validation_score=best)
    summary.update(feature_schema_sha256=feature_schema_hash(columns), feature_columns=columns,
                   metric=metric, horizon=horizon, source_dataset_sha256=source.dataset_hash,
                   training_rows_sha256=hashlib.sha256(
                       json.dumps([metric, horizon, [rows[i] for i in train], target[train].tolist()],
                                  sort_keys=True, allow_nan=False).encode()
                   ).hexdigest(), scikit_learn_version=sklearn.__version__)
    return summary, best_estimator


def components(degrees):
    radians = np.radians(degrees)
    return np.column_stack((np.sin(radians), np.cos(radians)))


def register_and_activate(registry, output, report, estimator, *, authorized=False):
    if not authorized:
        raise PermissionError("Registry activation requires explicit authorization.")
    score = report["selection_metric"]
    if (report["status"] != "validated_candidate" or score != _selection_metric(report["metric"])
            or report["validation"] < MIN_VALIDATION or not report["validation_timestamps_sha256"]
            or not 0 <= report["validation_score"] < report["incumbent_metrics"][score]
            or report["candidates"][report["model"]][score] != report["validation_score"]):
        raise ValueError("Missing comparable validation improvement.")
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        artifact = stage / "candidate.joblib"
        joblib.dump(estimator, artifact)
        digest = sha256_file(artifact)
        receipt = report | {"artifact_sha256": digest, "artifact": f"{digest}.joblib"}
        write_json_atomic(stage / "metadata.json", receipt)
        fingerprint = sha256_file(stage / "metadata.json")
        versions = _quiet_sdk_call(lambda: registry.get_models(REGISTRY_NAME))
        model = next((item for item in versions if fingerprint in (item.description or "")), None)
        if model is None:
            reserve(sum(p.stat().st_size for p in stage.iterdir()), 1)
            model = _quiet_sdk_call(lambda: registry.python.create_model(
                REGISTRY_NAME, description=f"{report['metric']} +{report['horizon']}h receipt {fingerprint}",
                metrics={f"validation_{score}": report["validation_score"]},
            ).save(str(stage)))
        with TemporaryDirectory(dir=output) as download:
            remote = _quiet_sdk_call(lambda: registry.get_model(REGISTRY_NAME, version=model.version))
            folder = Path(_quiet_sdk_call(lambda: remote.download(download)))
            if sha256_file(folder / "candidate.joblib") != digest:
                raise ValueError("Registry artifact digest differs from the validated artifact.")
            if sha256_file(folder / "metadata.json") != fingerprint:
                raise ValueError("Registry validation receipt digest differs.")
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
            if (recent.get("mode") != "current" or not recent.get("issue_utc")
                    or not timedelta(0) <= datetime.now(timezone.utc) - datetime.fromisoformat(
                        recent["issue_utc"]) < timedelta(hours=2)
                    or not recent.get("drift", {}).get("retraining_review_requested")):
                print("No performance-drift retraining trigger.")
                return 0
        reserve(0, 1)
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
            if not (pd.Timestamp(hour) <= pd.Timestamp(vintage) < pd.Timestamp(hour) + pd.Timedelta(hours=1)
                    and pd.Timestamp(vintage) <= pd.Timestamp.now(tz="UTC")):
                continue
            key = (vintage, event_id)
            if hour not in by_hour or key < by_hour[hour][0]:
                by_hour[hour] = (key, row)
        source = LocalForecastSource(ROOT)
        scopes = [(m, h) for h in range(1, 25) for m in UNITS]
        if args.trigger == "drift":
            affected = {(v["metric"], v["horizon"]) for v in recent["drift"]["affected_models"]}
            scopes = [scope for scope in scopes if scope in affected]
        checkpoint = output / f"{args.trigger}-cursor.json"
        cursor = read_object(checkpoint).get("next", 0)
        records = [entry[1] for entry in by_hour.values()]
        deadline = monotonic() + (240 if args.trigger == "daily" else 60)
        promotions = 0
        with threadpool_limits(limits=1):
            for offset in range(len(scopes)):
                if monotonic() >= deadline or promotions >= 2:
                    break
                index = (cursor + offset) % len(scopes)
                metric, horizon = scopes[index]
                folder = source.scope_path(metric, horizon)
                folder.mkdir(parents=True, exist_ok=True)
                active = source.refresh_for(metric, horizon)
                report, estimator = candidate(source, records, active[1] if active else {}, metric, horizon)
                if estimator is not None:
                    register_and_activate(_quiet_sdk_call(project.get_model_registry), folder, report, estimator,
                                          authorized=args.execute_cloud and args.confirm_write)
                    report["status"] = "registered_and_activated"
                    promotions += 1
                write_json_atomic(folder / "last-evaluation.json", report)
                write_json_atomic(checkpoint, {"next": (index + 1) % len(scopes)})
                print(json.dumps({"metric": metric, "horizon": horizon, "status": report["status"]}))
        return 0
    except Exception as exc:
        print(f"Feature Store refresh failed ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
