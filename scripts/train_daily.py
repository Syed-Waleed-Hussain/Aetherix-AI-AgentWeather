"""Retrain every forecast model on the newest history and keep only proven improvements.

The last 28 days are never used for fitting. The first 14 of them choose a candidate.
The final 14 decide whether it replaces the model that is live now.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from aetherix_weather.agent_forecast import LocalForecastSource, UNITS
from aetherix_weather.boosting import AnchoredBoosting
from aetherix_weather.dataset import RAIN_OCCURRENCE_THRESHOLD_MM
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.model_registry import feature_schema_hash
from aetherix_weather.modeling import (_candidate_names, _candidate_predictions, _direction_components,
                                       _fit_candidate, _metrics, _selection_metric)
from aetherix_weather.storage import write_json_atomic
from aetherix_weather.training_hours import append_recent, baseline_hours, feature_frame, validate_hours

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 14 * 24
MIN_IMPROVEMENT = 0.02  # Smaller gains are usually noise on a two-week window.
MIN_WET_HOURS = 24  # A few rainy hours cannot show that a rain model is better.


def series(frame, metric):
    if metric == "rain_occurred":
        return (frame["precipitation_mm"] > RAIN_OCCURRENCE_THRESHOLD_MM).astype(float)
    return frame[metric].astype(float)


def bounded(metric, values):
    if metric == "wind_direction_degrees":
        return values
    top = {"relative_humidity_percent": 100.0, "rain_occurred": 1.0}.get(metric, np.inf)
    return np.clip(values, -np.inf if metric == "temperature_c" else 0.0, top)


def windows(count, horizon):
    """Purge each boundary by the horizon, so no target falls inside the next window."""
    choose, decide = count - 2 * WINDOW, count - WINDOW
    if choose < 90 * 24:
        raise ValueError("Not enough history for daily training.")
    return np.arange(0, choose - horizon), np.arange(choose, decide - horizon), np.arange(decide, count - horizon)


def candidates(metric):
    """Every model family that competes for a scope. The replacement rule is the same for all."""
    boosting = [] if metric in ("rain_occurred", "wind_direction_degrees") else [("boosting", None)]
    return _candidate_names(metric) + boosting


def fit(name, alpha, metric, X, target):
    if name == "boosting":
        return AnchoredBoosting(None if metric == "precipitation_mm" else metric).fit(X, target)
    return _fit_candidate(name, alpha, metric, X, target)


def evaluate_scope(metric, horizon, X, values, incumbent):
    """Return the comparison report and, only when it wins, the fitted replacement."""
    train, choose, decide = windows(len(values), horizon)
    direction = metric == "wind_direction_degrees"
    target, naive = np.roll(values, -horizon), np.roll(values, 24 - horizon)
    if direction:
        target, naive = _direction_components(target), _direction_components(naive)
    score = _selection_metric(metric)
    report = {"metric": metric, "horizon": horizon, "selection_metric": score, "train": len(train),
              "selection_rows": len(choose), "validation": len(decide)}
    if metric in ("precipitation_mm", "rain_occurred") and any(
            min((target[index] > 0).sum(), (target[index] == 0).sum()) < MIN_WET_HOURS
            for index in (train, choose, decide)):
        return report | {"status": "insufficient_wet_and_dry_hours"}, None

    def loss(prediction, index):
        return _metrics(metric, target[index], bounded(metric, prediction))[score]

    fitted, scores = {}, {}
    for name, alpha in candidates(metric):
        fitted[name] = fit(name, alpha, metric, X.iloc[train], target[train])
        scores[name] = loss(_candidate_predictions(fitted[name], metric, X.iloc[choose]), choose)
    best = min(scores, key=scores.get)
    candidate = loss(_candidate_predictions(fitted[best], metric, X.iloc[decide]), decide)
    baseline = loss(naive[decide], decide)
    current = baseline if incumbent is None else loss(
        _candidate_predictions(incumbent, metric, X.iloc[decide]), decide)
    report.update(model=best, selection_scores=scores, validation_score=candidate,
                  incumbent_score=current, seasonal_naive_score=baseline)
    won = candidate < current * (1 - MIN_IMPROVEMENT) and candidate < baseline
    report["status"] = "replaced" if won else "kept_current_model"
    return report, fitted[best] if won else None


def activate(source, report, estimator, columns, last_observed, rows_hash):
    folder = source.scope_path(report["metric"], report["horizon"])
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / "candidate.tmp"
    joblib.dump(estimator, staged, compress=("xz", 3))
    digest = sha256_file(staged)
    staged.replace(folder / f"{digest}.joblib")
    write_json_atomic(folder / "active.json", report | {
        "artifact": f"{digest}.joblib", "artifact_sha256": digest, "registry_version": None,
        "feature_schema_sha256": feature_schema_hash(columns), "source_dataset_sha256": source.dataset_hash,
        "training_rows_sha256": rows_hash, "last_observed_utc": last_observed,
        "scikit_learn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    source.refreshes.pop((report["metric"], report["horizon"]), None)
    if source.refresh_for(report["metric"], report["horizon"]) is None:
        raise ValueError("The new model could not be loaded back.")
    for old in folder.glob("*.joblib"):
        if old.name != f"{digest}.joblib":
            old.unlink()


def train(root, hours, scopes, jobs):
    source = LocalForecastSource(root)
    frame = feature_frame(hours)
    columns = source.selections["temperature_c", 24]["feature_columns"]
    if any(row["feature_columns"] != columns for row in source.selections.values()):
        raise ValueError("Models no longer share one feature schema.")
    X = frame.reindex(columns=columns).astype(float)

    def incumbent(metric, horizon):
        active = source.refresh_for(metric, horizon)
        if active:
            return active[0]
        if source.selections[metric, horizon]["selected_model"] == "seasonal_naive":
            return None
        return source.estimators[f"{metric}|h{horizon:02}"]

    results = joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(evaluate_scope)(m, h, X, series(frame, m).to_numpy(), incumbent(m, h)) for m, h in scopes)
    last = frame["_timestamp_utc"].iloc[-1].isoformat()
    rows_hash = hashlib.sha256(hours.to_csv(index=False).encode()).hexdigest()
    for report, estimator in results:
        if estimator is not None:
            activate(source, report, estimator, columns, last, rows_hash)
    return {"trained_at_utc": datetime.now(timezone.utc).isoformat(), "rows": len(hours),
            "first_hour_utc": hours["timestamp_utc"].iloc[0], "last_hour_utc": last,
            "training_rows_sha256": rows_hash, "scopes": [report for report, _ in results]}


def drift_scopes(feed_path):
    drift = json.loads(feed_path.read_text(encoding="utf-8"))["run"]["drift"]
    return [(row["metric"], row["horizon"]) for row in drift.get("affected_models", [])]


def summary(result):
    counts = pd.Series([row["status"] for row in result["scopes"]]).value_counts().to_dict()
    lines = [f"Trained on {result['rows']} hours up to {result['last_hour_utc']}. {counts}", "",
             "| Metric | Hour | New model | Current error | New error |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r['metric']} | {r['horizon']} | {r['model']} | {r['incumbent_score']:.4f} | "
              f"{r['validation_score']:.4f} |" for r in result["scopes"] if r["status"] == "replaced"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trigger", choices=("daily", "drift"), default="daily")
    parser.add_argument("--hours", type=Path, help="Training hours read from Hopsworks. Default: the local baseline.")
    parser.add_argument("--feed", type=Path, help="Published forecast with the drift result.")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    scopes = [(m, h) for m in UNITS for h in range(1, 25)]
    if args.trigger == "drift":
        if args.feed is None:
            parser.error("Drift training needs --feed.")
        scopes = [scope for scope in drift_scopes(args.feed) if scope in scopes]
        if not scopes:
            print("No model needs drift training.")
            return 0
    if args.hours:
        hours = validate_hours(pd.read_csv(args.hours))
    else:
        hours = append_recent(baseline_hours(ROOT))
    result = train(ROOT, hours, scopes, args.jobs)
    result.update(trigger=args.trigger, data_source="hopsworks" if args.hours else "baseline_and_open_meteo")
    write_json_atomic(ROOT / "outputs/training/latest.json", result)
    print(summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
