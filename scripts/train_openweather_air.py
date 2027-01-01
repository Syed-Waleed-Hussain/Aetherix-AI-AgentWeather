"""Train a PM2.5 forecast on OpenWeather's own air-pollution history.

This is an extra model. The live AQI forecast keeps its existing models.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn

from aetherix_weather.boosting import AnchoredBoosting
from aetherix_weather.config import LATITUDE, LONGITUDE
from aetherix_weather.current_providers import ProviderUnavailable, _fetch
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.modeling import _candidate_names, _fit_candidate, _metrics, chronological_split
from aetherix_weather.storage import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/openweather_air"
GASES = ("pm2_5", "pm10", "co", "no2", "o3", "so2")
HORIZONS = (1, 6, 12, 24)
MIN_IMPROVEMENT = 0.02  # The same margin as the daily weather models.


def fetch_history(session, start, end):
    key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if not key:
        raise ProviderUnavailable("openweather_missing_key")
    data = _fetch(session, "https://api.openweathermap.org/data/2.5/air_pollution/history",
                  {"lat": LATITUDE, "lon": LONGITUDE, "start": int(start.timestamp()),
                   "end": int(end.timestamp()), "appid": key}, "openweather")
    rows = [{"timestamp_utc": pd.Timestamp(row["dt"], unit="s", tz="UTC"),
             **{gas: row["components"].get(gas) for gas in GASES}} for row in data.get("list", [])]
    frame = pd.DataFrame(rows, columns=["timestamp_utc", *GASES]).drop_duplicates("timestamp_utc")
    frame[list(GASES)] = frame[list(GASES)].astype(float)
    # OpenWeather marks missing readings with negative values.
    frame[list(GASES)] = frame[list(GASES)].where(frame[list(GASES)] >= 0)
    return frame.sort_values("timestamp_utc").reset_index(drop=True)


def inputs(history):
    """Issue-time inputs only. Missing hours stay missing and are never filled."""
    grid = pd.date_range(history["timestamp_utc"].iloc[0], history["timestamp_utc"].iloc[-1], freq="h")
    frame = history.set_index("timestamp_utc").reindex(grid)
    X = frame[list(GASES)].copy()
    for lag in (1, 3, 6, 12, 23, 24, 48):
        X[f"pm2_5_lag_{lag}h"] = frame["pm2_5"].shift(lag)
    X["pm2_5_mean_24h"] = frame["pm2_5"].rolling(24, min_periods=18).mean()
    local = grid.tz_convert("Asia/Karachi")
    for name, angle in (("hour", local.hour / 24), ("day", (local.dayofyear - 1) / 365.25)):
        X[f"{name}_sin"], X[f"{name}_cos"] = np.sin(2 * np.pi * angle), np.cos(2 * np.pi * angle)
    return X, frame["pm2_5"]


def train(history, live=None):
    """Compare the candidates with the saved models on the validation period. The test period only reports."""
    X, pm = inputs(history)
    split = chronological_split(len(X))
    models, report = {}, []
    for horizon in HORIZONS:
        key = f"pm2_5|h{horizon:02}"
        target, naive = pm.shift(-horizon).to_numpy(), pm.shift(24 - horizon).to_numpy()
        usable = np.isfinite(target) & np.isfinite(naive) & pm.notna().to_numpy()
        position = np.arange(len(X))
        train_rows = position[usable & (position < split.train_end - horizon)]
        choose = position[usable & (position >= split.train_end) & (position < split.validation_end - horizon)]
        test = position[usable & (position >= split.validation_end)]
        fitted = {name: _fit_candidate(name, alpha, "us_aqi", X.iloc[train_rows], target[train_rows])
                  for name, alpha in _candidate_names("us_aqi")}
        fitted["boosting"] = AnchoredBoosting("pm2_5").fit(X.iloc[train_rows], target[train_rows])

        def score(model, rows):
            return _metrics("us_aqi", target[rows], np.maximum(model.predict(X.iloc[rows]), 0))

        scores = {name: score(model, choose)["mae"] for name, model in fitted.items()}
        best = min(scores, key=scores.get)
        current = (live or {}).get(key)
        current_score = None if current is None else score(current["model"], choose)["mae"]
        replaced = current is None or scores[best] < current_score * (1 - MIN_IMPROVEMENT)
        models[key] = {"name": best, "model": fitted[best]} if replaced else current
        report.append({"horizon": horizon, "model": models[key]["name"], "replaced": replaced,
                       "train_rows": len(train_rows), "test_rows": len(test),
                       "validation_mae": scores[best] if replaced else current_score,
                       "previous_validation_mae": current_score, "candidate_validation_mae": scores,
                       "test": score(models[key]["model"], test),
                       "seasonal_naive_test": _metrics("us_aqi", target[test], naive[test])})
    return models, report


def saved_models():
    path = OUT / "models.joblib"
    report = json.loads((OUT / "report.json").read_text(encoding="utf-8")) if path.exists() else {}
    if report.get("scikit_learn_version") != sklearn.__version__:
        return None
    if report["models_sha256"] != sha256_file(path):
        raise ValueError("The saved PM2.5 models do not match their report.")
    return joblib.load(path)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", interpolate=False)
    end = pd.Timestamp.now(tz="UTC").floor("h")
    with requests.Session() as session:
        history = fetch_history(session, pd.Timestamp("2024-11-14T19:00Z"), end)
    OUT.mkdir(parents=True, exist_ok=True)
    history.to_csv(OUT / "history.csv", index=False)
    models, report = train(history, saved_models())
    result = {
        "source": "OpenWeather Air Pollution History API", "target": "pm2_5_ug_m3", "rows": len(history),
        "expected_hours": len(pd.date_range(history["timestamp_utc"].iloc[0], history["timestamp_utc"].iloc[-1], freq="h")),
        "first_hour_utc": history["timestamp_utc"].iloc[0].isoformat(),
        "last_hour_utc": history["timestamp_utc"].iloc[-1].isoformat(),
        "data_sha256": sha256_file(OUT / "history.csv"), "scikit_learn_version": sklearn.__version__,
        "horizons": report}
    write_json_atomic(OUT / "latest_check.json", result)
    # Unchanged models keep their files, so the registry gets no new version.
    if any(row["replaced"] for row in report):
        joblib.dump(models, OUT / "models.joblib", compress=("xz", 3))
        write_json_atomic(OUT / "report.json", result | {"models_sha256": sha256_file(OUT / "models.joblib")})
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
