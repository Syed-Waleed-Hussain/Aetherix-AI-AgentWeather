"""Compare boosting with the original models on the original chronological split.

The validation period decides, with the daily training margin. The test period only reports.
"""

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aetherix_weather.agent_forecast import LocalForecastSource
from aetherix_weather.modeling import chronological_split
from scripts.train_daily import MIN_IMPROVEMENT, bounded, fit

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("temperature_c", "relative_humidity_percent", "precipitation_mm", "wind_speed_kmh", "uv_index", "us_aqi")
HIGH_HUMIDITY = 90


def scores(actual, predicted):
    error = predicted - actual
    spread = np.sum((actual - actual.mean()) ** 2)
    return {"mae": np.abs(error).mean(), "rmse": np.sqrt(np.mean(error ** 2)),
            "r2": 1 - np.sum(error ** 2) / spread if spread else np.nan}


def compare(metric, horizon, X, values, live, selection):
    count = len(values)
    split = chronological_split(count)
    target, naive = np.roll(values, -horizon), np.roll(values, 24 - horizon)
    train = np.arange(0, split.train_end - horizon)
    validation = np.arange(split.train_end, split.validation_end - horizon)
    test = live["position"].to_numpy()
    model = fit("boosting", None, metric, X.iloc[train], target[train])
    choose = scores(target[validation], bounded(metric, model.predict(X.iloc[validation])))["mae"]
    baseline = scores(target[validation], naive[validation])["mae"]
    predicted = {"live": live["prediction"].to_numpy(), "boosting": bounded(metric, model.predict(X.iloc[test])),
                 "naive": naive[test]}
    row = {"metric": metric, "horizon": horizon, "live_model": selection["selected_model"], "test_rows": len(test),
           "validation_mae_live": selection["validation_score"], "validation_mae_boosting": choose,
           "validation_mae_naive": baseline,
           "boosting_selected": choose < selection["validation_score"] * (1 - MIN_IMPROVEMENT) and choose < baseline}
    for name, prediction in predicted.items():
        row |= {f"test_{key}_{name}": value for key, value in scores(target[test], prediction).items()}
        if metric == "relative_humidity_percent":
            alarm, event = prediction >= HIGH_HUMIDITY, target[test] >= HIGH_HUMIDITY
            row |= {f"high_humidity_hits_{name}": int((alarm & event).sum()),
                    f"high_humidity_false_{name}": int((alarm & ~event).sum()),
                    f"high_humidity_missed_{name}": int((~alarm & event).sum())}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/boosting_evaluation.csv")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    source = LocalForecastSource(ROOT)
    frame = source.frame
    X = frame.reindex(columns=source.selections["temperature_c", 24]["feature_columns"]).astype(float)
    saved = pd.read_csv(source.baselines / "test_predictions.csv",
                        usecols=["metric", "forecast_horizon_hours", "issue_time_utc", "prediction"])
    saved["position"] = pd.to_datetime(saved["issue_time_utc"], utc=True).map(
        pd.Series(frame.index, index=frame["_timestamp_utc"]))
    live = dict(tuple(saved.groupby(["metric", "forecast_horizon_hours"])))
    rows = joblib.Parallel(n_jobs=args.jobs)(
        joblib.delayed(compare)(m, h, X, frame[m].to_numpy(dtype=float), live[m, h], source.selections[m, h])
        for m in METRICS for h in range(1, 25))
    table = pd.DataFrame(rows)
    table.round(5).to_csv(args.out, index=False)
    for metric, group in table.groupby("metric", sort=False):
        chosen = group.loc[group["boosting_selected"]]
        change = 100 * (chosen["test_mae_boosting"] / chosen["test_mae_live"] - 1)
        print(f"{metric}: selected at {len(chosen)} of 24 hours {list(chosen['horizon'])}. "
              f"Test MAE change there: {change.mean():.1f}% on average, worst {change.max():.1f}%.")


if __name__ == "__main__":
    main()
