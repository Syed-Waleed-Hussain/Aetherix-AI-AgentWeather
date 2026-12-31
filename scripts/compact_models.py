"""Export the trained models as small files for the Model Registry.

The fitted statsmodels files are about 1.5 GB each because they keep every filter state.
The parameters and training series are enough to rebuild them. The scikit-learn models are
only compressed.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.statistical import load_sarimax_artifact
from aetherix_weather.storage import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("temperature", "relative_humidity_pilot", "wind_speed_pilot", "us_aqi_pilot", "uv_nonseasonal_pilot")
OUT = ROOT / "artifacts/sarimax_compact"


def classical():
    """Write one file per metric, so each fits the daily upload limit."""
    folder = ROOT / "artifacts/classical_compact"
    folder.mkdir(parents=True, exist_ok=True)
    models = joblib.load(ROOT / "artifacts/day3_5/selected_models.joblib")
    row = pd.DataFrame(np.ones((1, len(models["temperature_c|h24"].feature_names_in_))),
                       columns=models["temperature_c|h24"].feature_names_in_)
    for metric in sorted({key.split("|")[0] for key in models}):
        chosen = {key: model for key, model in models.items() if key.split("|")[0] == metric}
        target = folder / f"{metric}.joblib"
        joblib.dump(chosen, target, compress=3)
        copy = joblib.load(target)
        if set(copy) != set(chosen) or any(
                not np.array_equal(copy[key].predict(row), model.predict(row)) for key, model in chosen.items()):
            raise ValueError(f"The compressed {metric} models differ.")
        print(metric, len(copy), "models,", target.stat().st_size, "bytes, same predictions", flush=True)


def sarimax():
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    for name in FOLDERS:
        folder = ROOT / "artifacts/day4a" / name
        meta = json.loads((folder / "statistical_metadata.json").read_text(encoding="utf-8"))
        source, = folder.glob("*.joblib")
        if sha256_file(source) != meta["model_artifact_sha256"]:
            raise ValueError(f"{name} does not match its training record.")
        fitted = load_sarimax_artifact(source)
        expected = np.asarray(fitted.get_forecast(24).predicted_mean)
        path = OUT / f"{meta['metric']}.joblib"
        joblib.dump({"format_version": 1, "config": meta["config"], "params": np.asarray(fitted.params),
                     "training_observations": np.asarray(fitted.model.endog).reshape(-1)}, path, compress=3)
        del fitted
        rebuilt = np.asarray(load_sarimax_artifact(path).get_forecast(24).predicted_mean)
        if not np.allclose(rebuilt, expected, rtol=1e-6, atol=1e-6):
            raise ValueError(f"{name} does not rebuild the same forecast.")
        scores = pd.read_csv(folder / "statistical_evaluation.csv")
        row = scores[(scores["split"] == "test") & (scores["horizon_hours"] == 24)
                     & scores["model"].str.startswith("sarimax")].iloc[0]
        models.append({"metric": meta["metric"], "file": path.name, "sha256": sha256_file(path),
                       "original_sha256": meta["model_artifact_sha256"], "config": meta["config"],
                       "test_mae_h24": float(row["mae"]), "test_rows": int(row["n"])})
        print(meta["metric"], path.stat().st_size, "bytes, same forecast", flush=True)
    write_json_atomic(OUT / "report.json", {"models": models})


if __name__ == "__main__":
    classical()
    sarimax()
