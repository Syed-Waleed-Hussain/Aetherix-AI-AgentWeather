"""Load the model packages downloaded from Hopsworks and forecast with each of them.

Run `scripts.hopsworks_training download` in the Hopsworks environment first.
"""

import json
from pathlib import Path

import joblib
import numpy as np

from aetherix_weather.agent_forecast import LocalForecastSource
from aetherix_weather.hopsworks_features import sha256_file

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "outputs/registry-check"


def finite(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("The downloaded model did not return valid numbers.")
    return values


def check(name, path, source):
    """Return the number of models that produced a forecast. Served models must match the local copy."""
    row = source.frame.iloc[[-1]].reindex(
        columns=source.selections["temperature_c", 24]["feature_columns"]).astype(float)
    if name == "aetherix_temperature_lstm":
        import torch
        from aetherix_weather.lstm import TemperatureLSTM
        file = next(path.rglob("lstm_checkpoint.pt"))
        # A checkpoint can run code when it is opened, so it must be the one trained here.
        if sha256_file(file) != sha256_file(ROOT / "artifacts/day4b/lstm_checkpoint.pt"):
            raise ValueError("The checkpoint differs from the local one.")
        weights = torch.load(file, map_location="cpu", weights_only=False)["model_state_dict"]
        inputs = weights["lstm.weight_ih_l0"].shape[1]
        model = TemperatureLSTM(inputs)
        model.load_state_dict(weights)
        model.eval()
        with torch.no_grad():
            finite(model(torch.zeros(1, 24, inputs)).numpy())
        return 1
    if name == "aetherix_sarimax_models":
        from aetherix_weather.statistical import load_sarimax_artifact
        files = sorted(path.glob("*.joblib"))
        for file in files:
            finite(load_sarimax_artifact(file).get_forecast(24).predicted_mean)
        return len(files)
    if name == "aetherix_openweather_pm25":
        models = joblib.load(path / "models.joblib")
        for entry in models.values():
            model = entry["model"] if isinstance(entry, dict) else entry
            finite(model.predict(row.iloc[:, :0].reindex(columns=model.feature_names_in_).fillna(10.0)))
        return len(models)
    if name == "aetherix_daily_models":
        receipts = [json.loads(file.read_text(encoding="utf-8")) for file in path.rglob("active.json")]
        for receipt in receipts:
            finite(joblib.load(next(path.rglob(receipt["artifact"]))).predict(row))
        return len(receipts)
    models = joblib.load(next(path.glob("*.joblib")))
    for key, model in models.items():
        if not np.array_equal(finite(model.predict(row)), source.estimators[key].predict(row)):
            raise ValueError(f"{key} differs from the model in use.")
    return len(models)


def main():
    source, failed = LocalForecastSource(ROOT), False
    for name, entry in json.loads((FOLDER / "listing.json").read_text(encoding="utf-8")).items():
        try:
            count = check(name, Path(entry["path"]), source)
            print(f"PASS {name} v{entry['version']}: {count} models gave a valid forecast.", flush=True)
        except Exception as exc:
            failed = True
            print(f"FAIL {name} v{entry['version']}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
