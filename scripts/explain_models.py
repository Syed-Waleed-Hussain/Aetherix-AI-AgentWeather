"""Exact interventional SHAP for the imputed and standardized Ridge input space."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from aetherix_weather.agent_forecast import LocalForecastSource
from aetherix_weather.hopsworks_features import sha256_file
from aetherix_weather.model_registry import feature_schema_hash
from aetherix_weather.storage import write_json_atomic


def linear_shap(estimator, background, evaluation):
    features = list(estimator.feature_names_in_)
    if list(background.columns) != features or list(evaluation.columns) != features:
        raise ValueError("SHAP inputs must match the trained feature order.")
    model = estimator.steps[-1][1]
    if not isinstance(model, Ridge) or model.coef_.shape != (len(features),):
        raise ValueError("Exact linear SHAP requires a scalar Ridge estimator.")
    transform = estimator[:-1]
    reference = transform.transform(background).mean(axis=0)
    values = (transform.transform(evaluation) - reference) * model.coef_
    baseline = float(model.intercept_ + reference @ model.coef_)
    residual = float(np.abs(baseline + values.sum(axis=1) - estimator.predict(evaluation)).max())
    if residual > 1e-8:
        raise ValueError("SHAP additivity check failed.")
    return baseline, values, residual


def explain(root: Path, metric: str, hour: int) -> dict:
    source = LocalForecastSource(root)
    selection = source.selections[(metric, hour)]
    estimator = source.estimators[f"{metric}|h{hour:02}"]
    columns = selection["feature_columns"]
    if not selection["selected_model"].startswith("ridge_alpha_") or columns != list(estimator.feature_names_in_):
        raise ValueError("This saved selection does not support linear SHAP.")
    split = source.metadata["split"]
    train = source.frame.iloc[:split["train_end_index_exclusive"] - hour]
    test = source.frame.iloc[split["validation_end_index_exclusive"]:-hour]
    background = train.iloc[np.linspace(0, len(train) - 1, min(64, len(train)), dtype=int)]
    evaluation = test.iloc[np.linspace(0, len(test) - 1, min(64, len(test)), dtype=int)]
    baseline, values, residual = linear_shap(estimator, background[columns], evaluation[columns])
    return {
        "method": "Exact interventional linear SHAP", "metric": metric, "horizon": hour,
        "model": selection["selected_model"], "dataset_sha256": source.dataset_hash,
        "artifact_sha256": sha256_file(source.baselines / "selected_models.joblib"),
        "feature_schema_sha256": feature_schema_hash(columns),
        "background_rows": len(background), "evaluation_rows": len(evaluation),
        "background_split": "training", "evaluation_split": "test",
        "expected_value": baseline, "max_additivity_error": residual,
        "features": [
            {"name": col, "mean_absolute_shap": float(np.abs(values[:, i]).mean()),
             "mean_shap": float(values[:, i].mean())}
            for i, col in enumerate(columns)
        ],
        "limitations": (
            "Explains unclipped scalar Ridge output in the fitted preprocessing space. "
            "Interventional attribution does not model feature correlations. "
            "Forests, circular wind-direction models, LSTM, SARIMAX and seasonal naive are unsupported."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dashboard/shap_summary.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    write_json_atomic(args.output, {"explanations": [
        explain(root, metric, 24) for metric in ("wind_speed_kmh", "us_aqi")
    ]})


if __name__ == "__main__":
    main()
