from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _as_numeric(values: Any) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(
        dtype=float
    )


def _psi_bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    finite = reference[np.isfinite(reference)]
    if finite.size == 0:
        return np.array([-np.inf, np.inf])
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(finite, quantiles))
    if edges.size == 1:
        value = edges[0]
        width = max(abs(value) * 0.01, 1e-6)
        edges = np.array([value - width, value + width])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _distribution(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    finite_mask = np.isfinite(values)
    counts, _ = np.histogram(values[finite_mask], bins=edges)
    counts = np.append(counts.astype(float), (~finite_mask).sum())
    total = counts.sum()
    if total == 0:
        return np.repeat(1.0 / len(counts), len(counts))
    return counts / total


def calculate_psi(
    reference: Any,
    actual: Any,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    reference_values = _as_numeric(reference)
    actual_values = _as_numeric(actual)
    edges = _psi_bin_edges(reference_values, bins)
    expected = np.clip(
        _distribution(reference_values, edges), epsilon, None
    )
    observed = np.clip(
        _distribution(actual_values, edges), epsilon, None
    )
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def calculate_missing_rate_change(reference: Any, actual: Any) -> float:
    reference_rate = float(pd.Series(reference).isna().mean())
    actual_rate = float(pd.Series(actual).isna().mean())
    return actual_rate - reference_rate


def monthly_performance_metrics(
    y_true: Any,
    probabilities: Any,
    predicted: Any,
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    classes = np.asarray(predicted, dtype=int)
    result: dict[str, Any] = {
        "sample_count": int(len(truth)),
        "actual_default_rate": float(truth.mean()),
        "average_default_probability": float(scores.mean()),
        "predicted_positive_rate": float(classes.mean()),
        "precision": float(
            precision_score(truth, classes, zero_division=0)
        ),
        "recall": float(recall_score(truth, classes, zero_division=0)),
        "f1": float(f1_score(truth, classes, zero_division=0)),
        "brier_score": float(brier_score_loss(truth, scores)),
    }
    if np.unique(truth).size == 2:
        result["roc_auc"] = float(roc_auc_score(truth, scores))
        result["pr_auc"] = float(average_precision_score(truth, scores))
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None
    return result


def drift_status(psi: float) -> str:
    if psi >= 0.25:
        return "material_drift"
    if psi >= 0.10:
        return "investigate"
    return "stable"


def build_monitoring_tables(
    reference_features: pd.DataFrame,
    reference_probabilities: Any,
    production_features: pd.DataFrame,
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    monitored_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_predictions = {
        "loan_id",
        "prediction_month",
        "default_probability",
        "predicted_default",
        "model_version",
    }
    missing = sorted(required_predictions.difference(predictions.columns))
    if missing:
        raise ValueError(
            "Predictions are missing monitoring columns: " + ", ".join(missing)
        )
    unavailable = [
        feature
        for feature in monitored_features
        if feature not in reference_features
        or feature not in production_features
    ]
    if unavailable:
        raise ValueError(
            "Monitored features are unavailable: " + ", ".join(unavailable)
        )
    production = predictions.merge(
        labels[["loan_id", "default_label"]],
        on="loan_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        production_features[["loan_id", *monitored_features]],
        on="loan_id",
        how="left",
        validate="one_to_one",
    )
    production["prediction_month"] = pd.to_datetime(
        production["prediction_month"], errors="raise"
    )
    model_versions_per_month = production.groupby(
        "prediction_month"
    )["model_version"].nunique()
    if model_versions_per_month.gt(1).any():
        raise ValueError(
            "A prediction month contains multiple model versions"
        )

    monthly_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for month, batch in production.groupby("prediction_month", sort=True):
        metrics = monthly_performance_metrics(
            batch["default_label"],
            batch["default_probability"],
            batch["predicted_default"],
        )
        prediction_psi = calculate_psi(
            reference_probabilities, batch["default_probability"]
        )
        monthly_rows.append(
            {
                "prediction_month": month,
                "model_version": batch["model_version"].iloc[0],
                **metrics,
                "prediction_psi": prediction_psi,
                "prediction_drift_status": drift_status(prediction_psi),
            }
        )
        for feature in monitored_features:
            reference = reference_features[feature]
            actual = batch[feature]
            psi = calculate_psi(reference, actual)
            reference_missing = float(reference.isna().mean())
            actual_missing = float(actual.isna().mean())
            feature_rows.append(
                {
                    "prediction_month": month,
                    "model_version": batch["model_version"].iloc[0],
                    "feature": feature,
                    "feature_psi": psi,
                    "reference_missing_rate": reference_missing,
                    "actual_missing_rate": actual_missing,
                    "missing_rate_change": (
                        actual_missing - reference_missing
                    ),
                    "drift_status": drift_status(psi),
                }
            )
    return (
        pd.DataFrame(monthly_rows).sort_values("prediction_month").reset_index(
            drop=True
        ),
        pd.DataFrame(feature_rows)
        .sort_values(["prediction_month", "feature"])
        .reset_index(drop=True),
    )
