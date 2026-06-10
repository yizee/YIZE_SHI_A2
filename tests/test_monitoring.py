import numpy as np
import pandas as pd
import pytest

from loan_default_pipeline.charts import render_monitoring_charts
from loan_default_pipeline.monitoring import (
    build_monitoring_tables,
    calculate_missing_rate_change,
    calculate_psi,
    monthly_performance_metrics,
)


def test_psi_is_zero_for_identical_distributions() -> None:
    values = np.arange(1, 101, dtype=float)

    psi = calculate_psi(values, values, bins=10)

    assert abs(psi) < 1e-12


def test_psi_detects_shifted_distribution() -> None:
    reference = np.linspace(0.0, 1.0, 1000)
    shifted = np.linspace(1.0, 2.0, 1000)

    psi = calculate_psi(reference, shifted, bins=10)

    assert psi >= 0.25


def test_missing_rate_change_is_actual_minus_reference() -> None:
    reference = pd.Series([1.0, np.nan, 2.0, 3.0])
    actual = pd.Series([np.nan, np.nan, 2.0, np.nan])

    change = calculate_missing_rate_change(reference, actual)

    assert change == 0.5


def test_monthly_metrics_handle_single_class_without_crashing() -> None:
    metrics = monthly_performance_metrics(
        y_true=np.array([0, 0, 0]),
        probabilities=np.array([0.1, 0.2, 0.3]),
        predicted=np.array([0, 0, 0]),
    )

    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["sample_count"] == 3
    assert metrics["actual_default_rate"] == 0.0


def test_build_monitoring_tables_returns_monthly_and_feature_records() -> None:
    reference_features = pd.DataFrame(
        {
            "loan_id": ["R1", "R2", "R3", "R4"],
            "risk_feature": [0.1, 0.2, 0.3, 0.4],
        }
    )
    reference_probabilities = np.array([0.1, 0.2, 0.3, 0.4])
    production_features = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3", "L4"],
            "risk_feature": [0.2, 0.3, 0.8, 0.9],
        }
    )
    predictions = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3", "L4"],
            "prediction_month": pd.to_datetime(
                ["2024-10-01", "2024-10-01", "2024-11-01", "2024-11-01"]
            ),
            "default_probability": [0.2, 0.3, 0.8, 0.9],
            "predicted_default": [0, 0, 1, 1],
            "model_version": ["v1"] * 4,
        }
    )
    labels = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3", "L4"],
            "default_label": [0, 1, 1, 1],
        }
    )

    monthly, feature_stability = build_monitoring_tables(
        reference_features=reference_features,
        reference_probabilities=reference_probabilities,
        production_features=production_features,
        predictions=predictions,
        labels=labels,
        monitored_features=["risk_feature"],
    )

    assert monthly["prediction_month"].dt.strftime("%Y-%m").tolist() == [
        "2024-10",
        "2024-11",
    ]
    assert {
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "brier_score",
        "prediction_psi",
    }.issubset(monthly.columns)
    assert len(feature_stability) == 2
    assert feature_stability["feature"].unique().tolist() == ["risk_feature"]
    assert {
        "feature_psi",
        "reference_missing_rate",
        "actual_missing_rate",
        "missing_rate_change",
        "drift_status",
    }.issubset(feature_stability.columns)


def test_build_monitoring_tables_rejects_mixed_model_versions_per_month() -> None:
    reference_features = pd.DataFrame(
        {"loan_id": ["R1", "R2"], "risk_feature": [0.1, 0.2]}
    )
    production_features = pd.DataFrame(
        {"loan_id": ["L1", "L2"], "risk_feature": [0.3, 0.4]}
    )
    predictions = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "prediction_month": pd.to_datetime(
                ["2024-10-01", "2024-10-01"]
            ),
            "default_probability": [0.3, 0.4],
            "predicted_default": [0, 1],
            "model_version": ["v1", "v2"],
        }
    )
    labels = pd.DataFrame(
        {"loan_id": ["L1", "L2"], "default_label": [0, 1]}
    )

    with pytest.raises(ValueError, match="multiple model versions"):
        build_monitoring_tables(
            reference_features=reference_features,
            reference_probabilities=np.array([0.1, 0.2]),
            production_features=production_features,
            predictions=predictions,
            labels=labels,
            monitored_features=["risk_feature"],
        )


def test_render_monitoring_charts_creates_four_png_files(tmp_path) -> None:
    monthly = pd.DataFrame(
        {
            "prediction_month": pd.to_datetime(
                ["2024-10-01", "2024-11-01"]
            ),
            "roc_auc": [0.75, 0.73],
            "pr_auc": [0.55, 0.52],
            "precision": [0.50, 0.48],
            "recall": [0.70, 0.68],
            "f1": [0.58, 0.56],
            "actual_default_rate": [0.25, 0.28],
            "predicted_positive_rate": [0.35, 0.36],
            "average_default_probability": [0.27, 0.29],
            "prediction_psi": [0.05, 0.12],
        }
    )
    stability = pd.DataFrame(
        {
            "prediction_month": pd.to_datetime(
                ["2024-10-01", "2024-10-01", "2024-11-01", "2024-11-01"]
            ),
            "feature": ["income", "debt", "income", "debt"],
            "feature_psi": [0.03, 0.08, 0.15, 0.28],
        }
    )

    paths = render_monitoring_charts(monthly, stability, tmp_path)

    assert len(paths) == 4
    assert all(path.suffix == ".png" for path in paths)
    assert all(path.stat().st_size > 5_000 for path in paths)
