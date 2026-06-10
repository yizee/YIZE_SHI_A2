import numpy as np
import pandas as pd

from loan_default_pipeline.modelling import (
    QuantileClipper,
    build_preprocessor,
    evaluate_probabilities,
    select_operating_threshold,
)


def test_quantile_clipper_learns_bounds_from_fit_data_only() -> None:
    train = np.concatenate([np.arange(1000, dtype=float), [1e30]]).reshape(-1, 1)
    validation = np.array([[-1e30], [1e30]])
    clipper = QuantileClipper(lower_quantile=0.01, upper_quantile=0.99)

    clipper.fit(train)
    transformed = clipper.transform(validation)

    assert transformed[0, 0] == clipper.lower_bounds_[0]
    assert transformed[1, 0] == clipper.upper_bounds_[0]
    assert clipper.upper_bounds_[0] < 2000


def test_preprocessor_learns_numeric_median_from_training_only() -> None:
    train = pd.DataFrame(
        {
            "numeric": [1.0, 3.0, np.nan],
            "category": ["A", "A", "B"],
        }
    )
    preprocessor, _, _ = build_preprocessor(train)

    preprocessor.fit(train)

    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    assert numeric_pipeline.named_steps["imputer"].statistics_.tolist() == [2.0]


def test_preprocessor_accepts_pandas_string_missing_values() -> None:
    train = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 3.0],
            "category": pd.Series(["A", pd.NA, "B"], dtype="string"),
        }
    )
    preprocessor, _, _ = build_preprocessor(train)

    transformed = preprocessor.fit_transform(train)

    assert transformed.shape[0] == 3
    assert np.isfinite(transformed).all()


def test_select_operating_threshold_obeys_minimum_recall_when_feasible() -> None:
    y_true = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.6, 0.55, 0.1])

    selection = select_operating_threshold(
        y_true, probabilities, minimum_recall=1.0
    )

    assert selection["recall"] == 1.0
    assert selection["threshold"] <= 0.6


def test_evaluate_probabilities_returns_credit_risk_metrics() -> None:
    y_true = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.2, 0.1])

    metrics = evaluate_probabilities(y_true, probabilities, threshold=0.5)

    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["brier_score"] > 0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
