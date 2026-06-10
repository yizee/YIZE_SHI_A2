import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.splitting import (
    attach_labels,
    model_feature_columns,
    temporal_split,
)


def _normalise_categorical_missing(values: Any) -> np.ndarray:
    frame = pd.DataFrame(values).astype(object)
    return frame.where(pd.notna(frame), np.nan).to_numpy()


class QuantileClipper(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, values: Any, y: Any = None) -> "QuantileClipper":
        matrix = np.asarray(values, dtype=float)
        self.lower_bounds_ = np.nanquantile(
            matrix, self.lower_quantile, axis=0
        )
        self.upper_bounds_ = np.nanquantile(
            matrix, self.upper_quantile, axis=0
        )
        return self

    def transform(self, values: Any) -> np.ndarray:
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        matrix = np.asarray(values, dtype=float)
        return np.clip(matrix, self.lower_bounds_, self.upper_bounds_)


def build_preprocessor(
    features: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_columns = [
        column
        for column in features.columns
        if pd.api.types.is_numeric_dtype(features[column])
    ]
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
            ("clipper", QuantileClipper()),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            (
                "normalise_missing",
                FunctionTransformer(
                    _normalise_categorical_missing,
                    validate=False,
                ),
            ),
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric_columns, categorical_columns


def evaluate_probabilities(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    metrics: dict[str, Any] = {
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(truth, probabilities)),
        "confusion_matrix": confusion_matrix(
            truth, predicted, labels=[0, 1]
        ).tolist(),
        "threshold": float(threshold),
        "sample_count": int(len(truth)),
        "default_rate": float(truth.mean()),
        "predicted_positive_rate": float(predicted.mean()),
    }
    if np.unique(truth).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(truth, probabilities))
        metrics["pr_auc"] = float(
            average_precision_score(truth, probabilities)
        )
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def select_operating_threshold(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    minimum_recall: float = 0.70,
) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = np.unique(
        np.concatenate(([0.0], probabilities, [1.0]))
    )
    scored = [
        evaluate_probabilities(truth, probabilities, float(threshold))
        for threshold in candidates
    ]
    feasible = [
        row for row in scored if row["recall"] >= minimum_recall
    ]
    pool = feasible if feasible else scored
    best = max(
        pool,
        key=lambda row: (
            row["f1"],
            row["precision"],
            row["threshold"],
        ),
    )
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
    }


def _candidate_pipelines(
    train_features: pd.DataFrame, random_seed: int
) -> dict[str, Pipeline]:
    logistic_preprocessor, _, _ = build_preprocessor(train_features)
    gradient_preprocessor, _, _ = build_preprocessor(train_features)
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocessor", logistic_preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocessor", gradient_preprocessor),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        max_iter=150,
                        learning_rate=0.08,
                        l2_regularization=0.1,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
    }


def _training_fingerprint(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(
        frame[["loan_id", "loan_start_date", "default_label"]],
        index=False,
    ).values
    return hashlib.sha256(values.tobytes()).hexdigest()[:12]


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _reference_distribution(
    train_features: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any]:
    numeric = {}
    for column in numeric_columns:
        series = pd.to_numeric(train_features[column], errors="coerce")
        numeric[column] = {
            "quantiles": [
                None if pd.isna(value) else float(value)
                for value in series.quantile(
                    [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
                )
            ],
            "missing_rate": float(series.isna().mean()),
        }
    categorical = {}
    for column in categorical_columns:
        series = train_features[column].astype("string")
        categorical[column] = {
            "levels": sorted(
                str(value) for value in series.dropna().unique()
            ),
            "missing_rate": float(series.isna().mean()),
        }
    return {"numeric": numeric, "categorical": categorical}


def train_and_select_model(
    feature_store: pd.DataFrame,
    label_store: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Any]:
    labelled = attach_labels(feature_store, label_store)
    split = temporal_split(labelled, config)
    columns = model_feature_columns(labelled)
    x_train = split.train[columns]
    y_train = split.train["default_label"].astype(int)
    x_validation = split.validation[columns]
    y_validation = split.validation["default_label"].astype(int)
    if x_train.empty or x_validation.empty:
        raise ValueError("Training and validation partitions must be non-empty")

    candidate_metrics: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in _candidate_pipelines(
        x_train, config.random_seed
    ).items():
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_validation)[:, 1]
        candidate_metrics[name] = evaluate_probabilities(
            y_validation, probabilities, threshold=0.5
        )
        fitted[name] = pipeline

    champion_name = max(
        candidate_metrics,
        key=lambda name: (
            candidate_metrics[name]["pr_auc"],
            candidate_metrics[name]["roc_auc"],
        ),
    )
    champion = fitted[champion_name]
    champion_probabilities = champion.predict_proba(x_validation)[:, 1]
    threshold = select_operating_threshold(
        y_validation,
        champion_probabilities,
        minimum_recall=0.70,
    )
    champion_metrics = evaluate_probabilities(
        y_validation,
        champion_probabilities,
        threshold=threshold["threshold"],
    )

    config.model_bank_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _training_fingerprint(split.train)
    trained_at = datetime.now(timezone.utc)
    model_version = f"{trained_at:%Y%m%dT%H%M%SZ}-{fingerprint}"
    model_path = config.model_bank_dir / "model.joblib"
    joblib.dump(champion, model_path)

    preprocessor = champion.named_steps["preprocessor"]
    numeric_columns = list(preprocessor.transformers_[0][2])
    categorical_columns = list(preprocessor.transformers_[1][2])
    metadata = {
        "model_version": model_version,
        "champion_model": champion_name,
        "selection_metric": "validation_pr_auc",
        "threshold": threshold["threshold"],
        "minimum_recall": 0.70,
        "trained_at_utc": trained_at.isoformat(),
        "training_fingerprint": fingerprint,
        "train_rows": len(split.train),
        "validation_rows": len(split.validation),
        "test_rows": len(split.test),
        "train_start": str(split.train["loan_start_date"].min().date()),
        "train_end": str(split.train["loan_start_date"].max().date()),
        "validation_start": str(
            split.validation["loan_start_date"].min().date()
        ),
        "validation_end": str(
            split.validation["loan_start_date"].max().date()
        ),
    }
    _json_dump(config.model_bank_dir / "metadata.json", metadata)
    _json_dump(
        config.model_bank_dir / "validation_metrics.json",
        {
            "candidates_at_threshold_0_5": candidate_metrics,
            "champion_at_operating_threshold": champion_metrics,
        },
    )
    _json_dump(
        config.model_bank_dir / "feature_schema.json",
        {
            "model_features": columns,
            "numeric_features": numeric_columns,
            "categorical_features": categorical_columns,
        },
    )
    _json_dump(
        config.model_bank_dir / "reference_distribution.json",
        _reference_distribution(
            x_train, numeric_columns, categorical_columns
        ),
    )
    return {
        "metadata": metadata,
        "candidate_metrics": candidate_metrics,
        "champion_metrics": champion_metrics,
        "model_path": str(model_path),
    }
