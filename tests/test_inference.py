import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from loan_default_pipeline.inference import (
    ModelBankError,
    load_model_bank,
    score_month,
    validate_feature_schema,
    write_prediction_partition,
)


class FixedProbabilityModel:
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        probabilities = features["risk"].to_numpy(dtype=float)
        return np.column_stack([1.0 - probabilities, probabilities])


@pytest.fixture
def model_bank(tmp_path: Path) -> Path:
    path = tmp_path / "model_bank"
    path.mkdir()
    joblib.dump(FixedProbabilityModel(), path / "model.joblib")
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "model-v1",
                "threshold": 0.4,
                "champion_model": "fixed",
            }
        ),
        encoding="utf-8",
    )
    (path / "feature_schema.json").write_text(
        json.dumps({"model_features": ["risk", "category"]}),
        encoding="utf-8",
    )
    return path


def test_load_model_bank_returns_model_metadata_and_schema(
    model_bank: Path,
) -> None:
    bundle = load_model_bank(model_bank)

    assert bundle.metadata["model_version"] == "model-v1"
    assert bundle.schema["model_features"] == ["risk", "category"]
    assert isinstance(bundle.model, FixedProbabilityModel)


def test_validate_feature_schema_reports_missing_columns() -> None:
    features = pd.DataFrame({"risk": [0.5]})

    with pytest.raises(ModelBankError, match="category"):
        validate_feature_schema(features, ["risk", "category"])


def test_score_month_selects_requested_month_and_writes_contract(
    model_bank: Path,
) -> None:
    bundle = load_model_bank(model_bank)
    feature_store = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3"],
            "customer_id": ["C1", "C2", "C3"],
            "loan_start_date": pd.to_datetime(
                ["2024-10-01", "2024-10-15", "2024-11-01"]
            ),
            "risk": [0.2, 0.8, 0.9],
            "category": ["A", "B", "A"],
        }
    )

    predictions = score_month(
        feature_store, bundle, prediction_month="2024-10-01"
    )

    assert predictions["loan_id"].tolist() == ["L1", "L2"]
    assert predictions["default_probability"].tolist() == [0.2, 0.8]
    assert predictions["predicted_default"].tolist() == [0, 1]
    assert predictions["model_version"].unique().tolist() == ["model-v1"]
    assert predictions["threshold"].unique().tolist() == [0.4]
    assert predictions["prediction_month"].unique().tolist() == [
        pd.Timestamp("2024-10-01")
    ]


def test_write_prediction_partition_overwrites_same_month(
    tmp_path: Path,
) -> None:
    first = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "prediction_month": pd.to_datetime(
                ["2024-10-01", "2024-10-01"]
            ),
        }
    )
    second = pd.DataFrame(
        {
            "loan_id": ["L3"],
            "prediction_month": pd.to_datetime(["2024-10-01"]),
        }
    )
    output_dir = tmp_path / "predictions"

    path = write_prediction_partition(first, output_dir)
    write_prediction_partition(second, output_dir)
    saved = pd.read_parquet(path)

    assert path.name == "prediction_month=2024-10.parquet"
    assert saved["loan_id"].tolist() == ["L3"]

