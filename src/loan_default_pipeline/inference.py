import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class ModelBankError(ValueError):
    """Raised when a model bank or inference input violates its contract."""


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    metadata: dict[str, Any]
    schema: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ModelBankError(f"Missing model-bank file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_bank(model_bank_dir: Path) -> ModelBundle:
    model_path = model_bank_dir / "model.joblib"
    if not model_path.is_file():
        raise ModelBankError("Missing model-bank file: model.joblib")
    metadata = _read_json(model_bank_dir / "metadata.json")
    schema = _read_json(model_bank_dir / "feature_schema.json")
    for key in ["model_version", "threshold", "champion_model"]:
        if key not in metadata:
            raise ModelBankError(f"Model metadata is missing {key}")
    if not schema.get("model_features"):
        raise ModelBankError("Feature schema contains no model_features")
    return ModelBundle(
        model=joblib.load(model_path),
        metadata=metadata,
        schema=schema,
    )


def validate_feature_schema(
    feature_store: pd.DataFrame,
    required_features: list[str],
) -> None:
    missing = [
        column for column in required_features if column not in feature_store
    ]
    if missing:
        raise ModelBankError(
            "Inference feature store is missing required columns: "
            + ", ".join(missing)
        )


def _month_start(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ModelBankError(f"Invalid prediction month: {value}")
    return timestamp.to_period("M").to_timestamp()


def score_month(
    feature_store: pd.DataFrame,
    bundle: ModelBundle,
    prediction_month: str | pd.Timestamp,
) -> pd.DataFrame:
    required_identifiers = {"loan_id", "customer_id", "loan_start_date"}
    missing_identifiers = sorted(
        required_identifiers.difference(feature_store.columns)
    )
    if missing_identifiers:
        raise ModelBankError(
            "Feature store is missing inference identifiers: "
            + ", ".join(missing_identifiers)
        )
    model_features = list(bundle.schema["model_features"])
    validate_feature_schema(feature_store, model_features)

    month = _month_start(prediction_month)
    dates = pd.to_datetime(feature_store["loan_start_date"], errors="raise")
    month_mask = dates.dt.to_period("M").eq(month.to_period("M"))
    batch = feature_store.loc[month_mask].copy()
    if batch.empty:
        raise ModelBankError(
            f"No loan applications found for prediction month {month:%Y-%m}"
        )
    batch = batch.sort_values(["loan_start_date", "loan_id"]).reset_index(
        drop=True
    )
    probabilities = np.asarray(
        bundle.model.predict_proba(batch[model_features])[:, 1],
        dtype=float,
    )
    if not np.isfinite(probabilities).all():
        raise ModelBankError("Model produced non-finite probabilities")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ModelBankError("Model produced probabilities outside [0, 1]")
    threshold = float(bundle.metadata["threshold"])
    scored_at = datetime.now(timezone.utc)
    return pd.DataFrame(
        {
            "loan_id": batch["loan_id"].to_numpy(),
            "customer_id": batch["customer_id"].to_numpy(),
            "loan_start_date": batch["loan_start_date"].to_numpy(),
            "prediction_month": month,
            "default_probability": probabilities,
            "predicted_default": (probabilities >= threshold).astype("int8"),
            "threshold": threshold,
            "model_version": str(bundle.metadata["model_version"]),
            "champion_model": str(bundle.metadata["champion_model"]),
            "scored_at_utc": scored_at,
        }
    )


def write_prediction_partition(
    predictions: pd.DataFrame,
    output_dir: Path,
) -> Path:
    if predictions.empty:
        raise ModelBankError("Cannot write an empty prediction partition")
    months = pd.to_datetime(predictions["prediction_month"]).dt.to_period("M")
    if months.nunique() != 1:
        raise ModelBankError(
            "A prediction partition must contain exactly one month"
        )
    month = months.iloc[0]
    if not predictions["loan_id"].is_unique:
        raise ModelBankError(
            "Prediction partition contains duplicate loan_id values"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"prediction_month={month}.parquet"
    temporary = output_dir / f".{target.name}.tmp"
    predictions.to_parquet(temporary, index=False)
    os.replace(temporary, target)
    return target


def backfill_predictions(
    feature_store: pd.DataFrame,
    model_bank_dir: Path,
    output_dir: Path,
    months: list[str],
) -> list[Path]:
    bundle = load_model_bank(model_bank_dir)
    return [
        write_prediction_partition(
            score_month(feature_store, bundle, month),
            output_dir,
        )
        for month in months
    ]

