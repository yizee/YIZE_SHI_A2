import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.datamart import (
    build_feature_store,
    build_label_store,
    clean_attributes,
    clean_clickstream,
    clean_financials,
    clean_loans,
    standardize_column_names,
)
from loan_default_pipeline.io import ensure_output_directories
from loan_default_pipeline.validation import validate_raw_inputs


BACKFILL_MONTHS = [
    "2024-10-01",
    "2024-11-01",
    "2024-12-01",
    "2025-01-01",
]

MONITORED_FEATURES = [
    "attr_age",
    "fin_annual_income",
    "fin_outstanding_debt",
    "fin_credit_utilization_ratio",
    "fin_debt_to_income",
    "fin_emi_to_salary",
    "click_fe_1",
]

PIPELINE_STAGE_ORDER = (
    "validate_inputs",
    "build_bronze",
    "build_silver",
    "build_feature_store",
    "build_label_store",
    "train_model",
    "backfill_predictions",
    "compute_monitoring",
    "render_charts",
    "validate_outputs",
)


class OutputValidationError(ValueError):
    """Raised when required pipeline artefacts are absent or invalid."""


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required table does not exist: {path}")
    return pd.read_parquet(path)


def stage_validate_inputs(config: PipelineConfig) -> dict[str, str]:
    ensure_output_directories(config)
    return {
        name: str(path)
        for name, path in validate_raw_inputs(config).items()
    }


def stage_build_bronze(config: PipelineConfig) -> dict[str, str]:
    paths = validate_raw_inputs(config)
    config.bronze_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for source_name, source_path in paths.items():
        frame = standardize_column_names(
            pd.read_csv(source_path, low_memory=False)
        )
        frame["source_file"] = source_path.name
        output = config.bronze_dir / f"{source_name}.parquet"
        frame.to_parquet(output, index=False)
        outputs[source_name] = str(output)
    return outputs


def stage_build_silver(config: PipelineConfig) -> dict[str, str]:
    cleaners: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "attributes": clean_attributes,
        "financials": clean_financials,
        "clickstream": clean_clickstream,
        "loans": clean_loans,
    }
    config.silver_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for source_name, cleaner in cleaners.items():
        source = _read_parquet(
            config.bronze_dir / f"{source_name}.parquet"
        )
        cleaned = cleaner(source)
        output = config.silver_dir / f"{source_name}.parquet"
        cleaned.to_parquet(output, index=False)
        outputs[source_name] = str(output)
    return outputs


def stage_build_feature_store(config: PipelineConfig) -> str:
    feature_store = build_feature_store(
        _read_parquet(config.silver_dir / "loans.parquet"),
        _read_parquet(config.silver_dir / "attributes.parquet"),
        _read_parquet(config.silver_dir / "financials.parquet"),
        _read_parquet(config.silver_dir / "clickstream.parquet"),
    )
    output = config.gold_dir / "feature_store.parquet"
    feature_store.to_parquet(output, index=False)
    return str(output)


def stage_build_label_store(config: PipelineConfig) -> str:
    labels = build_label_store(
        _read_parquet(config.silver_dir / "loans.parquet")
    )
    output = config.gold_dir / "label_store.parquet"
    labels.to_parquet(output, index=False)
    return str(output)


def stage_train_model(config: PipelineConfig) -> dict[str, Any]:
    from loan_default_pipeline.modelling import train_and_select_model

    return train_and_select_model(
        _read_parquet(config.gold_dir / "feature_store.parquet"),
        _read_parquet(config.gold_dir / "label_store.parquet"),
        config,
    )


def stage_backfill_predictions(config: PipelineConfig) -> list[str]:
    from loan_default_pipeline.inference import backfill_predictions

    paths = backfill_predictions(
        _read_parquet(config.gold_dir / "feature_store.parquet"),
        config.model_bank_dir,
        config.gold_dir / "model_predictions",
        BACKFILL_MONTHS,
    )
    return [str(path) for path in paths]


def _prediction_table(config: PipelineConfig) -> pd.DataFrame:
    paths = sorted(
        (config.gold_dir / "model_predictions").glob(
            "prediction_month=*.parquet"
        )
    )
    if not paths:
        raise FileNotFoundError("No prediction partitions were generated")
    return pd.concat(
        [pd.read_parquet(path) for path in paths],
        ignore_index=True,
    )


def stage_compute_monitoring(config: PipelineConfig) -> dict[str, str]:
    import joblib

    from loan_default_pipeline.monitoring import build_monitoring_tables
    from loan_default_pipeline.splitting import attach_labels, temporal_split

    features = _read_parquet(config.gold_dir / "feature_store.parquet")
    labels = _read_parquet(config.gold_dir / "label_store.parquet")
    labelled = attach_labels(features, labels)
    split = temporal_split(labelled, config)
    schema = json.loads(
        (config.model_bank_dir / "feature_schema.json").read_text(
            encoding="utf-8"
        )
    )
    model = joblib.load(config.model_bank_dir / "model.joblib")
    model_features = schema["model_features"]
    reference_features = split.train[["loan_id", *model_features]]
    reference_probabilities = model.predict_proba(
        reference_features[model_features]
    )[:, 1]
    production_features = split.test[["loan_id", *model_features]]
    monthly, feature_stability = build_monitoring_tables(
        reference_features=reference_features,
        reference_probabilities=reference_probabilities,
        production_features=production_features,
        predictions=_prediction_table(config),
        labels=labels,
        monitored_features=MONITORED_FEATURES,
    )
    output_dir = config.gold_dir / "model_monitoring"
    output_dir.mkdir(parents=True, exist_ok=True)
    monthly_path = output_dir / "monthly_performance_stability.parquet"
    feature_path = output_dir / "feature_stability.parquet"
    monthly.to_parquet(monthly_path, index=False)
    feature_stability.to_parquet(feature_path, index=False)
    return {
        "monthly": str(monthly_path),
        "feature_stability": str(feature_path),
    }


def stage_render_charts(config: PipelineConfig) -> list[str]:
    from loan_default_pipeline.charts import render_monitoring_charts

    output_dir = config.gold_dir / "model_monitoring"
    paths = render_monitoring_charts(
        _read_parquet(output_dir / "monthly_performance_stability.parquet"),
        _read_parquet(output_dir / "feature_stability.parquet"),
        config.monitoring_charts_dir,
    )
    return [str(path) for path in paths]


def validate_pipeline_outputs(config: PipelineConfig) -> dict[str, Any]:
    required = [
        config.gold_dir / "feature_store.parquet",
        config.gold_dir / "label_store.parquet",
        config.model_bank_dir / "model.joblib",
        config.model_bank_dir / "metadata.json",
        config.model_bank_dir / "feature_schema.json",
        config.model_bank_dir / "reference_distribution.json",
        config.model_bank_dir / "validation_metrics.json",
        config.gold_dir
        / "model_monitoring"
        / "monthly_performance_stability.parquet",
        config.gold_dir / "model_monitoring" / "feature_stability.parquet",
        config.monitoring_charts_dir / "performance_over_time.png",
        config.monitoring_charts_dir / "default_rate_comparison.png",
        config.monitoring_charts_dir / "prediction_psi_over_time.png",
        config.monitoring_charts_dir / "feature_psi_heatmap.png",
    ]
    required.extend(
        config.gold_dir
        / "model_predictions"
        / f"prediction_month={pd.Timestamp(month):%Y-%m}.parquet"
        for month in BACKFILL_MONTHS
    )
    missing = [
        str(path.relative_to(config.project_root))
        for path in required
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise OutputValidationError(
            "Missing or empty pipeline outputs: " + ", ".join(missing)
        )

    feature_store = _read_parquet(config.gold_dir / "feature_store.parquet")
    label_store = _read_parquet(config.gold_dir / "label_store.parquet")
    predictions = _prediction_table(config)
    monthly = _read_parquet(
        config.gold_dir
        / "model_monitoring"
        / "monthly_performance_stability.parquet"
    )
    feature_stability = _read_parquet(
        config.gold_dir / "model_monitoring" / "feature_stability.parquet"
    )
    violations = []
    if (
        len(feature_store) != 12_500
        or feature_store["loan_id"].nunique() != 12_500
    ):
        violations.append("feature_store must contain 12,500 unique loans")
    if (
        len(label_store) != 12_500
        or label_store["loan_id"].nunique() != 12_500
    ):
        violations.append("label_store must contain 12,500 unique loans")
    if (
        len(predictions) != 1_985
        or predictions["loan_id"].nunique() != 1_985
    ):
        violations.append("predictions must contain 1,985 unique test loans")
    expected_months = {
        pd.Timestamp(month).to_period("M") for month in BACKFILL_MONTHS
    }
    prediction_months = set(
        pd.to_datetime(predictions["prediction_month"]).dt.to_period("M")
    )
    monitoring_months = set(
        pd.to_datetime(monthly["prediction_month"]).dt.to_period("M")
    )
    stability_months = set(
        pd.to_datetime(feature_stability["prediction_month"]).dt.to_period(
            "M"
        )
    )
    if prediction_months != expected_months:
        violations.append("predictions must cover the four backfill months")
    if monitoring_months != expected_months:
        violations.append("monitoring must cover the four backfill months")
    if stability_months != expected_months:
        violations.append(
            "feature stability must cover the four backfill months"
        )
    probabilities = pd.to_numeric(
        predictions["default_probability"], errors="coerce"
    )
    if probabilities.isna().any() or not probabilities.between(0, 1).all():
        violations.append("prediction probabilities must be within [0, 1]")
    if predictions["model_version"].nunique() != 1:
        violations.append("predictions must use exactly one model version")
    for column in [
        "attr_snapshot_date",
        "fin_snapshot_date",
        "click_last_snapshot_date",
    ]:
        if (
            feature_store[column] > feature_store["loan_start_date"]
        ).fillna(False).any():
            violations.append(f"{column} contains future snapshots")
    if violations:
        raise OutputValidationError("; ".join(violations))
    return {
        "feature_rows": len(feature_store),
        "label_rows": len(label_store),
        "prediction_rows": len(predictions),
        "monitoring_months": monthly["prediction_month"].nunique(),
    }


def stage_validate_outputs(config: PipelineConfig) -> dict[str, Any]:
    return validate_pipeline_outputs(config)


DEFAULT_STAGE_FUNCTIONS: dict[str, Callable[[PipelineConfig], Any]] = {
    "validate_inputs": stage_validate_inputs,
    "build_bronze": stage_build_bronze,
    "build_silver": stage_build_silver,
    "build_feature_store": stage_build_feature_store,
    "build_label_store": stage_build_label_store,
    "train_model": stage_train_model,
    "backfill_predictions": stage_backfill_predictions,
    "compute_monitoring": stage_compute_monitoring,
    "render_charts": stage_render_charts,
    "validate_outputs": stage_validate_outputs,
}


def execute_stages(
    config: PipelineConfig,
    stage_functions: Mapping[
        str, Callable[[PipelineConfig], Any]
    ] = DEFAULT_STAGE_FUNCTIONS,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for stage in PIPELINE_STAGE_ORDER:
        results[stage] = stage_functions[stage](config)
    return results


def run_full_pipeline(config: PipelineConfig) -> dict[str, Any]:
    return execute_stages(config)
