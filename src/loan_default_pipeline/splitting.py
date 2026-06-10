from dataclasses import dataclass

import pandas as pd

from loan_default_pipeline.config import PipelineConfig


FORBIDDEN_MODEL_COLUMNS = {
    "loan_id",
    "customer_id",
    "loan_start_date",
    "application_month",
    "attr_snapshot_date",
    "fin_snapshot_date",
    "click_last_snapshot_date",
    "default_label",
    "label_observation_date",
    "label_definition",
    "paid_amt",
    "overdue_amt",
    "balance",
    "dpd",
    "due_amt",
    "installment_num",
}


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame


def attach_labels(
    feature_store: pd.DataFrame, label_store: pd.DataFrame
) -> pd.DataFrame:
    if not feature_store["loan_id"].is_unique:
        raise ValueError("Feature store must contain one row per loan_id")
    if not label_store["loan_id"].is_unique:
        raise ValueError("Label store must contain one row per loan_id")
    label_columns = [
        column
        for column in [
            "loan_id",
            "default_label",
            "label_observation_date",
            "label_definition",
        ]
        if column in label_store.columns
    ]
    if "default_label" not in label_columns:
        raise ValueError("Label store must contain default_label")
    return feature_store.merge(
        label_store[label_columns],
        on="loan_id",
        how="inner",
        validate="one_to_one",
    )


def temporal_split(
    labelled_data: pd.DataFrame, config: PipelineConfig
) -> TemporalSplit:
    if "loan_start_date" not in labelled_data:
        raise ValueError("loan_start_date is required for temporal splitting")
    data = labelled_data.copy()
    dates = pd.to_datetime(data["loan_start_date"], errors="raise")
    train_end = pd.Timestamp(config.train_end)
    validation_start = pd.Timestamp(config.validation_start)
    validation_end = pd.Timestamp(config.validation_end)
    test_start = pd.Timestamp(config.test_start)
    test_end = pd.Timestamp(config.test_end)

    train_mask = dates.le(train_end)
    validation_mask = dates.between(validation_start, validation_end)
    test_mask = dates.between(test_start, test_end)
    assigned = train_mask | validation_mask | test_mask

    def selected(mask: pd.Series) -> pd.DataFrame:
        return data.loc[mask].sort_values(
            ["loan_start_date", "loan_id"]
        ).reset_index(drop=True)

    return TemporalSplit(
        train=selected(train_mask),
        validation=selected(validation_mask),
        test=selected(test_mask),
        excluded=selected(~assigned),
    )


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        if column in FORBIDDEN_MODEL_COLUMNS:
            continue
        if column.endswith("_source_file"):
            continue
        if column.endswith("_date") or column.endswith("_month"):
            continue
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            continue
        columns.append(column)
    return columns
