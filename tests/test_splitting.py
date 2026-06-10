import pandas as pd

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.splitting import (
    FORBIDDEN_MODEL_COLUMNS,
    attach_labels,
    model_feature_columns,
    temporal_split,
)


def test_temporal_split_uses_fixed_month_boundaries(tmp_path) -> None:
    rows = pd.DataFrame(
        {
            "loan_id": ["TRAIN", "VALID", "TEST", "AFTER"],
            "loan_start_date": pd.to_datetime(
                ["2024-06-30", "2024-07-01", "2024-10-01", "2025-02-01"]
            ),
            "default_label": [0, 1, 0, 1],
        }
    )
    config = PipelineConfig(project_root=tmp_path)

    split = temporal_split(rows, config)

    assert split.train["loan_id"].tolist() == ["TRAIN"]
    assert split.validation["loan_id"].tolist() == ["VALID"]
    assert split.test["loan_id"].tolist() == ["TEST"]
    assert split.excluded["loan_id"].tolist() == ["AFTER"]


def test_attach_labels_requires_one_to_one_loan_mapping() -> None:
    features = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "customer_id": ["C1", "C2"],
            "loan_start_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "feature": [1.0, 2.0],
        }
    )
    labels = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "customer_id": ["C1", "C2"],
            "loan_start_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "default_label": [0, 1],
        }
    )

    result = attach_labels(features, labels)

    assert len(result) == 2
    assert result["default_label"].tolist() == [0, 1]
    assert "customer_id_label" not in result
    assert "loan_start_date_label" not in result


def test_model_feature_columns_excludes_identifiers_dates_and_target() -> None:
    frame = pd.DataFrame(
        {
            "loan_id": ["L1"],
            "customer_id": ["C1"],
            "loan_start_date": pd.to_datetime(["2024-01-01"]),
            "application_month": pd.to_datetime(["2024-01-01"]),
            "attr_snapshot_date": pd.to_datetime(["2024-01-01"]),
            "fin_snapshot_date": pd.to_datetime(["2024-01-01"]),
            "click_last_snapshot_date": pd.to_datetime(["2024-01-01"]),
            "default_label": [0],
            "label_observation_date": pd.to_datetime(["2024-07-01"]),
            "paid_amt": [1000.0],
            "overdue_amt": [0.0],
            "dpd": [0],
            "fin_source_file": ["features_financials.csv"],
            "safe_numeric": [1.0],
            "safe_category": ["Good"],
        }
    )

    columns = model_feature_columns(frame)

    assert columns == ["safe_numeric", "safe_category"]
    assert FORBIDDEN_MODEL_COLUMNS.isdisjoint(columns)
