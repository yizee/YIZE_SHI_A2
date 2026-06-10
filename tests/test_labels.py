import pandas as pd
from pandas.testing import assert_series_equal

from loan_default_pipeline.labels import build_label_store, derive_loan_facts


def test_derive_loan_facts_calculates_mob_and_dpd() -> None:
    loans = pd.DataFrame(
        {
            "loan_id": ["L1", "L1", "L1"],
            "customer_id": ["C1", "C1", "C1"],
            "loan_start_date": ["2024-01-01"] * 3,
            "snapshot_date": ["2024-01-01", "2024-02-01", "2024-04-01"],
            "due_amt": [0.0, 1000.0, 1000.0],
            "overdue_amt": [0.0, 0.0, 2000.0],
        }
    )

    result = derive_loan_facts(loans)

    assert_series_equal(
        result["mob"],
        pd.Series([0, 1, 3], name="mob", dtype="int64"),
    )
    assert_series_equal(
        result["installments_missed"],
        pd.Series([0, 0, 2], name="installments_missed", dtype="int64"),
    )
    assert pd.isna(result.loc[0, "first_missed_date"])
    assert pd.isna(result.loc[1, "first_missed_date"])
    assert result.loc[2, "first_missed_date"] == pd.Timestamp("2024-02-01")
    assert result["dpd"].tolist() == [0, 0, 60]


def test_build_label_store_applies_mob6_and_30_dpd_boundaries() -> None:
    loan_facts = pd.DataFrame(
        {
            "loan_id": ["MOB5", "ZERO", "DPD29", "DPD30"],
            "customer_id": ["C1", "C2", "C3", "C4"],
            "loan_start_date": pd.to_datetime(["2024-01-01"] * 4),
            "snapshot_date": pd.to_datetime(
                ["2024-06-01", "2024-07-01", "2024-07-01", "2024-07-01"]
            ),
            "mob": [5, 6, 6, 6],
            "dpd": [60, 0, 29, 30],
        }
    )

    labels = build_label_store(loan_facts)

    assert labels["loan_id"].tolist() == ["ZERO", "DPD29", "DPD30"]
    assert labels["default_label"].tolist() == [0, 0, 1]
    assert labels["label_definition"].unique().tolist() == ["30dpd_at_mob6"]
    assert labels["label_observation_date"].tolist() == list(
        pd.to_datetime(["2024-07-01"] * 3)
    )


def test_build_label_store_returns_one_row_per_loan() -> None:
    loan_facts = pd.DataFrame(
        {
            "loan_id": ["L1", "L1"],
            "customer_id": ["C1", "C1"],
            "loan_start_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "snapshot_date": pd.to_datetime(["2024-07-01", "2024-07-01"]),
            "mob": [6, 6],
            "dpd": [30, 30],
        }
    )

    labels = build_label_store(loan_facts)

    assert len(labels) == 1
    assert labels["loan_id"].is_unique

