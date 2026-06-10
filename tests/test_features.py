import numpy as np
import pandas as pd

from loan_default_pipeline.features import (
    add_financial_features,
    aggregate_clickstream_asof,
    build_application_base,
    latest_asof_join,
    parse_credit_history_months,
)


def test_latest_asof_join_selects_latest_non_future_snapshot() -> None:
    applications = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "customer_id": ["C1", "C1"],
            "loan_start_date": pd.to_datetime(["2024-03-15", "2024-05-15"]),
        }
    )
    features = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", "C1"],
            "snapshot_date": pd.to_datetime(
                ["2024-01-01", "2024-03-01", "2024-06-01"]
            ),
            "risk_score": [10.0, 20.0, 999.0],
        }
    )

    result = latest_asof_join(applications, features, prefix="fin")

    assert result["fin_risk_score"].tolist() == [20.0, 20.0]
    assert result["fin_snapshot_date"].tolist() == list(
        pd.to_datetime(["2024-03-01", "2024-03-01"])
    )
    assert (result["fin_snapshot_date"] <= result["loan_start_date"]).all()


def test_aggregate_clickstream_keeps_applications_without_history() -> None:
    applications = pd.DataFrame(
        {
            "loan_id": ["L1", "L2"],
            "customer_id": ["C1", "C2"],
            "loan_start_date": pd.to_datetime(["2024-03-01", "2024-03-01"]),
        }
    )
    clickstream = pd.DataFrame(
        {
            "customer_id": ["C1", "C1"],
            "snapshot_date": pd.to_datetime(["2024-01-01", "2024-04-01"]),
            "fe_1": [2.0, 1000.0],
            "fe_2": [4.0, 1000.0],
        }
    )

    result = aggregate_clickstream_asof(applications, clickstream)

    assert result["loan_id"].tolist() == ["L1", "L2"]
    assert result["has_clickstream"].tolist() == [1, 0]
    assert result.loc[result["loan_id"].eq("L1"), "click_fe_1"].item() == 2.0
    assert (
        result.loc[
            result["loan_id"].eq("L1"), "click_last_snapshot_date"
        ].item()
        == pd.Timestamp("2024-01-01")
    )
    assert np.isnan(
        result.loc[result["loan_id"].eq("L2"), "click_fe_1"].item()
    )


def test_parse_credit_history_months_handles_valid_and_missing_text() -> None:
    values = pd.Series(
        ["10 Years and 9 Months", "0 Years and 6 Months", None, "_"]
    )

    result = parse_credit_history_months(values)

    assert result.iloc[0] == 129
    assert result.iloc[1] == 6
    assert np.isnan(result.iloc[2])
    assert np.isnan(result.iloc[3])


def test_add_financial_features_avoids_infinite_ratios() -> None:
    financials = pd.DataFrame(
        {
            "annual_income": [120000.0, 0.0],
            "monthly_inhand_salary": [10000.0, 0.0],
            "outstanding_debt": [24000.0, 1000.0],
            "total_emi_per_month": [2000.0, 200.0],
            "monthly_balance": [5000.0, 100.0],
            "num_credit_inquiries": [4.0, 1.0],
            "num_of_loan": [2.0, 0.0],
            "type_of_loan": [
                "Home Equity Loan, and Payday Loan",
                None,
            ],
            "credit_history_age": [
                "10 Years and 9 Months",
                None,
            ],
        }
    )

    result = add_financial_features(financials)

    assert result.loc[0, "debt_to_income"] == 0.2
    assert result.loc[0, "emi_to_salary"] == 0.2
    assert result.loc[0, "repayment_ability"] == 8000.0
    assert result.loc[0, "num_loan_types"] == 2
    assert np.isnan(result.loc[1, "debt_to_income"])
    assert np.isnan(result.loc[1, "emi_to_salary"])
    assert np.isnan(result.loc[1, "inquiries_per_loan"])
    assert not np.isinf(
        result.select_dtypes(include="number").to_numpy()
    ).any()


def test_build_application_base_returns_one_row_per_loan() -> None:
    loans = pd.DataFrame(
        {
            "loan_id": ["L1", "L1", "L2"],
            "customer_id": ["C1", "C1", "C2"],
            "loan_start_date": pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-02-01"]
            ),
            "tenure": [10, 10, 10],
            "loan_amt": [10000.0, 10000.0, 20000.0],
        }
    )

    result = build_application_base(loans)

    assert len(result) == 2
    assert result["loan_id"].is_unique
    assert result["loan_tenure"].tolist() == [10, 10]
    assert result["loan_amt"].tolist() == [10000.0, 20000.0]
