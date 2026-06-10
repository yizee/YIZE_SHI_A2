import numpy as np
import pandas as pd

from loan_default_pipeline.datamart import (
    build_gold_tables,
    clean_attributes,
    clean_clickstream,
    clean_financials,
    clean_loans,
    standardize_column_names,
)


def test_standardize_column_names_uses_lower_snake_case() -> None:
    raw = pd.DataFrame(columns=[" Customer ID ", "Snapshot Date", "fe-1"])

    result = standardize_column_names(raw)

    assert result.columns.tolist() == [
        "customer_id",
        "snapshot_date",
        "fe_1",
    ]


def test_clean_financials_converts_dirty_numbers_and_missing_markers() -> None:
    raw = pd.DataFrame(
        {
            "Customer_ID": ["C1", "C2"],
            "Annual_Income": ["52312.68_", "_"],
            "Monthly_Inhand_Salary": ["4250.39", "1000"],
            "Num_Bank_Accounts": ["6", "2"],
            "Num_Credit_Card": ["5", "2"],
            "Interest_Rate": ["17", "3"],
            "Num_of_Loan": ["4", "0"],
            "Type_of_Loan": ["Home Equity Loan", ""],
            "Delay_from_due_date": ["5", "-2"],
            "Num_of_Delayed_Payment": ["18", "1"],
            "Changed_Credit_Limit": ["9.73", "_"],
            "Num_Credit_Inquiries": ["4.0", "1"],
            "Credit_Mix": ["_", "Good"],
            "Outstanding_Debt": ["202.68", "0"],
            "Credit_Utilization_Ratio": ["40.2", "20.0"],
            "Credit_History_Age": ["31 Years and 0 Months", "_"],
            "Payment_of_Min_Amount": ["Yes", "_"],
            "Total_EMI_per_month": ["108.3", "0"],
            "Amount_invested_monthly": ["58.6", "0"],
            "Payment_Behaviour": ["High_spent", "_"],
            "Monthly_Balance": ["508.0", "100"],
            "snapshot_date": ["2025-01-01", "2025-01-01"],
        }
    )

    result = clean_financials(raw)

    assert result.loc[0, "annual_income"] == 52312.68
    assert np.isnan(result.loc[1, "annual_income"])
    assert pd.isna(result.loc[0, "credit_mix"])
    assert pd.isna(result.loc[1, "credit_history_age"])
    assert result["snapshot_date"].dtype == "datetime64[ns]"


def test_build_gold_tables_is_point_in_time_correct_and_leakage_safe() -> None:
    loans = clean_loans(
        pd.DataFrame(
            {
                "loan_id": ["L1", "L1", "L2", "L2"],
                "Customer_ID": ["C1", "C1", "C2", "C2"],
                "loan_start_date": ["2024-01-01"] * 2 + ["2024-02-01"] * 2,
                "tenure": [10] * 4,
                "installment_num": [0, 6, 0, 6],
                "loan_amt": [10000.0] * 2 + [20000.0] * 2,
                "due_amt": [0.0, 1000.0, 0.0, 1000.0],
                "paid_amt": [0.0, 0.0, 0.0, 1000.0],
                "overdue_amt": [0.0, 6000.0, 0.0, 0.0],
                "balance": [10000.0, 10000.0, 20000.0, 14000.0],
                "snapshot_date": [
                    "2024-01-01",
                    "2024-07-01",
                    "2024-02-01",
                    "2024-08-01",
                ],
            }
        )
    )
    attributes = clean_attributes(
        pd.DataFrame(
            {
                "Customer_ID": ["C1", "C1", "C2"],
                "Name": ["Before", "Future", "Customer Two"],
                "Age": [30, 99, 40],
                "SSN": ["111", "222", "333"],
                "Occupation": ["Engineer", "Future Job", "Teacher"],
                "snapshot_date": [
                    "2024-01-01",
                    "2024-03-01",
                    "2024-02-01",
                ],
            }
        )
    )
    financials = clean_financials(
        pd.DataFrame(
            {
                "Customer_ID": ["C1", "C2"],
                "Annual_Income": [120000, 60000],
                "Monthly_Inhand_Salary": [10000, 5000],
                "Num_Bank_Accounts": [2, 1],
                "Num_Credit_Card": [2, 1],
                "Interest_Rate": [5, 4],
                "Num_of_Loan": [1, 0],
                "Type_of_Loan": ["Payday Loan", ""],
                "Delay_from_due_date": [0, 0],
                "Num_of_Delayed_Payment": [0, 0],
                "Changed_Credit_Limit": [0, 0],
                "Num_Credit_Inquiries": [1, 0],
                "Credit_Mix": ["Good", "Good"],
                "Outstanding_Debt": [1000, 0],
                "Credit_Utilization_Ratio": [20, 10],
                "Credit_History_Age": [
                    "10 Years and 0 Months",
                    "5 Years and 0 Months",
                ],
                "Payment_of_Min_Amount": ["No", "No"],
                "Total_EMI_per_month": [100, 0],
                "Amount_invested_monthly": [500, 200],
                "Payment_Behaviour": ["Low_spent", "Low_spent"],
                "Monthly_Balance": [2000, 1000],
                "snapshot_date": ["2024-01-01", "2024-02-01"],
            }
        )
    )
    clickstream = clean_clickstream(
        pd.DataFrame(
            {
                "Customer_ID": ["C1", "C1"],
                "snapshot_date": ["2024-01-01", "2024-04-01"],
                **{
                    f"fe_{index}": [float(index), 999.0]
                    for index in range(1, 21)
                },
            }
        )
    )

    feature_store, label_store = build_gold_tables(
        loans, attributes, financials, clickstream
    )

    assert len(feature_store) == 2
    assert feature_store["loan_id"].is_unique
    assert feature_store.loc[
        feature_store["loan_id"].eq("L1"), "attr_age"
    ].item() == 30
    assert feature_store["has_clickstream"].tolist() == [1, 0]
    assert label_store.set_index("loan_id")["default_label"].to_dict() == {
        "L1": 1,
        "L2": 0,
    }
    forbidden = {
        "name",
        "ssn",
        "default_label",
        "paid_amt",
        "overdue_amt",
        "balance",
        "dpd",
    }
    assert forbidden.isdisjoint(feature_store.columns)

