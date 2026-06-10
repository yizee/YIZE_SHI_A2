import re

import numpy as np
import pandas as pd


APPLICATION_COLUMNS = {"loan_id", "customer_id", "loan_start_date"}


def _require_columns(frame: pd.DataFrame, required: set[str]) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def build_application_base(loans: pd.DataFrame) -> pd.DataFrame:
    required = APPLICATION_COLUMNS | {"tenure", "loan_amt"}
    _require_columns(loans, required)
    base = loans.copy()
    base["loan_start_date"] = pd.to_datetime(
        base["loan_start_date"], errors="raise"
    )
    base = (
        base.sort_values(["loan_id", "loan_start_date"])
        .groupby("loan_id", as_index=False)
        .agg(
            customer_id=("customer_id", "first"),
            loan_start_date=("loan_start_date", "first"),
            loan_tenure=("tenure", "first"),
            loan_amt=("loan_amt", "first"),
        )
    )
    return base.sort_values(["loan_start_date", "loan_id"]).reset_index(
        drop=True
    )


def latest_asof_join(
    applications: pd.DataFrame,
    features: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    _require_columns(applications, APPLICATION_COLUMNS)
    _require_columns(features, {"customer_id", "snapshot_date"})

    left = applications.copy()
    left["loan_start_date"] = pd.to_datetime(
        left["loan_start_date"], errors="raise"
    )
    left["_input_order"] = np.arange(len(left))

    right = features.copy()
    right["snapshot_date"] = pd.to_datetime(
        right["snapshot_date"], errors="raise"
    )
    feature_columns = [
        column
        for column in right.columns
        if column not in {"customer_id", "snapshot_date"}
    ]
    right = right.rename(
        columns={
            "snapshot_date": f"{prefix}_snapshot_date",
            **{
                column: f"{prefix}_{column}"
                for column in feature_columns
            },
        }
    )

    joined = pd.merge_asof(
        left.sort_values(["loan_start_date", "customer_id"]),
        right.sort_values(
            [f"{prefix}_snapshot_date", "customer_id"]
        ),
        by="customer_id",
        left_on="loan_start_date",
        right_on=f"{prefix}_snapshot_date",
        direction="backward",
        allow_exact_matches=True,
    )
    return (
        joined.sort_values("_input_order")
        .drop(columns="_input_order")
        .reset_index(drop=True)
    )


def aggregate_clickstream_asof(
    applications: pd.DataFrame,
    clickstream: pd.DataFrame,
) -> pd.DataFrame:
    _require_columns(applications, APPLICATION_COLUMNS)
    _require_columns(clickstream, {"customer_id", "snapshot_date"})
    click_columns = [
        column for column in clickstream.columns if re.fullmatch(r"fe_\d+", column)
    ]
    if not click_columns:
        raise ValueError("Clickstream data contains no fe_<number> columns")

    base = applications.copy()
    base["loan_start_date"] = pd.to_datetime(
        base["loan_start_date"], errors="raise"
    )
    clicks = clickstream[["customer_id", "snapshot_date", *click_columns]].copy()
    clicks["snapshot_date"] = pd.to_datetime(
        clicks["snapshot_date"], errors="raise"
    )
    candidates = base[
        ["loan_id", "customer_id", "loan_start_date"]
    ].merge(clicks, on="customer_id", how="left")
    available = candidates.loc[
        candidates["snapshot_date"].le(candidates["loan_start_date"])
    ]
    aggregation = {column: "mean" for column in click_columns}
    aggregation["snapshot_date"] = "max"
    aggregated = available.groupby("loan_id", as_index=False).agg(aggregation)
    aggregated = aggregated.rename(
        columns={
            **{column: f"click_{column}" for column in click_columns},
            "snapshot_date": "click_last_snapshot_date",
        }
    )
    result = base.merge(aggregated, on="loan_id", how="left")
    result["has_clickstream"] = (
        result[f"click_{click_columns[0]}"].notna().astype("int8")
    )
    return result


def parse_credit_history_months(values: pd.Series) -> pd.Series:
    text = values.astype("string")
    years = pd.to_numeric(
        text.str.extract(r"(\d+)\s+Years", expand=False), errors="coerce"
    )
    months = pd.to_numeric(
        text.str.extract(r"(\d+)\s+Months", expand=False), errors="coerce"
    )
    present = years.notna() | months.notna()
    total = years.fillna(0).mul(12).add(months.fillna(0)).astype("float64")
    return total.where(present)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce")
    numerator = pd.to_numeric(numerator, errors="coerce")
    return numerator.div(denominator.where(denominator.gt(0)))


def _count_loan_types(value: object) -> int:
    if pd.isna(value) or not str(value).strip():
        return 0
    normalized = re.sub(r",?\s+and\s+", ",", str(value), flags=re.IGNORECASE)
    return len([part for part in normalized.split(",") if part.strip()])


def add_financial_features(financials: pd.DataFrame) -> pd.DataFrame:
    required = {
        "annual_income",
        "monthly_inhand_salary",
        "outstanding_debt",
        "total_emi_per_month",
        "monthly_balance",
        "num_credit_inquiries",
        "num_of_loan",
        "type_of_loan",
        "credit_history_age",
    }
    _require_columns(financials, required)
    result = financials.copy()
    result["credit_history_months"] = parse_credit_history_months(
        result["credit_history_age"]
    )
    result["debt_to_income"] = _safe_ratio(
        result["outstanding_debt"], result["annual_income"]
    )
    result["emi_to_salary"] = _safe_ratio(
        result["total_emi_per_month"], result["monthly_inhand_salary"]
    )
    result["repayment_ability"] = (
        pd.to_numeric(result["monthly_inhand_salary"], errors="coerce")
        - pd.to_numeric(result["total_emi_per_month"], errors="coerce")
    )
    result["balance_to_debt"] = _safe_ratio(
        result["monthly_balance"], result["outstanding_debt"]
    )
    result["inquiries_per_loan"] = _safe_ratio(
        result["num_credit_inquiries"], result["num_of_loan"]
    )
    result["num_loan_types"] = result["type_of_loan"].map(_count_loan_types)
    return result
