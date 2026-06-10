import re

import numpy as np
import pandas as pd

from loan_default_pipeline.features import (
    add_financial_features,
    aggregate_clickstream_asof,
    build_application_base,
    latest_asof_join,
)
from loan_default_pipeline.labels import (
    build_label_store as derive_label_store,
    derive_loan_facts,
)


FINANCIAL_NUMERIC_COLUMNS = [
    "annual_income",
    "monthly_inhand_salary",
    "num_bank_accounts",
    "num_credit_card",
    "interest_rate",
    "num_of_loan",
    "delay_from_due_date",
    "num_of_delayed_payment",
    "changed_credit_limit",
    "num_credit_inquiries",
    "outstanding_debt",
    "credit_utilization_ratio",
    "total_emi_per_month",
    "amount_invested_monthly",
    "monthly_balance",
]

LOAN_NUMERIC_COLUMNS = [
    "tenure",
    "installment_num",
    "loan_amt",
    "due_amt",
    "paid_amt",
    "overdue_amt",
    "balance",
]

MISSING_MARKERS = {"", "_", "_______", "!@9#%8", "nan", "none", "null"}


def standardize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", column.strip()))
        .strip("_")
        .lower()
        for column in result.columns
    ]
    return result


def _clean_numeric(values: pd.Series) -> pd.Series:
    cleaned = (
        values.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace({"": pd.NA, "-": pd.NA, ".": pd.NA, "-.": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _clean_categorical(values: pd.Series) -> pd.Series:
    cleaned = values.astype("string").str.strip()
    return cleaned.mask(cleaned.str.lower().isin(MISSING_MARKERS))


def clean_attributes(raw: pd.DataFrame) -> pd.DataFrame:
    result = standardize_column_names(raw)
    required = {"customer_id", "age", "occupation", "snapshot_date"}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Missing attribute columns: {', '.join(missing)}")
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )
    result["age"] = _clean_numeric(result["age"]).where(
        lambda values: values.between(18, 100)
    )
    result["occupation"] = _clean_categorical(result["occupation"])
    return (
        result[["customer_id", "age", "occupation", "snapshot_date"]]
        .dropna(subset=["customer_id", "snapshot_date"])
        .drop_duplicates(["customer_id", "snapshot_date"], keep="last")
        .reset_index(drop=True)
    )


def clean_financials(raw: pd.DataFrame) -> pd.DataFrame:
    result = standardize_column_names(raw)
    required = {
        "customer_id",
        "snapshot_date",
        "type_of_loan",
        "credit_mix",
        "credit_history_age",
        "payment_of_min_amount",
        "payment_behaviour",
        *FINANCIAL_NUMERIC_COLUMNS,
    }
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Missing financial columns: {', '.join(missing)}")
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )
    for column in FINANCIAL_NUMERIC_COLUMNS:
        result[column] = _clean_numeric(result[column])
    for column in [
        "type_of_loan",
        "credit_mix",
        "credit_history_age",
        "payment_of_min_amount",
        "payment_behaviour",
    ]:
        result[column] = _clean_categorical(result[column])
    result = result.dropna(subset=["customer_id", "snapshot_date"])
    return result.drop_duplicates(
        ["customer_id", "snapshot_date"], keep="last"
    ).reset_index(drop=True)


def clean_clickstream(raw: pd.DataFrame) -> pd.DataFrame:
    result = standardize_column_names(raw)
    feature_columns = [f"fe_{index}" for index in range(1, 21)]
    required = {"customer_id", "snapshot_date", *feature_columns}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Missing clickstream columns: {', '.join(missing)}")
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )
    for column in feature_columns:
        result[column] = _clean_numeric(result[column])
    return (
        result[["customer_id", "snapshot_date", *feature_columns]]
        .dropna(subset=["customer_id", "snapshot_date"])
        .drop_duplicates(["customer_id", "snapshot_date"], keep="last")
        .reset_index(drop=True)
    )


def clean_loans(raw: pd.DataFrame) -> pd.DataFrame:
    result = standardize_column_names(raw)
    required = {
        "loan_id",
        "customer_id",
        "loan_start_date",
        "snapshot_date",
        *LOAN_NUMERIC_COLUMNS,
    }
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Missing loan columns: {', '.join(missing)}")
    result["loan_start_date"] = pd.to_datetime(
        result["loan_start_date"], errors="raise"
    )
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )
    for column in LOAN_NUMERIC_COLUMNS:
        result[column] = _clean_numeric(result[column])
    result = result.dropna(
        subset=["loan_id", "customer_id", "loan_start_date", "snapshot_date"]
    ).drop_duplicates()
    return derive_loan_facts(result.reset_index(drop=True))


def _feature_columns_only(joined: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    return joined[
        ["loan_id", *[column for column in joined if column not in base.columns]]
    ]


def build_feature_store(
    loans: pd.DataFrame,
    attributes: pd.DataFrame,
    financials: pd.DataFrame,
    clickstream: pd.DataFrame,
) -> pd.DataFrame:
    base = build_application_base(loans)
    join_base = base[["loan_id", "customer_id", "loan_start_date"]]

    attr_joined = latest_asof_join(join_base, attributes, prefix="attr")

    engineered_financials = add_financial_features(financials).drop(
        columns=["credit_history_age", "type_of_loan"]
    )
    fin_joined = latest_asof_join(
        join_base, engineered_financials, prefix="fin"
    )
    click_joined = aggregate_clickstream_asof(join_base, clickstream)

    feature_store = (
        base.merge(
            _feature_columns_only(attr_joined, join_base),
            on="loan_id",
            how="left",
        )
        .merge(
            _feature_columns_only(fin_joined, join_base),
            on="loan_id",
            how="left",
        )
        .merge(
            _feature_columns_only(click_joined, join_base),
            on="loan_id",
            how="left",
        )
    )
    feature_store["application_month"] = (
        feature_store["loan_start_date"].dt.to_period("M").dt.to_timestamp()
    )
    numeric = feature_store.select_dtypes(include="number").columns
    feature_store[numeric] = feature_store[numeric].replace(
        [np.inf, -np.inf], np.nan
    )
    feature_store = feature_store.sort_values(
        ["loan_start_date", "loan_id"]
    ).reset_index(drop=True)
    return feature_store


def build_label_store(loans: pd.DataFrame) -> pd.DataFrame:
    return derive_label_store(loans).sort_values(
        ["loan_start_date", "loan_id"]
    ).reset_index(drop=True)


def build_gold_tables(
    loans: pd.DataFrame,
    attributes: pd.DataFrame,
    financials: pd.DataFrame,
    clickstream: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_store = build_feature_store(
        loans, attributes, financials, clickstream
    )
    label_store = build_label_store(loans)
    return feature_store, label_store
