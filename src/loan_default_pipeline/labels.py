import math

import pandas as pd


LOAN_FACT_COLUMNS = {
    "loan_id",
    "customer_id",
    "loan_start_date",
    "snapshot_date",
    "due_amt",
    "overdue_amt",
}

LABEL_COLUMNS = {
    "loan_id",
    "customer_id",
    "loan_start_date",
    "snapshot_date",
    "mob",
    "dpd",
}


def _require_columns(frame: pd.DataFrame, required: set[str]) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (
        (later.dt.year - earlier.dt.year) * 12
        + later.dt.month
        - earlier.dt.month
    ).astype("int64")


def _first_missed_date(row: pd.Series) -> object:
    missed = int(row["installments_missed"])
    if missed <= 0:
        return pd.NaT
    return row["snapshot_date"] - pd.DateOffset(months=missed)


def derive_loan_facts(loans: pd.DataFrame) -> pd.DataFrame:
    _require_columns(loans, LOAN_FACT_COLUMNS)
    result = loans.copy()
    result["loan_start_date"] = pd.to_datetime(
        result["loan_start_date"], errors="raise"
    )
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )
    result["due_amt"] = pd.to_numeric(result["due_amt"], errors="coerce")
    result["overdue_amt"] = pd.to_numeric(
        result["overdue_amt"], errors="coerce"
    ).fillna(0.0)

    result["mob"] = _months_between(
        result["snapshot_date"], result["loan_start_date"]
    )
    valid_due = result["due_amt"].gt(0)
    result["installments_missed"] = 0
    result.loc[valid_due, "installments_missed"] = (
        result.loc[valid_due, "overdue_amt"]
        .div(result.loc[valid_due, "due_amt"])
        .map(math.ceil)
        .clip(lower=0)
    )
    result["installments_missed"] = result["installments_missed"].astype(
        "int64"
    )
    result["first_missed_date"] = result.apply(_first_missed_date, axis=1)
    result["dpd"] = (
        result["snapshot_date"] - result["first_missed_date"]
    ).dt.days.fillna(0).astype("int64")
    result.loc[result["overdue_amt"].le(0), "dpd"] = 0
    return result


def build_label_store(
    loan_facts: pd.DataFrame,
    mob_cutoff: int = 6,
    dpd_cutoff: int = 30,
) -> pd.DataFrame:
    _require_columns(loan_facts, LABEL_COLUMNS)
    labels = loan_facts.loc[loan_facts["mob"].eq(mob_cutoff)].copy()
    labels = labels.drop_duplicates(subset=["loan_id"], keep="last")
    labels["default_label"] = labels["dpd"].ge(dpd_cutoff).astype("int8")
    labels["label_definition"] = f"{dpd_cutoff}dpd_at_mob{mob_cutoff}"
    labels["label_observation_date"] = labels["snapshot_date"]
    return labels[
        [
            "loan_id",
            "customer_id",
            "loan_start_date",
            "label_observation_date",
            "default_label",
            "label_definition",
        ]
    ].reset_index(drop=True)
