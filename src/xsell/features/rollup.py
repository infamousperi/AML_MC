import numpy as np
import pandas as pd

from xsell.config import LAG_MONTHS, ROLLUP_MONTHS
from xsell.data.monthly import OPERATION_FLOW_COLUMNS, PURPOSE_FLOW_COLUMNS
from xsell.data.months import rollup_window_bounds
from xsell.study_design.events import age_in_years

ACTIVITY_COLUMNS = ["turnover", "credit_volume", "debit_volume", "n_credits", "n_debits"]
TREND_COLUMNS = ["balance", "turnover", "credit_volume"]
AMOUNT_COLUMNS = [f"{name}_amount" for name in PURPOSE_FLOW_COLUMNS + OPERATION_FLOW_COLUMNS]
RECENT_MONTHS = 3
PRIOR_YEAR_OFFSET_MONTHS = 12
PRIOR_YEAR_COLUMNS = {"balance": ["mean", "min"], "credit_volume": ["mean"]}
STATIC_COLUMNS = [
    "account_id",
    "client_id",
    "event_month",
    "sex",
    "district_id",
    "region",
    "frequency",
    "urban_ratio",
    "average_salary",
    "unemployment_1996",
    "entrepreneurs_per_1000",
]


def rollup_window_rows(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    window_start, window_end = rollup_window_bounds(events["event_month"], ROLLUP_MONTHS, LAG_MONTHS)
    keys = pd.DataFrame({"account_id": events["account_id"], "window_start": window_start, "window_end": window_end})
    rows = panel.merge(keys, on="account_id")
    rows = rows[rows["month"].between(rows["window_start"], rows["window_end"])]
    return rows.assign(months_before_window_end=rows["window_end"] - rows["month"])


def summarize_columns(window: pd.DataFrame, columns: list[str], statistics: list[str]) -> pd.DataFrame:
    summary = window.groupby("account_id")[columns].agg(statistics)
    summary.columns = [f"{column}_{statistic}" for column, statistic in summary.columns]
    return summary


def values_at_window_month(
    window: pd.DataFrame, columns: list[str], months_before_end: int, suffix: str
) -> pd.DataFrame:
    selected = window[window["months_before_window_end"] == months_before_end]
    return selected.set_index("account_id")[columns].add_suffix(suffix)


def linear_trend_slopes(window: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    centered_time = (ROLLUP_MONTHS - 1) / 2 - window["months_before_window_end"]
    weighted = window[columns].mul(centered_time, axis=0).groupby(window["account_id"]).sum()
    return (weighted / (centered_time**2).groupby(window["account_id"]).sum().to_numpy()[:, None]).add_suffix("_trend")


def recent_to_window_ratios(window: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    recent = window[window["months_before_window_end"] < RECENT_MONTHS].groupby("account_id")[columns].mean()
    overall = window.groupby("account_id")[columns].mean()
    return (recent / overall.replace(0, np.nan)).add_suffix("_recent_ratio")


def negative_balance_share(window: pd.DataFrame) -> pd.Series:
    return (window["balance"] < 0).groupby(window["account_id"]).mean().rename("negative_balance_share")


def behavioural_features(window: pd.DataFrame) -> pd.DataFrame:
    features = pd.concat(
        [
            summarize_columns(window, ["balance"], ["mean", "std", "min", "max"]),
            summarize_columns(window, ACTIVITY_COLUMNS, ["mean", "std"]),
            summarize_columns(window, AMOUNT_COLUMNS, ["mean"]),
            values_at_window_month(window, ["balance", "turnover"], 0, "_last_month"),
            values_at_window_month(window, ["balance"], ROLLUP_MONTHS - 1, "_first_month"),
            linear_trend_slopes(window, TREND_COLUMNS),
            recent_to_window_ratios(window, ["balance", "turnover"]),
            negative_balance_share(window),
        ],
        axis=1,
    )
    return features.assign(balance_change=features["balance_last_month"] - features.pop("balance_first_month"))


def loan_features(events: pd.DataFrame, loans: pd.DataFrame) -> pd.DataFrame:
    _, window_end = rollup_window_bounds(events["event_month"], ROLLUP_MONTHS, LAG_MONTHS)
    known_loans = events[["account_id"]].assign(window_end=window_end).merge(loans, on="account_id")
    known_loans = known_loans[known_loans["granted_month"] <= known_loans["window_end"]]
    return known_loans.set_index("account_id")[["amount", "payments", "duration"]].add_prefix("loan_")


def static_features(events: pd.DataFrame) -> pd.DataFrame:
    return events[STATIC_COLUMNS].assign(
        age_years=age_in_years(events["birth_date"], events["event_month"]).to_numpy(),
        account_age_months=events["event_month"] - events["open_month"],
        has_disponent=(events["n_disponents"] > 0).astype(int),
    )


def complete_windows_only(window: pd.DataFrame) -> pd.DataFrame:
    months_per_account = window.groupby("account_id")["month"].transform("size")
    return window[months_per_account == ROLLUP_MONTHS]


def prior_year_features(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    shifted_events = events.assign(event_month=events["event_month"] - PRIOR_YEAR_OFFSET_MONTHS)
    window = complete_windows_only(rollup_window_rows(panel, shifted_events))
    summary = window.groupby("account_id").agg(PRIOR_YEAR_COLUMNS)
    summary.columns = [f"{column}_{statistic}_prior_year" for column, statistic in summary.columns]
    return summary


def add_year_over_year_changes(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(
        has_prior_year_history=table["balance_mean_prior_year"].notna().astype(int),
        balance_mean_change_year_over_year=table["balance_mean"] - table["balance_mean_prior_year"],
        balance_min_change_year_over_year=table["balance_min"] - table["balance_min_prior_year"],
    )


def build_feature_table(panel: pd.DataFrame, events: pd.DataFrame, loans: pd.DataFrame) -> pd.DataFrame:
    window = rollup_window_rows(panel, events)
    table = (
        static_features(events)
        .join(behavioural_features(window), on="account_id")
        .join(prior_year_features(panel, events), on="account_id")
        .join(loan_features(events, loans), on="account_id")
    )
    table = add_year_over_year_changes(table)
    table["has_loan"] = table["loan_amount"].notna().astype(int)
    table[["loan_amount", "loan_payments", "loan_duration"]] = table[
        ["loan_amount", "loan_payments", "loan_duration"]
    ].fillna(0)
    if "target" in events:
        table["target"] = events["target"].to_numpy()
    return table.sort_values("account_id").reset_index(drop=True)
