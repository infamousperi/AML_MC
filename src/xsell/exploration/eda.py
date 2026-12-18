import pandas as pd

from xsell.config import LAG_MONTHS, RAW_DATA_DIR, ROLLUP_MONTHS
from xsell.data.loading import read_raw_table
from xsell.study_design.events import age_in_years
from xsell.study_design.split import month_label

RAW_TABLE_KEYS = {
    "account": "account_id",
    "card": "card_id",
    "client": "client_id",
    "disp": "disp_id",
    "district": "A1",
    "loan": "loan_id",
    "order": "order_id",
    "trans": "trans_id",
}
HISTORY_MONTHS_BEFORE_EVENT = 24


def raw_table_overview(data_dir=RAW_DATA_DIR) -> pd.DataFrame:
    rows = []
    for name, key in RAW_TABLE_KEYS.items():
        table = read_raw_table(name, data_dir)
        rows.append(
            {
                "table": name,
                "rows": len(table),
                "columns": table.shape[1],
                "primary_key": key,
                "key_unique": table[key].is_unique,
                "missing_cells": int(table.isna().sum().sum()),
                "question_mark_cells": int((table == "?").sum().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("table")


def raw_category_counts(name: str, column: str, data_dir=RAW_DATA_DIR) -> pd.Series:
    return read_raw_table(name, data_dir)[column].fillna("<missing>").value_counts()


def cards_issued_per_year(cards: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(cards["issued"].dt.year, cards["type"])


def owner_age_at_card_issue(base: pd.DataFrame) -> pd.DataFrame:
    holders = base[base["card_type"].notna()]
    age = age_in_years(holders["birth_date"], holders["issue_month"].astype(int)).to_numpy()
    return holders[["account_id", "card_type"]].assign(age_at_issue=age)


def months_from_account_opening_to_card(base: pd.DataFrame) -> pd.Series:
    buyers = base[base["card_group"] == "buyer"]
    return (buyers["issue_month"] - buyers["open_month"]).rename("months_to_card")


def history_before_event(panel: pd.DataFrame, events: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = panel.merge(events[["account_id", "event_month", "target"]], on="account_id")
    rows = rows.assign(months_before_event=rows["event_month"] - rows["month"])
    rows = rows[rows["months_before_event"].between(1, HISTORY_MONTHS_BEFORE_EVENT)]
    return rows.groupby(["months_before_event", "target"])[column].median().unstack("target")


def rollup_window_months() -> tuple[int, int]:
    return LAG_MONTHS + 1, LAG_MONTHS + ROLLUP_MONTHS


def account_transactions(transactions: pd.DataFrame, account_id: int) -> pd.DataFrame:
    columns = ["booked", "direction", "operation", "purpose", "amount", "balance"]
    return transactions.loc[transactions["account_id"] == account_id, columns].sort_values("booked")


def account_panel_around_event(panel: pd.DataFrame, account_id: int, event_month: int) -> pd.DataFrame:
    history = panel[panel["account_id"] == account_id]
    history = history[history["month"].between(event_month - LAG_MONTHS - ROLLUP_MONTHS - 1, event_month)]
    return history.assign(
        month_label=history["month"].map(month_label),
        role=lambda df: df["month"].map(lambda m: rollup_role(m, event_month)),
    )


def rollup_role(month: int, event_month: int) -> str:
    if month == event_month:
        return "event month"
    if month >= event_month - LAG_MONTHS:
        return "lag month (excluded)"
    if month >= event_month - LAG_MONTHS - ROLLUP_MONTHS:
        return "rollup window"
    return "before window"
