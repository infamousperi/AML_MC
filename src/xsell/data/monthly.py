import numpy as np
import pandas as pd

PURPOSE_FLOW_COLUMNS = ["household", "insurance", "loan_payment", "pension", "sanction_interest"]
OPERATION_FLOW_COLUMNS = ["cash_withdrawal", "cash_deposit", "incoming_transfer", "outgoing_transfer"]
TURNOVER_NAME_PATTERN = {"sum": "{}_volume", "count": "n_{}s"}


def build_account_month_grid(accounts: pd.DataFrame, last_month: int) -> pd.DataFrame:
    months_open = (last_month - accounts["open_month"] + 1).clip(lower=0)
    grid = accounts.loc[accounts.index.repeat(months_open), ["account_id", "open_month"]]
    grid["month"] = grid["open_month"] + grid.groupby("account_id").cumcount()
    return grid[["account_id", "month"]].reset_index(drop=True)


def month_end_balances(transactions: pd.DataFrame) -> pd.Series:
    ordered = transactions.sort_values(["account_id", "booked", "trans_id"])
    return ordered.groupby(["account_id", "month"])["balance"].last()


def monthly_turnover(transactions: pd.DataFrame) -> pd.DataFrame:
    by_direction = transactions.pivot_table(
        index=["account_id", "month"], columns="direction", values="amount", aggfunc=["sum", "count"], fill_value=0
    )
    by_direction.columns = [TURNOVER_NAME_PATTERN[stat].format(direction) for stat, direction in by_direction.columns]
    return by_direction


def monthly_amount_by(transactions: pd.DataFrame, category: str, categories: list[str]) -> pd.DataFrame:
    amounts = transactions[transactions[category].isin(categories)].pivot_table(
        index=["account_id", "month"], columns=category, values="amount", aggfunc="sum", fill_value=0
    )
    return amounts.reindex(columns=categories, fill_value=0).add_suffix("_amount")


def build_monthly_panel(accounts: pd.DataFrame, transactions: pd.DataFrame, last_month: int) -> pd.DataFrame:
    flows = pd.concat(
        [
            monthly_turnover(transactions),
            monthly_amount_by(transactions, "purpose", PURPOSE_FLOW_COLUMNS),
            monthly_amount_by(transactions, "operation", OPERATION_FLOW_COLUMNS),
        ],
        axis=1,
    )
    panel = build_account_month_grid(accounts, last_month).join(flows, on=["account_id", "month"])
    panel[flows.columns] = panel[flows.columns].fillna(0)
    panel = panel.join(month_end_balances(transactions), on=["account_id", "month"])
    panel["balance"] = panel.groupby("account_id")["balance"].ffill()
    panel["turnover"] = panel["credit_volume"] + panel["debit_volume"]
    panel["net_flow"] = panel["credit_volume"] - panel["debit_volume"]
    return panel.astype({column: np.float32 for column in flows.columns})
