import numpy as np
import pandas as pd

from xsell.config import EXCLUDED_CARD_TYPES, TARGET_CARD_TYPES

DOMICILE_COLUMNS = [
    "district_id",
    "region",
    "urban_ratio",
    "average_salary",
    "unemployment_1996",
    "entrepreneurs_per_1000",
]


def account_owners(dispositions: pd.DataFrame, clients: pd.DataFrame) -> pd.DataFrame:
    owners = dispositions.loc[dispositions["type"] == "owner", ["disp_id", "client_id", "account_id"]]
    return owners.merge(clients, on="client_id")


def count_disponents_per_account(dispositions: pd.DataFrame) -> pd.Series:
    return dispositions[dispositions["type"] == "disponent"].groupby("account_id").size().rename("n_disponents")


def first_card_per_account(cards: pd.DataFrame, dispositions: pd.DataFrame) -> pd.DataFrame:
    account_cards = cards.merge(dispositions[["disp_id", "account_id"]], on="disp_id")
    first_cards = account_cards.sort_values("issued").drop_duplicates("account_id")
    return first_cards[["account_id", "type", "issue_month"]].rename(columns={"type": "card_type"})


def classify_card_group(card_type: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [card_type.isin(TARGET_CARD_TYPES), card_type.isin(EXCLUDED_CARD_TYPES)],
            ["buyer", "excluded_card"],
            default="non_buyer",
        ),
        index=card_type.index,
    )


def build_account_base(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    accounts = tables["accounts"].rename(columns={"district_id": "branch_district_id"})
    base = (
        accounts.merge(account_owners(tables["dispositions"], tables["clients"]), on="account_id")
        .merge(tables["districts"][DOMICILE_COLUMNS], on="district_id", how="left")
        .join(count_disponents_per_account(tables["dispositions"]), on="account_id")
        .merge(first_card_per_account(tables["cards"], tables["dispositions"]), on="account_id", how="left")
    )
    return base.assign(
        n_disponents=base["n_disponents"].fillna(0).astype(int),
        card_group=classify_card_group(base["card_type"]),
    )


def count_by_card_group(frame: pd.DataFrame) -> pd.Series:
    return frame["card_group"].value_counts().reindex(["buyer", "non_buyer", "excluded_card"], fill_value=0)


def population_waterfall(steps: dict[str, pd.DataFrame]) -> pd.DataFrame:
    waterfall = pd.DataFrame({step: count_by_card_group(frame) for step, frame in steps.items()}).T
    return waterfall.assign(total=waterfall.sum(axis=1))
