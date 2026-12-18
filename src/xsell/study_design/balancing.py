import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from xsell.study_design.events import is_eligible_at_event


def undersample_to_balance(table: pd.DataFrame, random_state: int) -> pd.DataFrame:
    buyers = table[table["target"] == 1]
    non_buyers = table[table["target"] == 0].sample(len(buyers), random_state=random_state)
    return pd.concat([buyers, non_buyers]).sort_values("account_id").reset_index(drop=True)


def eligible_near_month(
    accounts: pd.DataFrame, month: int, tolerance_months: int, rng: np.random.Generator
) -> pd.DataFrame:
    offsets = rng.integers(-tolerance_months, tolerance_months + 1, len(accounts))
    candidates = accounts.assign(event_month=month + offsets)
    return candidates[is_eligible_at_event(candidates)]


def date_matched_non_buyer_events(
    base: pd.DataFrame, buyer_event_months: pd.Series, rng: np.random.Generator, tolerance_months: int = 1
) -> pd.DataFrame:
    available = base[base["card_group"] == "non_buyer"]
    matched = []
    for month, n_buyers in buyer_event_months.value_counts().sort_index().items():
        candidates = eligible_near_month(available, month, tolerance_months, rng)
        chosen = candidates.sample(n=min(n_buyers, len(candidates)), random_state=rng)
        matched.append(chosen)
        available = available.drop(chosen.index)
    return pd.concat(matched).assign(target=0)


def smote_synthetic_buyers(table: pd.DataFrame, features: list[str], random_state: int) -> pd.DataFrame:
    X = table[features].fillna(table[features].median())
    resampled, target = SMOTE(random_state=random_state).fit_resample(X, table["target"])
    return resampled.iloc[len(table) :][target.iloc[len(table) :] == 1].reset_index(drop=True)
