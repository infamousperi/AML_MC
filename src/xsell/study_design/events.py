import numpy as np
import pandas as pd

from xsell.config import LAG_MONTHS, MIN_AGE_YEARS, ROLLUP_MONTHS
from xsell.data.months import month_id_to_timestamp, rollup_window_bounds


def age_in_years(birth_date: pd.Series, event_month: pd.Series) -> pd.Series:
    return (month_id_to_timestamp(event_month) - birth_date.to_numpy()).dt.days / 365.25


def has_full_rollup_history(open_month: pd.Series, event_month: pd.Series) -> pd.Series:
    window_start, _ = rollup_window_bounds(event_month, ROLLUP_MONTHS, LAG_MONTHS)
    return open_month <= window_start


def is_eligible_at_event(frame: pd.DataFrame) -> pd.Series:
    is_adult = age_in_years(frame["birth_date"], frame["event_month"]).to_numpy() >= MIN_AGE_YEARS
    return has_full_rollup_history(frame["open_month"], frame["event_month"]) & is_adult


def buyer_events(base: pd.DataFrame) -> pd.DataFrame:
    return base[base["card_group"] == "buyer"].assign(event_month=lambda df: df["issue_month"].astype(int), target=1)


def eligible_at_month(accounts: pd.DataFrame, month: int) -> pd.DataFrame:
    candidates = accounts.assign(event_month=month)
    return candidates[is_eligible_at_event(candidates)]


def pseudo_event_quotas(buyer_event_months: pd.Series, n_non_buyers: int) -> pd.Series:
    buyers_per_month = buyer_event_months.value_counts().sort_index()
    return np.floor(buyers_per_month * n_non_buyers / len(buyer_event_months)).astype(int)


def non_buyer_events(base: pd.DataFrame, buyer_event_months: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
    available = base[base["card_group"] == "non_buyer"]
    n_ever_eligible = len(eligible_at_month(available, buyer_event_months.max()))
    assigned = []
    for month, quota in pseudo_event_quotas(buyer_event_months, n_ever_eligible).items():
        candidates = eligible_at_month(available, month)
        chosen = candidates.sample(n=min(quota, len(candidates)), random_state=rng)
        assigned.append(chosen)
        available = available.drop(chosen.index)
    return pd.concat(assigned).assign(target=0)


def scoring_events(base: pd.DataFrame, scoring_month: int) -> pd.DataFrame:
    current_non_buyers = base[base["card_group"] == "non_buyer"].assign(event_month=scoring_month)
    return current_non_buyers[is_eligible_at_event(current_non_buyers)]
