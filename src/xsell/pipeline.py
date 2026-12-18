from pathlib import Path

import numpy as np
import pandas as pd

from xsell.config import PROCESSED_DATA_DIR, RANDOM_STATE, RAW_DATA_DIR, SCORING_MONTH, TEST_SHARE, VALIDATION_SHARE
from xsell.data.loading import load_all_tables
from xsell.data.monthly import build_monthly_panel
from xsell.data.months import month_label_to_id
from xsell.features.rollup import build_feature_table
from xsell.study_design.balancing import date_matched_non_buyer_events
from xsell.study_design.events import (
    buyer_events,
    is_eligible_at_event,
    non_buyer_events,
    scoring_events,
)
from xsell.study_design.population import build_account_base, population_waterfall
from xsell.study_design.split import split_out_of_time, summarize_split


def build_modeling_events(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    buyers = buyer_events(base)
    eligible_buyers = buyers[is_eligible_at_event(buyers)]
    non_buyers = non_buyer_events(base, eligible_buyers["event_month"], rng)
    return pd.concat([eligible_buyers, non_buyers], ignore_index=True)


def build_waterfall(base: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    return population_waterfall(
        {
            "all_accounts": base,
            "without_excluded_cards": base[base["card_group"] != "excluded_card"],
            "eligible_at_event": events,
        }
    )


def build_datasets(data_dir: Path = RAW_DATA_DIR, random_state: int = RANDOM_STATE) -> dict[str, pd.DataFrame]:
    tables = load_all_tables(data_dir)
    scoring_month = month_label_to_id(SCORING_MONTH)
    panel = build_monthly_panel(tables["accounts"], tables["transactions"], last_month=scoring_month - 1)
    base = build_account_base(tables)
    events = build_modeling_events(base, np.random.default_rng(random_state))
    modeling = build_feature_table(panel, events, tables["loans"])
    parts = split_out_of_time(modeling, VALIDATION_SHARE, TEST_SHARE)
    return {
        "monthly_panel": panel,
        "account_base": base,
        "events": events,
        "modeling": modeling,
        **parts,
        "scoring": build_feature_table(panel, scoring_events(base, scoring_month), tables["loans"]),
        "waterfall": build_waterfall(base, events),
        "split_summary": summarize_split(parts),
    }


def build_date_matched_balanced_split(
    datasets: dict, loans: pd.DataFrame, seed: int, excluded_non_buyers: set | None = None
) -> dict[str, pd.DataFrame]:
    buyers = datasets["events"][datasets["events"]["target"] == 1]
    base = datasets["account_base"]
    candidate_base = base[~base["account_id"].isin(excluded_non_buyers or set())]
    non_buyers = date_matched_non_buyer_events(candidate_base, buyers["event_month"], np.random.default_rng(seed))
    events = pd.concat([buyers, non_buyers], ignore_index=True)
    table = build_feature_table(datasets["monthly_panel"], events, loans)
    return split_out_of_time(table, VALIDATION_SHARE, TEST_SHARE)


def build_feature_table_year_before(datasets: dict, loans: pd.DataFrame, offset_months: int = 12) -> pd.DataFrame:
    events = datasets["events"].assign(event_month=datasets["events"]["event_month"] - offset_months)
    return build_feature_table(datasets["monthly_panel"], events[is_eligible_at_event(events)], loans)


def save_datasets(datasets: dict[str, pd.DataFrame], output_dir: Path = PROCESSED_DATA_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in datasets.items():
        frame.to_parquet(output_dir / f"{name}.parquet")


if __name__ == "__main__":
    datasets = build_datasets()
    save_datasets(datasets)
    print(datasets["waterfall"], datasets["split_summary"], sep="\n\n")
