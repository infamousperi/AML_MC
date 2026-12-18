import pandas as pd

from xsell.study_design.balancing import undersample_to_balance


def test_undersampling_keeps_all_buyers_and_balances_classes():
    table = pd.DataFrame({"account_id": range(100), "target": [1] * 10 + [0] * 90})
    balanced = undersample_to_balance(table, random_state=0)
    assert balanced["target"].sum() == 10
    assert len(balanced) == 20


def test_date_matched_sampling_draws_one_eligible_non_buyer_per_buyer():
    import numpy as np

    from xsell.study_design.balancing import date_matched_non_buyer_events
    from xsell.study_design.events import is_eligible_at_event

    base = pd.DataFrame(
        {
            "account_id": range(50),
            "card_group": "non_buyer",
            "open_month": 1990 * 12,
            "birth_date": pd.Timestamp("1960-01-01"),
        }
    )
    buyer_months = pd.Series([1995 * 12] * 3 + [1996 * 12] * 2)
    matched = date_matched_non_buyer_events(base, buyer_months, np.random.default_rng(0))
    assert len(matched) == 5
    assert matched["account_id"].is_unique
    assert is_eligible_at_event(matched).all()
