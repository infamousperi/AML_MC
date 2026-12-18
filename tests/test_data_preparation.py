import numpy as np
import pytest

from xsell.config import LAG_MONTHS, RAW_DATA_DIR, ROLLUP_MONTHS
from xsell.data.loading import load_all_tables
from xsell.data.monthly import build_monthly_panel
from xsell.features.rollup import rollup_window_rows
from xsell.study_design.events import buyer_events, is_eligible_at_event
from xsell.study_design.population import build_account_base

pytestmark = pytest.mark.skipif(not (RAW_DATA_DIR / "trans.csv").exists(), reason="raw data missing")


@pytest.fixture(scope="module")
def tables():
    return load_all_tables()


@pytest.fixture(scope="module")
def panel(tables):
    return build_monthly_panel(tables["accounts"], tables["transactions"], last_month=1998 * 12 + 11)


def test_month_end_balance_matches_last_transaction(tables, panel):
    transactions = tables["transactions"].sort_values(["booked", "trans_id"])
    last_balance = transactions[transactions["account_id"] == 14].groupby("month")["balance"].last()
    account_panel = panel[panel["account_id"] == 14].set_index("month")
    assert np.allclose(account_panel.loc[last_balance.index, "balance"], last_balance)


def test_rollup_window_excludes_lag_and_event_month(tables, panel):
    buyers = buyer_events(build_account_base(tables))
    buyers = buyers[is_eligible_at_event(buyers)]
    window = rollup_window_rows(panel, buyers).merge(buyers[["account_id", "event_month"]], on="account_id")
    assert (window["month"] <= window["event_month"] - LAG_MONTHS - 1).all()
    assert (window.groupby("account_id").size() == ROLLUP_MONTHS).all()


def test_prior_year_features_use_the_window_twelve_months_earlier(tables, panel):
    from xsell.features.rollup import build_feature_table

    buyers = buyer_events(build_account_base(tables))
    buyers = buyers[is_eligible_at_event(buyers)].head(50)
    features = build_feature_table(panel, buyers, tables["loans"]).set_index("account_id")
    account = features["balance_mean_prior_year"].dropna().index[0]
    event_month = int(buyers.loc[buyers["account_id"] == account, "event_month"].iloc[0])
    window_end = event_month - LAG_MONTHS - 1 - 12
    months = panel[
        (panel["account_id"] == account) & panel["month"].between(window_end - ROLLUP_MONTHS + 1, window_end)
    ]
    assert len(months) == ROLLUP_MONTHS
    assert np.isclose(features.loc[account, "balance_mean_prior_year"], months["balance"].mean())
