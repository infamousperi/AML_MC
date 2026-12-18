import numpy as np
import pandas as pd

from xsell.exploration.buyer_profile import buyer_rate_by_profile_score, compare_numeric_features, profile_criteria


def make_table(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = np.r_[np.ones(n // 4), np.zeros(n - n // 4)].astype(int)
    return pd.DataFrame(
        {
            "target": target,
            "balance": rng.normal(20_000, 5_000, n) + 20_000 * target,
            "age": rng.normal(45, 10, n) - 5 * target,
            "noise": rng.normal(0, 1, n),
        }
    )


def test_strongest_feature_ranks_first_with_correct_direction():
    comparison = compare_numeric_features(make_table(), ["noise", "age", "balance"])
    assert comparison.index[0] == "balance"
    assert comparison.loc["balance", "univariate_auc"] > 0.9
    assert comparison.loc["age", "univariate_auc"] < 0.5


def test_profile_score_separates_buyers():
    table = make_table()
    criteria = profile_criteria(table, ["balance", "age"], n_criteria=2)
    rates = buyer_rate_by_profile_score(table, criteria)
    assert rates["buyer_rate"].iloc[-1] > rates["buyer_rate"].iloc[0]
