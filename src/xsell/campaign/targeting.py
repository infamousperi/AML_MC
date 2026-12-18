import numpy as np
import pandas as pd

from xsell.modeling.evaluation import top_fraction_mask


def top_fraction_accounts(model, table: pd.DataFrame, fraction: float) -> set[int]:
    scores = model.predict_proba(table)[:, 1]
    return set(table.loc[top_fraction_mask(scores, fraction), "account_id"])


def jaccard_index(first: set, second: set) -> float:
    return len(first & second) / len(first | second)


def overlap_matrix(account_sets: dict[str, set]) -> pd.DataFrame:
    names = list(account_sets)
    return pd.DataFrame(
        [[jaccard_index(account_sets[a], account_sets[b]) for b in names] for a in names], index=names, columns=names
    )


def top_list_overlaps(models: dict, table: pd.DataFrame, fraction: float) -> pd.DataFrame:
    return overlap_matrix({name: top_fraction_accounts(model, table, fraction) for name, model in models.items()})


def rank_customers(model, table: pd.DataFrame) -> pd.DataFrame:
    ranked = table[["account_id", "client_id"]].assign(purchase_probability=model.predict_proba(table)[:, 1])
    ranked = ranked.sort_values("purchase_probability", ascending=False, kind="stable").reset_index(drop=True)
    return ranked.assign(rank=np.arange(1, len(ranked) + 1), top_percent=lambda df: np.ceil(df["rank"] / len(df) * 100))


def campaign_list(model, scoring_table: pd.DataFrame, fraction: float) -> pd.DataFrame:
    ranked = rank_customers(model, scoring_table)
    return ranked.head(int(np.ceil(fraction * len(ranked))))


def target_group_profile(
    scoring_table: pd.DataFrame, selected_accounts: pd.Series, features: list[str]
) -> pd.DataFrame:
    is_selected = scoring_table["account_id"].isin(selected_accounts)
    return pd.DataFrame(
        {
            "target_group_median": scoring_table.loc[is_selected, features].median(),
            "other_customers_median": scoring_table.loc[~is_selected, features].median(),
        }
    ).assign(ratio=lambda df: df["target_group_median"] / df["other_customers_median"].replace(0, np.nan))


def categorical_share(scoring_table: pd.DataFrame, selected_accounts: pd.Series, column: str) -> pd.DataFrame:
    group = np.where(scoring_table["account_id"].isin(selected_accounts), "target_group", "other_customers")
    return pd.crosstab(scoring_table[column], group, normalize="columns")


def buyer_rate_by_quantile(table: pd.DataFrame, feature: str, n_bins: int = 5) -> pd.DataFrame:
    bins = pd.qcut(table[feature], n_bins, duplicates="drop")
    return table.groupby(bins, observed=True)["target"].agg(accounts="size", buyer_rate="mean")


def target_group_shares(
    scoring_table: pd.DataFrame, selected_accounts: pd.Series, indicators: dict[str, pd.Series]
) -> pd.DataFrame:
    is_selected = scoring_table["account_id"].isin(selected_accounts)
    return pd.DataFrame(
        {name: [values[is_selected].mean(), values[~is_selected].mean()] for name, values in indicators.items()},
        index=["target_group_share", "other_customers_share"],
    ).T


def potential_buyers_by_profile(scoring_table: pd.DataFrame, profile_scores: pd.Series, min_score: int) -> pd.DataFrame:
    selected = scoring_table.loc[profile_scores >= min_score, ["account_id", "client_id"]]
    return selected.assign(profile_score=profile_scores[profile_scores >= min_score]).reset_index(drop=True)


def profile_and_model_agreement(profile_accounts: set, model_accounts: set) -> pd.Series:
    shared = profile_accounts & model_accounts
    return pd.Series(
        {
            "profile_list": len(profile_accounts),
            "model_list": len(model_accounts),
            "in_both": len(shared),
            "share_of_profile_list_in_model_list": len(shared) / len(profile_accounts),
            "share_of_model_list_in_profile_list": len(shared) / len(model_accounts),
            "jaccard": jaccard_index(profile_accounts, model_accounts),
        }
    )
