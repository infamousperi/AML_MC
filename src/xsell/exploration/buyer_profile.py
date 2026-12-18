import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.metrics import roc_auc_score


def split_by_target(table: pd.DataFrame, feature: str) -> tuple[pd.Series, pd.Series]:
    values = table[feature]
    return values[table["target"] == 1].dropna(), values[table["target"] == 0].dropna()


def compare_numeric_feature(table: pd.DataFrame, feature: str) -> dict[str, float]:
    buyers, non_buyers = split_by_target(table, feature)
    valid = table[feature].notna()
    return {
        "median_buyers": buyers.median(),
        "median_non_buyers": non_buyers.median(),
        "standardized_difference": (buyers.mean() - non_buyers.mean()) / table[feature].std(),
        "univariate_auc": roc_auc_score(table.loc[valid, "target"], table.loc[valid, feature]),
        "p_value": mannwhitneyu(buyers, non_buyers).pvalue,
    }


def compare_numeric_features(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    comparison = pd.DataFrame({feature: compare_numeric_feature(table, feature) for feature in features}).T
    comparison["separation"] = (comparison["univariate_auc"] - 0.5).abs()
    return comparison.sort_values("separation", ascending=False)


def buyer_rate_by_category(table: pd.DataFrame, column: str) -> pd.DataFrame:
    rates = table.groupby(column, observed=True)["target"].agg(accounts="size", buyers="sum", buyer_rate="mean")
    return rates.sort_values("buyer_rate", ascending=False)


def category_association(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = {}
    for column in columns:
        contingency = pd.crosstab(table[column], table["target"])
        chi2, p_value, _, _ = chi2_contingency(contingency)
        cramers_v = np.sqrt(chi2 / (contingency.to_numpy().sum() * (min(contingency.shape) - 1)))
        rows[column] = {"categories": contingency.shape[0], "chi2": chi2, "p_value": p_value, "cramers_v": cramers_v}
    return pd.DataFrame(rows).T.sort_values("cramers_v", ascending=False)


def strongest_uncorrelated_features(
    comparison: pd.DataFrame, table: pd.DataFrame, n_features: int, max_correlation: float
) -> list[str]:
    correlations = table[comparison.index].corr(method="spearman").abs()
    selected: list[str] = []
    for feature in comparison.index:
        if len(selected) == n_features:
            break
        if (correlations.loc[feature, selected] < max_correlation).all():
            selected.append(feature)
    return selected


def profile_criteria(
    train: pd.DataFrame, features: list[str], n_criteria: int, max_correlation: float = 0.7
) -> pd.DataFrame:
    comparison = compare_numeric_features(train, features)
    distinct_medians = comparison[comparison["median_buyers"] != comparison["median_non_buyers"]]
    strongest = comparison.loc[strongest_uncorrelated_features(distinct_medians, train, n_criteria, max_correlation)]
    midpoint = (strongest["median_buyers"] + strongest["median_non_buyers"]) / 2
    direction = np.where(strongest["univariate_auc"] > 0.5, "above", "below")
    return pd.DataFrame({"threshold": midpoint, "direction": direction, "univariate_auc": strongest["univariate_auc"]})


def meets_criteria(table: pd.DataFrame, criteria: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            feature: table[feature] > rule.threshold if rule.direction == "above" else table[feature] < rule.threshold
            for feature, rule in criteria.iterrows()
        }
    )


def profile_score(table: pd.DataFrame, criteria: pd.DataFrame) -> pd.Series:
    return meets_criteria(table, criteria).sum(axis=1).rename("profile_score")


def buyer_rate_by_profile_score(table: pd.DataFrame, criteria: pd.DataFrame) -> pd.DataFrame:
    scores = profile_score(table, criteria)
    rates = table.groupby(scores)["target"].agg(accounts="size", buyers="sum", buyer_rate="mean")
    return rates.assign(lift=rates["buyer_rate"] / table["target"].mean())


def medians_by_year_and_group(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    labels = table.assign(
        event_year=table["event_month"] // 12, group=table["target"].map({1: "buyer", 0: "non_buyer"})
    )
    return labels.groupby(["event_year", "group"])[features].median()


def buyer_rate_by_score_and_year(table: pd.DataFrame, criteria: pd.DataFrame) -> pd.DataFrame:
    scored = table.assign(profile_score=profile_score(table, criteria), event_year=table["event_month"] // 12)
    return scored.pivot_table(index="profile_score", columns="event_year", values="target", aggfunc="mean")


def profile_persistence(
    table: pd.DataFrame, table_year_before: pd.DataFrame, criteria: pd.DataFrame, min_score: int
) -> pd.DataFrame:
    score_now = profile_score(table, criteria).set_axis(table["account_id"])
    score_before = profile_score(table_year_before, criteria).set_axis(table_year_before["account_id"])
    matching_now = table.set_index("account_id").loc[score_now[score_now >= min_score].index]
    matching_now = matching_now[matching_now.index.isin(score_before.index)]
    status = np.where(
        score_before.reindex(matching_now.index) >= min_score, "already_matching_year_before", "newly_matching"
    )
    return matching_now.groupby(status)["target"].agg(accounts="size", buyers="sum", buyer_rate="mean")
