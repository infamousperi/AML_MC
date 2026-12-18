import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ResamplingPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from xsell.config import RANDOM_STATE

ID_COLUMNS = ["account_id", "client_id", "event_month", "district_id", "target"]
CATEGORICAL_FEATURES = ["sex", "region", "frequency"]
BASELINE_NUMERIC_FEATURES = ["age_years", "balance_last_month", "turnover_last_month"]
BASELINE_CATEGORICAL_FEATURES = ["sex", "region"]


PRIOR_YEAR_FEATURES = [
    "balance_mean_prior_year",
    "balance_min_prior_year",
    "credit_volume_mean_prior_year",
    "has_prior_year_history",
    "balance_mean_change_year_over_year",
    "balance_min_change_year_over_year",
]


def numeric_feature_columns(table: pd.DataFrame, include_prior_year: bool = False) -> list[str]:
    excluded = ID_COLUMNS + CATEGORICAL_FEATURES + ([] if include_prior_year else PRIOR_YEAR_FEATURES)
    candidates = table.drop(columns=excluded, errors="ignore")
    return candidates.select_dtypes("number").columns.tolist()


def highly_correlated_pairs(table: pd.DataFrame, columns: list[str], threshold: float) -> pd.DataFrame:
    correlations = table[columns].corr().abs()
    upper = correlations.where(np.triu(np.ones(correlations.shape, dtype=bool), k=1)).stack()
    pairs = upper[upper >= threshold].sort_values(ascending=False)
    return pairs.rename_axis(["feature_kept", "feature_dropped"]).reset_index(name="abs_correlation")


def drop_correlated_features(table: pd.DataFrame, columns: list[str], threshold: float) -> list[str]:
    kept: list[str] = []
    correlations = table[columns].corr().abs()
    for column in columns:
        if (correlations.loc[column, kept] < threshold).all():
            kept.append(column)
    return kept


def make_preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(classifier, numeric: list[str], categorical: list[str], scale: bool = False) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor(numeric, categorical, scale)), ("classifier", classifier)])


def make_logistic_regression(numeric, categorical, class_weight="balanced", C=1.0) -> Pipeline:
    classifier = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)
    return make_pipeline(classifier, numeric, categorical, scale=True)


def make_naive_bayes(numeric, categorical, class_weight="balanced", var_smoothing: float = 1e-9) -> Pipeline:
    priors = [0.5, 0.5] if class_weight == "balanced" else None
    return make_pipeline(GaussianNB(priors=priors, var_smoothing=var_smoothing), numeric, categorical, scale=True)


def make_decision_tree(numeric, categorical, **params) -> Pipeline:
    defaults = {"max_depth": 4, "min_samples_leaf": 30, "class_weight": "balanced", "random_state": RANDOM_STATE}
    return make_pipeline(DecisionTreeClassifier(**defaults | params), numeric, categorical)


def make_random_forest(numeric, categorical, **params) -> Pipeline:
    defaults = {
        "n_estimators": 500,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    return make_pipeline(RandomForestClassifier(**defaults | params), numeric, categorical)


def make_balanced_random_forest(numeric, categorical, **params) -> Pipeline:
    defaults = {
        "n_estimators": 500,
        "min_samples_leaf": 3,
        "sampling_strategy": "all",
        "replacement": True,
        "bootstrap": False,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    return make_pipeline(BalancedRandomForestClassifier(**defaults | params), numeric, categorical)


def make_hist_gradient_boosting(numeric, categorical, **params) -> Pipeline:
    defaults = {"learning_rate": 0.05, "max_leaf_nodes": 15, "class_weight": "balanced", "random_state": RANDOM_STATE}
    return make_pipeline(HistGradientBoostingClassifier(**defaults | params), numeric, categorical)


def make_xgboost(numeric, categorical, positive_weight: float = 1.0, **params) -> Pipeline:
    defaults = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": positive_weight,
        "eval_metric": "logloss",
        "n_jobs": 2,
        "random_state": RANDOM_STATE,
    }
    return make_pipeline(XGBClassifier(**defaults | params), numeric, categorical)


def uses_scaling(model: Pipeline) -> bool:
    numeric_pipeline = model.named_steps["preprocess"].transformers[0][1]
    return "scale" in numeric_pipeline.named_steps


def with_features(model: Pipeline, numeric: list[str], categorical: list[str]) -> Pipeline:
    preprocessor = make_preprocessor(numeric, categorical, scale=uses_scaling(model))
    return clone(model).set_params(preprocess=preprocessor)


def with_random_undersampling(model: Pipeline) -> ResamplingPipeline:
    undersampler = RandomUnderSampler(random_state=RANDOM_STATE)
    return ResamplingPipeline([model.steps[0], ("undersample", undersampler), model.steps[1]])


def with_smote(model: Pipeline, k_neighbors: int = 5) -> ResamplingPipeline:
    oversampler = SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE)
    return ResamplingPipeline([model.steps[0], ("smote", oversampler), model.steps[1]])


def negative_to_positive_ratio(target: pd.Series) -> float:
    return float((target == 0).sum() / (target == 1).sum())


def make_rule_tree(features: list[str], max_depth: int = 3) -> Pipeline:
    return make_decision_tree(features, [], max_depth=max_depth, min_samples_leaf=60, class_weight=None)
