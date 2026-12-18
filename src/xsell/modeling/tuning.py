import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

from xsell.config import RANDOM_STATE

PARAMETER_DISTRIBUTIONS = {
    "logistic_regression": {
        "classifier__C": loguniform(1e-3, 1e2),
        "classifier__class_weight": ["balanced"],
    },
    "decision_tree": {
        "classifier__max_depth": randint(2, 12),
        "classifier__min_samples_leaf": randint(5, 100),
        "classifier__max_features": [None, "sqrt", 0.5],
        "classifier__criterion": ["gini", "entropy"],
        "classifier__class_weight": ["balanced"],
    },
    "naive_bayes": {
        "classifier__var_smoothing": loguniform(1e-12, 1e-1),
    },
    "random_forest": {
        "classifier__n_estimators": randint(200, 800),
        "classifier__max_depth": [None, 4, 6, 8, 12],
        "classifier__min_samples_leaf": randint(1, 40),
        "classifier__max_features": ["sqrt", 0.2, 0.35, 0.5],
        "classifier__class_weight": ["balanced_subsample"],
    },
    "xgboost": {
        "classifier__n_estimators": randint(100, 600),
        "classifier__learning_rate": loguniform(0.01, 0.2),
        "classifier__max_depth": randint(2, 6),
        "classifier__min_child_weight": randint(1, 20),
        "classifier__subsample": uniform(0.6, 0.4),
        "classifier__colsample_bytree": uniform(0.4, 0.6),
        "classifier__reg_lambda": loguniform(0.1, 20),
    },
}


def train_validation_fold(n_train: int, n_validation: int) -> PredefinedSplit:
    return PredefinedSplit(np.r_[np.full(n_train, -1), np.zeros(n_validation, dtype=int)])


def tune_on_validation(model, distributions: dict, train: pd.DataFrame, validation: pd.DataFrame, n_iter: int = 40):
    development = pd.concat([train, validation], ignore_index=True)
    search = RandomizedSearchCV(
        model,
        distributions,
        n_iter=n_iter,
        scoring="average_precision",
        cv=train_validation_fold(len(train), len(validation)),
        refit=False,
        random_state=RANDOM_STATE,
        return_train_score=True,
        n_jobs=1,
    )
    return search.fit(development, development["target"])


def fit_with_best_parameters(model, search: RandomizedSearchCV, X: pd.DataFrame, y: pd.Series):
    return clone(model).set_params(**search.best_params_).fit(X, y)


def search_summary(search: RandomizedSearchCV, top: int = 5) -> pd.DataFrame:
    results = pd.DataFrame(search.cv_results_).rename(
        columns={"mean_test_score": "validation_pr_auc", "mean_train_score": "train_pr_auc"}
    )
    columns = ["rank_test_score", "validation_pr_auc", "train_pr_auc", "params"]
    return results.sort_values("rank_test_score")[columns].head(top).reset_index(drop=True)
