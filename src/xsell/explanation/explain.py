import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence, permutation_importance

from xsell.config import RANDOM_STATE


def transformed_feature_names(model) -> list[str]:
    return model.named_steps["preprocess"].get_feature_names_out().tolist()


def logistic_coefficients(model) -> pd.Series:
    coefficients = model.named_steps["classifier"].coef_.ravel()
    return pd.Series(coefficients, index=transformed_feature_names(model)).sort_values(key=np.abs, ascending=False)


def odds_ratio_per_standard_deviation(model) -> pd.Series:
    return np.exp(logistic_coefficients(model)).rename("odds_ratio")


def permutation_importances(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 10) -> pd.DataFrame:
    result = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=1
    )
    return pd.DataFrame({"mean": result.importances_mean, "std": result.importances_std}, index=X.columns)


def compare_permutation_importances(models: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({name: permutation_importances(model, X, y)["mean"] for name, model in models.items()})


def importance_ranks(importances: pd.DataFrame) -> pd.DataFrame:
    return importances.where(importances != 0).rank(ascending=False).astype("Int64")


def tree_shap_explanation(model, X: pd.DataFrame) -> shap.Explanation:
    transformed = pd.DataFrame(
        model.named_steps["preprocess"].transform(X), columns=transformed_feature_names(model), index=X.index
    )
    explanation = shap.TreeExplainer(model.named_steps["classifier"])(transformed)
    return explanation[:, :, 1] if explanation.values.ndim == 3 else explanation


def shap_feature_summary(explanation: shap.Explanation, features: list[str]) -> pd.DataFrame:
    values = pd.DataFrame(explanation.values, columns=explanation.feature_names)[features]
    data = pd.DataFrame(explanation.data, columns=explanation.feature_names)[features]
    return pd.DataFrame(
        {
            "shap_mean_abs": values.abs().mean(),
            "shap_direction": [data[f].corr(values[f], method="spearman") for f in features],
        },
        index=features,
    )


def steepest_partial_dependence_point(model, X: pd.DataFrame, feature: str, grid_resolution: int = 40) -> float:
    X_float = X.astype({feature: float})
    result = partial_dependence(model, X_float, [feature], grid_resolution=grid_resolution, kind="average")
    grid, average = result["grid_values"][0], result["average"][0]
    steepest = int(np.argmax(np.abs(np.diff(average))))
    return float((grid[steepest] + grid[steepest + 1]) / 2)


def descending_rank(values: pd.Series) -> pd.Series:
    return values.rank(ascending=False, method="min").astype(int)


def profile_vs_model_drivers(
    eda_comparison: pd.DataFrame,
    criteria: pd.DataFrame,
    permutation: pd.Series,
    shap_summary: pd.DataFrame,
    partial_dependence_points: dict[str, float],
) -> pd.DataFrame:
    features = list(partial_dependence_points)
    return pd.DataFrame(
        {
            "eda_rank": descending_rank(eda_comparison["separation"]).reindex(features),
            "eda_univariate_auc": eda_comparison["univariate_auc"].reindex(features),
            "profile_threshold": criteria["threshold"].reindex(features),
            "model_permutation_rank": descending_rank(permutation).reindex(features),
            "model_shap_rank": descending_rank(shap_summary["shap_mean_abs"]).reindex(features),
            "shap_direction": shap_summary["shap_direction"].reindex(features),
            "model_steepest_change_at": pd.Series(partial_dependence_points),
        }
    )
