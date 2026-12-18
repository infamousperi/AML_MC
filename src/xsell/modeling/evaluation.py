import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TOP_FRACTIONS = (0.05, 0.10)


def descending_order_with_random_ties(scores, seed: int = 0) -> np.ndarray:
    random_tiebreak = np.random.default_rng(seed).random(len(scores))
    return np.lexsort((random_tiebreak, -np.asarray(scores)))


def top_fraction_mask(scores: np.ndarray, fraction: float) -> np.ndarray:
    n_selected = int(np.ceil(fraction * len(scores)))
    mask = np.zeros(len(scores), dtype=bool)
    mask[descending_order_with_random_ties(scores)[:n_selected]] = True
    return mask


def precision_at_fraction(y_true, scores, fraction: float) -> float:
    return float(np.asarray(y_true)[top_fraction_mask(scores, fraction)].mean())


def lift_at_fraction(y_true, scores, fraction: float) -> float:
    return precision_at_fraction(y_true, scores, fraction) / float(np.mean(y_true))


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def score_predictions(y_true, scores) -> dict[str, float]:
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        **{f"lift_top_{int(f * 100)}": lift_at_fraction(y_true, scores, f) for f in TOP_FRACTIONS},
        **{f"precision_top_{int(f * 100)}": precision_at_fraction(y_true, scores, f) for f in TOP_FRACTIONS},
        "brier": brier_score_loss(y_true, scores),
    }


def evaluate_models(models: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({name: score_predictions(y, predict_scores(model, X)) for name, model in models.items()}).T


def train_validation_scores(models: dict, train: pd.DataFrame, validation: pd.DataFrame, metric: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "train": evaluate_models(models, train, train["target"])[metric],
            "validation": evaluate_models(models, validation, validation["target"])[metric],
        }
    )


def bootstrap_scores(y_true, scores, n_resamples: int, rng: np.random.Generator) -> pd.DataFrame:
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    samples = (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_resamples))
    return pd.DataFrame([score_predictions(y_true[i], scores[i]) for i in samples if y_true[i].any()])


def metrics_with_intervals(y_true, scores, n_resamples: int = 500, seed: int = 0) -> pd.DataFrame:
    resampled = bootstrap_scores(y_true, scores, n_resamples, np.random.default_rng(seed))
    return pd.DataFrame(
        {
            "estimate": pd.Series(score_predictions(y_true, scores)),
            "ci_lower": resampled.quantile(0.025),
            "ci_upper": resampled.quantile(0.975),
        }
    )


def evaluate_models_with_intervals(models: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    frames = [metrics_with_intervals(y, predict_scores(model, X)).assign(model=name) for name, model in models.items()]
    return pd.concat(frames).rename_axis("metric").reset_index()


def paired_bootstrap_difference(y_true, scores_a, scores_b, n_resamples: int = 1000, seed: int = 0) -> dict[str, float]:
    y_true, scores_a, scores_b = map(np.asarray, (y_true, scores_a, scores_b))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_resamples):
        sample = rng.integers(0, len(y_true), len(y_true))
        if y_true[sample].any():
            differences.append(
                average_precision_score(y_true[sample], scores_a[sample])
                - average_precision_score(y_true[sample], scores_b[sample])
            )
    differences = np.array(differences)
    return {
        "pr_auc_difference": average_precision_score(y_true, scores_a) - average_precision_score(y_true, scores_b),
        "ci_lower": float(np.quantile(differences, 0.025)),
        "ci_upper": float(np.quantile(differences, 0.975)),
        "share_resamples_better": float((differences > 0).mean()),
    }


def compare_to_reference(models: dict, reference: str, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    reference_scores = predict_scores(models[reference], X)
    rows = {
        name: paired_bootstrap_difference(y, predict_scores(model, X), reference_scores)
        for name, model in models.items()
        if name != reference
    }
    return pd.DataFrame(rows).T.sort_values("pr_auc_difference", ascending=False)


def gains_table(y_true, scores, n_segments: int = 20) -> pd.DataFrame:
    ranked = pd.DataFrame({"target": np.asarray(y_true), "score": np.asarray(scores)})
    ranked = ranked.iloc[descending_order_with_random_ties(scores)].reset_index(drop=True)
    ranked["segment"] = np.arange(len(ranked)) * n_segments // len(ranked) + 1
    table = ranked.groupby("segment")["target"].agg(contacted="size", buyers="sum")
    table["share_contacted"] = table["contacted"].cumsum() / len(ranked)
    table["response_rate"] = table["buyers"] / table["contacted"]
    table["cumulative_response_rate"] = table["buyers"].cumsum() / table["contacted"].cumsum()
    table["cumulative_lift"] = table["cumulative_response_rate"] / ranked["target"].mean()
    table["captured_buyers"] = table["buyers"].cumsum() / ranked["target"].sum()
    return table


def threshold_metrics(y_true, scores, threshold: float = 0.5) -> dict[str, float]:
    predicted = np.asarray(scores) >= threshold
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
    }


def mean_scores_on_tables(model, tables: list[pd.DataFrame]) -> pd.Series:
    rows = []
    for table in tables:
        scores = predict_scores(model, table)
        rows.append(score_predictions(table["target"], scores) | threshold_metrics(table["target"], scores))
    return pd.DataFrame(rows).mean()


def natural_vs_balanced_scores(
    models: dict, natural_table: pd.DataFrame, balanced_tables: list[pd.DataFrame]
) -> pd.DataFrame:
    frames = {}
    for name, model in models.items():
        frames[(name, "natural")] = mean_scores_on_tables(model, [natural_table])
        frames[(name, "balanced_1_to_1")] = mean_scores_on_tables(model, balanced_tables)
    return pd.DataFrame(frames).T
