import numpy as np
import pandas as pd
from sklearn.base import clone

from xsell.modeling.evaluation import predict_scores, score_predictions
from xsell.study_design.split import buyer_month_quantile, month_label


def fold_start_months(table: pd.DataFrame, n_folds: int, min_train_share: float) -> list[int]:
    shares = np.linspace(min_train_share, 1, n_folds + 1)[:-1]
    return [buyer_month_quantile(table, share) for share in shares]


def expanding_window_folds(
    table: pd.DataFrame, n_folds: int = 5, min_train_share: float = 0.5
) -> list[tuple[np.ndarray, np.ndarray]]:
    starts = fold_start_months(table, n_folds, min_train_share)
    ends = starts[1:] + [int(table["event_month"].max()) + 1]
    months = table["event_month"].to_numpy()
    return [
        (np.flatnonzero(months < start), np.flatnonzero((months >= start) & (months < end)))
        for start, end in zip(starts, ends)
    ]


def summarize_folds(table: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for number, (train_index, validation_index) in enumerate(folds, start=1):
        train, validation = table.iloc[train_index], table.iloc[validation_index]
        rows.append(
            {
                "fold": number,
                "train_until": month_label(int(train["event_month"].max())),
                "validation_period": f"{month_label(int(validation['event_month'].min()))} – {month_label(int(validation['event_month'].max()))}",
                "train_rows": len(train),
                "train_buyers": int(train["target"].sum()),
                "validation_rows": len(validation),
                "validation_buyers": int(validation["target"].sum()),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def evaluate_fold(models: dict, train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, dict[str, float]]:
    scores = {}
    for name, model in models.items():
        fitted = clone(model).fit(train, train["target"])
        scores[name] = score_predictions(validation["target"], predict_scores(fitted, validation))
    return scores


def cross_validate_models(
    models: dict, table: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    frames = []
    for number, (train_index, validation_index) in enumerate(folds, start=1):
        scores = evaluate_fold(models, table.iloc[train_index], table.iloc[validation_index])
        frames.append(pd.DataFrame(scores).T.rename_axis("model").assign(fold=number).reset_index())
    return pd.concat(frames, ignore_index=True)


def summarize_cross_validation(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    summary = results.groupby("model")[metric].agg(["mean", "std", "min", "max"])
    ranks = results.groupby("fold")[metric].rank(ascending=False, method="min")
    summary["times_best"] = (ranks == 1).groupby(results["model"]).sum()
    return summary.sort_values("mean", ascending=False)


def as_interval_table(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    renamed = summary.rename(columns={"mean": "estimate", "min": "ci_lower", "max": "ci_upper"})
    return renamed.reset_index().assign(metric=metric)
