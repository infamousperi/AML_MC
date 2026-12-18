import pandas as pd
from sklearn.base import clone

from xsell.modeling.evaluation import predict_scores, score_predictions
from xsell.pipeline import build_datasets


def development_and_test(datasets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = pd.concat([datasets["train"], datasets["validation"]], ignore_index=True)
    return development, datasets["test"]


def evaluate_on_event_draw(models: dict, seed: int) -> pd.DataFrame:
    development, test = development_and_test(build_datasets(random_state=seed))
    rows = {}
    for name, model in models.items():
        fitted = clone(model).fit(development, development["target"])
        rows[name] = score_predictions(test["target"], predict_scores(fitted, test))
    return pd.DataFrame(rows).T.rename_axis("model").assign(seed=seed).reset_index()


def evaluate_across_event_draws(models: dict, seeds: list[int]) -> pd.DataFrame:
    return pd.concat([evaluate_on_event_draw(models, seed) for seed in seeds], ignore_index=True)


def summarize_across_draws(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    summary = results.groupby("model")[metric].agg(["mean", "std", "min", "max"])
    ranks = results.groupby("seed")[metric].rank(ascending=False, method="min")
    summary["times_best"] = (ranks == 1).groupby(results["model"]).sum()
    return summary.sort_values("mean", ascending=False)
