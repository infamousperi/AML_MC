import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import precision_recall_curve, roc_curve

from xsell.visualization.data_plots import AQUA, BLUE, GRAY, ORANGE, apply_quiet_style, plot_signed_bars

MODEL_LINE_COLORS = [GRAY, BLUE, ORANGE, AQUA]


def plot_train_validation_gap(scores: pd.DataFrame, metric: str) -> plt.Figure:
    ordered = scores.sort_values("validation")
    positions = range(len(ordered))
    metric_label = METRIC_LABELS.get(metric, metric)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(ordered) + 1.6))
    ax.hlines(positions, ordered["validation"], ordered["train"], color="#dcdcdc", linewidth=5, capstyle="round")
    ax.scatter(
        ordered["train"], positions, color=ORANGE, s=55, edgecolor="white", linewidth=1.5, label="train", zorder=3
    )
    ax.scatter(
        ordered["validation"],
        positions,
        color=BLUE,
        s=55,
        edgecolor="white",
        linewidth=1.5,
        label="validation",
        zorder=3,
    )
    for position, (validation, train) in enumerate(zip(ordered["validation"], ordered["train"])):
        ax.text(
            max(validation, train),
            position,
            f"  gap {train - validation:+.2f}",
            va="center",
            fontsize=9,
            color=TEXT_COLOR,
        )
    ax.set_yticks(positions, [readable_model_name(m) for m in ordered.index])
    ax.set_xlim(right=ordered[["train", "validation"]].to_numpy().max() + 0.12)
    ax.set_xticks([tick for tick in ax.get_xticks() if tick <= 1.0])
    ax.set_xlim(right=ordered[["train", "validation"]].to_numpy().max() + 0.12)
    ax.set_xlabel(metric_label)
    ax.set_title(f"Train vs. validation: {metric_label}", pad=30)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.tight_layout()
    return fig


def plot_curves(models: dict, X: pd.DataFrame, y: pd.Series, split_name: str = "test") -> plt.Figure:
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(12, 4.5))
    for color, (name, model) in zip(MODEL_LINE_COLORS, models.items()):
        scores = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        roc_ax.plot(fpr, tpr, color=color, linewidth=2, label=name)
        pr_ax.plot(recall, precision, color=color, linewidth=2, label=name)
    roc_ax.plot([0, 1], [0, 1], color="#d0d0d0", linestyle="--", linewidth=1)
    pr_ax.axhline(y.mean(), color="#d0d0d0", linestyle="--", linewidth=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC curve ({split_name})")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curve ({split_name})")
    for ax in (roc_ax, pr_ax):
        apply_quiet_style(ax).legend(frameon=False)
    fig.tight_layout()
    return fig


MODEL_FAMILY_COLORS = {"baseline": GRAY, "single model": BLUE, "combined model": AQUA}
COMBINED_MODEL_PREFIXES = ("soft_voting", "stacking")
SPECIAL_MODEL_LABELS = {
    "baseline_lr": "baseline (logistic regression)",
    "soft_voting_lr_dt_nb": "soft voting (LR + DT + NB)",
    "soft_voting": "soft voting (LR + RF + XGB)",
    "stacking": "stacking (LR + RF + XGB)",
}
TEXT_COLOR = "#3a3a3a"
METRIC_LABELS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "lift_top_5": "Lift top 5 %", "lift_top_10": "Lift top 10 %"}


def model_family(name: str) -> str:
    if name.startswith("baseline"):
        return "baseline"
    return "combined model" if name.startswith(COMBINED_MODEL_PREFIXES) else "single model"


def readable_model_name(name: str) -> str:
    if name in SPECIAL_MODEL_LABELS:
        return SPECIAL_MODEL_LABELS[name]
    label = name.removesuffix("_tuned").replace("_", " ")
    return f"{label} (tuned)" if name.endswith("_tuned") else label


def draw_interval_rows(ax: plt.Axes, rows: pd.DataFrame, highlight: str | None) -> None:
    for position, row in enumerate(rows.itertuples()):
        color = MODEL_FAMILY_COLORS[model_family(row.model)]
        emphasis = row.model == highlight
        ax.hlines(position, row.ci_lower, row.ci_upper, color=color, alpha=0.35, linewidth=7, capstyle="round")
        ax.scatter(
            row.estimate, position, color=color, s=70 if emphasis else 45, edgecolor="white", linewidth=1.5, zorder=3
        )
        ax.text(
            row.ci_upper,
            position,
            f"  {row.estimate:.3f}",
            va="center",
            fontsize=9,
            color=TEXT_COLOR,
            fontweight="bold" if emphasis else "normal",
        )


def plot_metric_intervals(
    results: pd.DataFrame,
    metric: str,
    split_name: str,
    highlight: str | None = None,
    interval_label: str = "95 % bootstrap interval",
) -> plt.Figure:
    rows = results[results["metric"] == metric].sort_values("estimate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(rows) + 1.6))
    draw_interval_rows(ax, rows, highlight)
    baseline = rows.loc[rows["model"].str.startswith("baseline"), "estimate"]
    if not baseline.empty:
        ax.axvline(baseline.iloc[0], color=GRAY, linestyle="--", linewidth=1, zorder=0)
    ax.set_yticks(range(len(rows)), [readable_model_name(m) for m in rows["model"]])
    for label, model in zip(ax.get_yticklabels(), rows["model"]):
        label.set_fontweight("bold" if model == highlight else "normal")
    ax.set_xlim(right=rows["ci_upper"].max() + 0.12 * (rows["ci_upper"].max() - rows["ci_lower"].min()))
    metric_label = METRIC_LABELS.get(metric, metric)
    ax.set_xlabel(f"{metric_label} with {interval_label}")
    ax.set_title(f"{split_name}: {metric_label}", pad=30)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f) for f, c in MODEL_FAMILY_COLORS.items()]
    handles.append(plt.Line2D([], [], color=GRAY, linestyle="--", label="baseline value"))
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def plot_heatmap(matrix: pd.DataFrame, title: str, value_format: str = "{:.2f}") -> plt.Figure:
    _, ax = plt.subplots(figsize=(0.9 * matrix.shape[1] + 3, 0.5 * matrix.shape[0] + 1.5))
    ax.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=np.nanmax(matrix.to_numpy(dtype=float)))
    for (row, column), value in np.ndenumerate(matrix.to_numpy(dtype=float)):
        ax.text(column, row, value_format.format(value), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_title(title)
    return ax.figure


def plot_bar_ranking(values: pd.Series, title: str, xlabel: str, top: int = 15) -> plt.Figure:
    shown = values.reindex(values.abs().sort_values(ascending=False).index).head(top)[::-1]
    return plot_signed_bars(shown, title, xlabel, ("raises purchase odds", "lowers purchase odds"), "{:+.2f}")


def plot_partial_dependence(model, X: pd.DataFrame, features: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4 * len(features), 3.5))
    X_float = X.astype({column: float for column in X.select_dtypes("integer").columns})
    PartialDependenceDisplay.from_estimator(
        model,
        X_float,
        features,
        kind="both",
        subsample=300,
        random_state=0,
        ax=ax,
        ice_lines_kw={"color": "#c9ddf5", "alpha": 0.3},
        pd_line_kw={"color": ORANGE, "linewidth": 2.5},
    )
    fig.suptitle("Partial dependence (orange) and ICE curves (blue)")
    fig.tight_layout()
    return fig


def plot_lift_and_gains(gains_by_model: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, (lift_ax, gains_ax) = plt.subplots(1, 2, figsize=(12, 4.5))
    for color, (name, gains) in zip(MODEL_LINE_COLORS, gains_by_model.items()):
        lift_ax.plot(
            gains["share_contacted"],
            gains["cumulative_lift"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=3,
            label=name,
        )
        gains_ax.plot(gains["share_contacted"], gains["captured_buyers"], color=color, linewidth=2, label=name)
    lift_ax.axhline(1, color="#d0d0d0", linestyle="--", linewidth=1)
    gains_ax.plot([0, 1], [0, 1], color="#d0d0d0", linestyle="--", linewidth=1)
    lift_ax.set(xlabel="Share of customers contacted", ylabel="Cumulative lift", title="Lift curve (test)")
    gains_ax.set(
        xlabel="Share of customers contacted", ylabel="Share of buyers reached", title="Cumulative gains (test)"
    )
    for ax in (lift_ax, gains_ax):
        apply_quiet_style(ax).legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_rule_tree(model, class_names=("non-buyer", "buyer")) -> plt.Figure:
    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(
        model.named_steps["classifier"],
        feature_names=model.named_steps["preprocess"].get_feature_names_out(),
        class_names=list(class_names),
        filled=True,
        impurity=False,
        proportion=True,
        precision=2,
        rounded=True,
        ax=ax,
    )
    return fig
