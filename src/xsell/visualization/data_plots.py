import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from xsell.data.months import month_id_to_timestamp

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
LIGHT_ORANGE, LIGHT_GRAY, TEXT_COLOR = "#f9c3a6", "#f2f2f2", "#3a3a3a"
GROUP_COLORS = {"buyer": ORANGE, "non_buyer": BLUE, "excluded_card": GRAY}
GROUP_LABELS = {"buyer": "buyers", "non_buyer": "non-buyers", "excluded_card": "junior card (excluded)"}
CARD_COLORS = {"classic": BLUE, "gold": ORANGE, "junior": AQUA}
SPLIT_COLORS = {"train": BLUE, "validation": AQUA, "test": ORANGE}
WATERFALL_LABELS = {
    "all_accounts": "all accounts",
    "without_excluded_cards": "without junior cards",
    "eligible_at_event": "eligible at (pseudo) event",
}


def compact_number(value: float, _position=None) -> str:
    magnitude = abs(value)
    if 0 < magnitude < 1:
        return f"{value:g}"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if magnitude >= 1_000:
        return f"{value / 1_000:.0f}k"
    return f"{value:.0f}"


COMPACT = FuncFormatter(compact_number)
PERCENT = PercentFormatter(1.0, decimals=0)


def apply_quiet_style(ax: plt.Axes, grid_axis: str = "y") -> plt.Axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    return ax


def apply_bar_list_style(ax: plt.Axes) -> plt.Axes:
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    return ax


def legend_above(ax: plt.Axes, ncol: int, **kwargs) -> None:
    ax.legend(frameon=False, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, **kwargs)


def label_reference_line(ax: plt.Axes, value: float, text: str, axis: str = "y") -> None:
    line_kwargs = {"color": GRAY, "linestyle": "--", "linewidth": 1, "zorder": 1}
    if axis == "y":
        ax.axhline(value, **line_kwargs)
        ax.annotate(
            f"{text}",
            (1, value),
            xycoords=("axes fraction", "data"),
            xytext=(-2, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=TEXT_COLOR,
        )
    else:
        ax.axvline(value, **line_kwargs)
        ax.annotate(
            f"{text}",
            (value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8.5,
            color=TEXT_COLOR,
        )


def plot_population_waterfall(waterfall: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    groups = waterfall.columns.drop("total")
    positions = np.arange(len(waterfall))
    left = np.zeros(len(waterfall))
    for group in groups:
        values = waterfall[group].to_numpy()
        ax.barh(
            positions,
            values,
            left=left,
            height=0.6,
            color=GROUP_COLORS[group],
            edgecolor="white",
            linewidth=2,
            label=GROUP_LABELS[group],
        )
        for position, (start, value) in enumerate(zip(left, values)):
            if value >= 300:
                ax.text(start + value / 2, position, f"{value:,}", ha="center", va="center", color="white", fontsize=9)
        left += values
    for position, total in enumerate(waterfall["total"]):
        ax.text(total + 40, position, f"{total:,}", va="center", fontsize=9, fontweight="bold", color=TEXT_COLOR)
    ax.set_yticks(positions, [WATERFALL_LABELS.get(step, step) for step in waterfall.index])
    ax.invert_yaxis()
    ax.set_xlim(0, waterfall["total"].max() * 1.1)
    ax.set_xlabel("Accounts")
    ax.set_title("Modelling population", pad=28)
    legend_above(ax, ncol=len(groups))
    apply_quiet_style(ax, grid_axis="x").spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def event_counts_per_month(modeling: pd.DataFrame) -> pd.DataFrame:
    labels = modeling["target"].map({1: "buyer", 0: "non_buyer"})
    counts = modeling.groupby(["event_month", labels]).size().unstack(fill_value=0)
    counts.index = month_id_to_timestamp(counts.index.to_series()).to_numpy()
    return counts


def plot_event_month_distribution(modeling: pd.DataFrame) -> plt.Figure:
    counts = event_counts_per_month(modeling)
    titles = {"buyer": "Buyers: month of card purchase", "non_buyer": "Non-buyers: pseudo-event month"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
    for ax, group in zip(axes, ["buyer", "non_buyer"]):
        ax.bar(counts.index, counts[group], width=25, color=GROUP_COLORS[group])
        ax.set_ylabel("Accounts")
        ax.set_title(f"{titles[group]} (n = {counts[group].sum():,})", fontsize=11)
        apply_quiet_style(ax)
    fig.tight_layout()
    return fig


def plot_account_history(panel: pd.DataFrame, account_id: int) -> plt.Figure:
    history = panel[panel["account_id"] == account_id]
    dates = month_id_to_timestamp(history["month"])
    fig, (balance_ax, turnover_ax) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    balance_ax.fill_between(dates, history["balance"], color=BLUE, alpha=0.08, linewidth=0)
    balance_ax.plot(dates, history["balance"], color=BLUE, linewidth=2)
    balance_ax.set(ylabel="CZK", title=f"Account {account_id}: month-end balance")
    turnover_ax.plot(dates, history["credit_volume"], color=AQUA, linewidth=2, label="credits (incoming)")
    turnover_ax.plot(dates, history["debit_volume"], color=ORANGE, linewidth=2, label="debits (outgoing)")
    turnover_ax.set(ylabel="CZK per month")
    turnover_ax.set_title(f"Account {account_id}: monthly turnover", pad=24)
    legend_above(turnover_ax, ncol=2)
    for ax in (balance_ax, turnover_ax):
        apply_quiet_style(ax).yaxis.set_major_formatter(COMPACT)
    fig.tight_layout()
    return fig


def plot_out_of_time_split(parts: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name, part in parts.items():
        counts = part.groupby("event_month").size()
        label = f"{name}: {len(part):,} accounts, {int(part['target'].sum())} buyers"
        ax.bar(month_id_to_timestamp(counts.index.to_series()), counts, width=25, color=SPLIT_COLORS[name], label=label)
    ax.set_ylabel("Accounts")
    ax.set_title("Out-of-time split by (pseudo) event month", pad=24)
    legend_above(ax, ncol=len(parts))
    apply_quiet_style(ax)
    fig.tight_layout()
    return fig


def standardized_mean_differences(modeling: pd.DataFrame, features: list[str]) -> pd.Series:
    buyers, non_buyers = modeling[modeling["target"] == 1], modeling[modeling["target"] == 0]
    pooled_std = modeling[features].std().replace(0, float("nan"))
    return ((buyers[features].mean() - non_buyers[features].mean()) / pooled_std).sort_values()


def plot_signed_bars(
    values: pd.Series, title: str, xlabel: str, labels: tuple[str, str], value_format: str
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 0.27 * len(values) + 1.6))
    colors = [ORANGE if value > 0 else BLUE for value in values]
    ax.barh(values.index, values, height=0.7, color=colors)
    span = values.abs().max()
    for position, value in enumerate(values):
        ax.text(
            value + (0.01 if value >= 0 else -0.01) * span * 2,
            position,
            value_format.format(value),
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
            color=TEXT_COLOR,
        )
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set_xlim(min(values.min(), 0) - 0.15 * span, max(values.max(), 0) + 0.15 * span)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=28)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (ORANGE, BLUE)]
    ax.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    apply_quiet_style(ax, grid_axis="x").spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def plot_feature_separation(modeling: pd.DataFrame, features: list[str]) -> plt.Figure:
    return plot_signed_bars(
        standardized_mean_differences(modeling, features),
        "Feature separation between buyers and non-buyers",
        "Standardized mean difference (buyers − non-buyers, in standard deviations)",
        ("higher for buyers", "lower for buyers"),
        "{:+.2f}",
    )


def plot_cards_issued_per_year(cards_per_year: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    years = np.arange(len(cards_per_year))
    width = 0.8 / len(cards_per_year.columns)
    for offset, card_type in enumerate(cards_per_year.columns):
        positions = years + (offset - (len(cards_per_year.columns) - 1) / 2) * width
        values = cards_per_year[card_type]
        ax.bar(positions, values, width=width * 0.92, color=CARD_COLORS[card_type], label=card_type)
        for position, value in zip(positions, values):
            if value > 0:
                ax.text(position, value + 4, f"{value}", ha="center", va="bottom", fontsize=7.5, color=TEXT_COLOR)
    ax.set_xticks(years, cards_per_year.index)
    ax.set(xlabel="Year of issue", ylabel="Cards")
    ax.set_title("Cards issued per year and type", pad=24)
    legend_above(ax, ncol=len(cards_per_year.columns))
    apply_quiet_style(ax)
    fig.tight_layout()
    return fig


def plot_age_at_card_issue(ages: pd.DataFrame) -> plt.Figure:
    card_types = [t for t in CARD_COLORS if t in set(ages["card_type"])]
    fig, axes = plt.subplots(len(card_types), 1, figsize=(9, 1.5 * len(card_types) + 1), sharex=True)
    for ax, card_type in zip(axes, card_types):
        group = ages.loc[ages["card_type"] == card_type, "age_at_issue"]
        ax.hist(group, bins=range(10, 90, 2), color=CARD_COLORS[card_type], edgecolor="white", linewidth=0.8)
        ax.axvline(20, color=GRAY, linestyle="--", linewidth=1)
        ax.text(
            0.995,
            0.92,
            f"{card_type} · n = {len(group)} · median {group.median():.0f} years",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color=TEXT_COLOR,
        )
        ax.set_ylabel("Cards")
        apply_quiet_style(ax)
    axes[0].annotate(
        "age 20",
        (20, 1),
        xycoords=("data", "axes fraction"),
        xytext=(3, -2),
        textcoords="offset points",
        va="top",
        fontsize=8.5,
        color=TEXT_COLOR,
    )
    axes[-1].set_xlabel("Owner age at card issue (years)")
    fig.suptitle("Age of owner at card issue", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_histogram(
    values: pd.Series,
    title: str,
    xlabel: str,
    bins=40,
    log_scale: bool = False,
    reference: tuple[float, str] | None = None,
) -> plt.Figure:
    values = values.dropna()
    if log_scale:
        values = values[values > 0]
        bins = np.logspace(np.log10(values.min()), np.log10(values.max()), bins + 1)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
    if log_scale:
        ax.set_xscale("log")
    label_reference_line(ax, values.median(), f"median {compact_number(values.median())}", axis="x")
    if reference is not None:
        ax.axvline(reference[0], color=ORANGE, linestyle=":", linewidth=1.5)
        ax.annotate(
            reference[1],
            (reference[0], 0.82),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.5,
            color=ORANGE,
        )
    ax.xaxis.set_major_formatter(COMPACT)
    ax.yaxis.set_major_formatter(COMPACT)
    ax.set(xlabel=xlabel, ylabel="Count", title=title)
    apply_quiet_style(ax)
    fig.tight_layout()
    return fig


def plot_category_shares(counts: pd.Series, title: str) -> plt.Figure:
    shares = counts / counts.sum()
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(shares) + 0.9))
    ax.barh(shares.index.astype(str), shares, height=0.65, color=BLUE)
    for position, (share, count) in enumerate(zip(shares, counts)):
        ax.text(
            share + shares.max() * 0.01,
            position,
            f"{share:.1%}  ({count:,})",
            va="center",
            fontsize=9,
            color=TEXT_COLOR,
        )
    ax.invert_yaxis()
    ax.set_xlim(0, shares.max() * 1.25)
    ax.set_title(title)
    apply_bar_list_style(ax)
    fig.tight_layout()
    return fig


def plot_history_before_event(history: pd.DataFrame, column_label: str, window: tuple[int, int]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axvspan(window[0] - 0.5, window[1] + 0.5, color=LIGHT_GRAY, zorder=0)
    ax.axvspan(window[0] - 1.5, window[0] - 0.5, color="#fbe3d6", zorder=0)
    for target, color, label in [(1, ORANGE, "buyers"), (0, BLUE, "non-buyers")]:
        ax.plot(history.index, history[target], color=color, linewidth=2, marker="o", markersize=3.5, label=label)
        nearest = history.index.min()
        ax.annotate(
            f"{compact_number(history.loc[nearest, target])}",
            (nearest, history.loc[nearest, target]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=color,
        )
    ax.text(
        (window[0] + window[1]) / 2,
        1.0,
        "12-month rollup window",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=TEXT_COLOR,
    )
    ax.text(
        window[0] - 1,
        1.0,
        "lag",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=ORANGE,
    )
    ax.invert_xaxis()
    ax.yaxis.set_major_formatter(COMPACT)
    ax.set(xlabel="Months before (pseudo) event", ylabel=f"Median {column_label} (CZK)")
    ax.set_title(f"Median {column_label} before the (pseudo) event", pad=20)
    ax.legend(frameon=False, loc="center left", fontsize=9)
    apply_quiet_style(ax)
    fig.tight_layout()
    return fig


def draw_rate_bars(ax: plt.Axes, labels: list[str], rates: pd.Series, overall_rate: float, notes=None) -> None:
    colors = [ORANGE if rate > overall_rate else LIGHT_ORANGE for rate in rates]
    ax.bar(labels, rates, width=0.7, color=colors)
    for position, rate in enumerate(rates):
        note = f"\n{notes[position]}" if notes is not None else ""
        ax.text(
            position,
            rate + rates.max() * 0.02,
            f"{rate:.1%}{note}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT_COLOR,
        )
    label_reference_line(ax, overall_rate, f"average {overall_rate:.0%}")
    ax.set_ylim(0, rates.max() * 1.25)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_ylabel("Buyer rate")
    ax.tick_params(axis="x", length=0)
    apply_quiet_style(ax)


def interval_label(interval: pd.Interval) -> str:
    left = 0 if -1 < interval.left < 0 else interval.left
    return f"{compact_number(left)} – {compact_number(interval.right)}"


def plot_buyer_rate_by_quantile(rates: pd.DataFrame, feature_label: str, overall_rate: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = [f"Q{rank}\n{interval_label(interval)}" for rank, interval in enumerate(rates.index, start=1)]
    draw_rate_bars(ax, labels, rates["buyer_rate"], overall_rate)
    ax.set_xlabel(f"{feature_label} (quintiles)")
    ax.set_title(f"Buyer rate by {feature_label}")
    fig.tight_layout()
    return fig


def plot_buyer_rate_by_profile_score(rates: pd.DataFrame, overall_rate: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    notes = [f"n = {accounts}" for accounts in rates["accounts"]]
    draw_rate_bars(ax, rates.index.astype(str).tolist(), rates["buyer_rate"], overall_rate, notes)
    ax.set_xlabel("Number of buyer criteria met (profile score)")
    ax.set_title("Buyer rate by profile score (validation)")
    fig.tight_layout()
    return fig


PIPELINE_STEPS = [
    ("raw CSV files", "account, card, client,\ndisp, district, loan,\norder, trans"),
    ("loading.py", "translate codes\nparse dates\ndecode birth number"),
    ("monthly.py", "panel per account\nand month: balance,\nturnover, flows"),
    ("population.py", "account base:\nowner, domicile,\ncard group"),
    ("events.py", "buyer events +\npseudo events\n(monthly quotas)"),
    ("features.py", "12-month rollup\nwindow, lag 1 month\n-> 1 row per account"),
    ("split.py", "out-of-time split:\ntrain / validation\n/ test"),
]


def plot_pipeline_diagram() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(15, 2.6))
    ax.set_xlim(0, len(PIPELINE_STEPS))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for position, (title, description) in enumerate(PIPELINE_STEPS):
        ax.add_patch(
            plt.Rectangle((position + 0.06, 0.12), 0.84, 0.76, facecolor="#eef4fc", edgecolor=BLUE, linewidth=1.5)
        )
        ax.text(position + 0.48, 0.76, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(position + 0.48, 0.4, description, ha="center", va="center", fontsize=8.5, linespacing=1.4)
        if position < len(PIPELINE_STEPS) - 1:
            ax.annotate(
                "",
                xy=(position + 1.06, 0.5),
                xytext=(position + 0.9, 0.5),
                arrowprops={"arrowstyle": "->", "color": GRAY},
            )
    ax.set_title("xsell data pipeline (build_datasets)", fontweight="bold")
    return fig


def plot_feature_distributions_by_target(table: pd.DataFrame, features: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(features), figsize=(2.6 * len(features), 3.6))
    for ax, feature in zip(axes, features):
        groups = [table.loc[table["target"] == target, feature].dropna() for target in (0, 1)]
        boxes = ax.boxplot(
            groups,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 2},
            whiskerprops={"color": GRAY},
            capprops={"color": GRAY},
        )
        for box, color in zip(boxes["boxes"], [BLUE, ORANGE]):
            box.set(facecolor=color, edgecolor=color)
        ax.set_xticks([1, 2], ["non-\nbuyers", "buyers"])
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_formatter(COMPACT)
        ax.set_title(feature, fontsize=9.5)
        apply_quiet_style(ax)
    fig.suptitle(
        "Distribution in the rollup window (boxes = middle 50 %, white line = median, without outliers)",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def plot_buyer_region(table: pd.DataFrame, x_feature: str, y_feature: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    low, high = table[y_feature].quantile([0.01, 0.99])
    shown = table[table[y_feature].between(low, high)]
    for target, color, label, size in [(0, BLUE, "non-buyers", 9), (1, ORANGE, "buyers", 14)]:
        group = shown[shown["target"] == target]
        ax.scatter(
            group[x_feature],
            group[y_feature],
            s=size,
            alpha=0.45 if target == 0 else 0.7,
            color=color,
            label=f"{label} (n = {len(group):,})",
            edgecolors="none",
        )
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.xaxis.set_major_formatter(COMPACT)
    ax.yaxis.set_major_formatter(COMPACT)
    ax.set(xlabel=f"{x_feature} (CZK)", ylabel=f"{y_feature} (CZK per month)")
    ax.set_title(
        f"Buyers and non-buyers: {x_feature} vs. {y_feature} (central 98 % of {y_feature})", pad=28, fontsize=11
    )
    legend_above(ax, ncol=2, markerscale=2)
    apply_quiet_style(ax, grid_axis="both")
    fig.tight_layout()
    return fig
