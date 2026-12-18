import pandas as pd


def to_month_id(dates: pd.Series) -> pd.Series:
    return dates.dt.year * 12 + dates.dt.month - 1


def month_label_to_id(label: str) -> int:
    period = pd.Period(label, freq="M")
    return period.year * 12 + period.month - 1


def month_id_to_timestamp(month_ids: pd.Series) -> pd.Series:
    return pd.to_datetime(pd.DataFrame({"year": month_ids // 12, "month": month_ids % 12 + 1, "day": 1}))


def rollup_window_bounds(event_month: pd.Series, rollup_months: int, lag_months: int):
    window_end = event_month - lag_months - 1
    window_start = window_end - rollup_months + 1
    return window_start, window_end
