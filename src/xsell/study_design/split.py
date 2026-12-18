import pandas as pd


def buyer_month_quantile(table: pd.DataFrame, share: float) -> int:
    buyer_months = table.loc[table["target"] == 1, "event_month"]
    return int(buyer_months.quantile(share, interpolation="higher"))


def split_out_of_time(table: pd.DataFrame, validation_share: float, test_share: float) -> dict[str, pd.DataFrame]:
    validation_start = buyer_month_quantile(table, 1 - validation_share - test_share)
    test_start = buyer_month_quantile(table, 1 - test_share)
    parts = {
        "train": table["event_month"] < validation_start,
        "validation": table["event_month"].between(validation_start, test_start - 1),
        "test": table["event_month"] >= test_start,
    }
    return {name: table[mask].reset_index(drop=True) for name, mask in parts.items()}


def month_label(month_id: int) -> str:
    return f"{month_id // 12}-{month_id % 12 + 1:02d}"


def summarize_split(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {
        name: {
            "rows": len(part),
            "buyers": int(part["target"].sum()),
            "buyer_rate": round(part["target"].mean(), 3),
            "first_event_month": month_label(part["event_month"].min()),
            "last_event_month": month_label(part["event_month"].max()),
        }
        for name, part in parts.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")
