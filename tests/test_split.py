import pandas as pd

from xsell.study_design.split import split_out_of_time


def make_table() -> pd.DataFrame:
    months = list(range(100))
    return pd.DataFrame({"event_month": months * 2, "target": [1] * 100 + [0] * 100, "account_id": range(200)})


def test_split_is_chronological_and_complete():
    parts = split_out_of_time(make_table(), validation_share=0.2, test_share=0.2)
    assert parts["train"]["event_month"].max() < parts["validation"]["event_month"].min()
    assert parts["validation"]["event_month"].max() < parts["test"]["event_month"].min()
    assert sum(len(part) for part in parts.values()) == 200


def test_split_has_no_shared_accounts():
    parts = split_out_of_time(make_table(), validation_share=0.2, test_share=0.2)
    accounts = [set(part["account_id"]) for part in parts.values()]
    assert not (accounts[0] & accounts[1] or accounts[0] & accounts[2] or accounts[1] & accounts[2])


def test_expanding_window_folds_train_only_on_earlier_months():
    from xsell.modeling.cross_validation import expanding_window_folds

    table = make_table()
    folds = expanding_window_folds(table, n_folds=4, min_train_share=0.5)
    assert len(folds) == 4
    for train_index, validation_index in folds:
        assert table["event_month"].iloc[train_index].max() < table["event_month"].iloc[validation_index].min()
    validated = sorted(i for _, validation_index in folds for i in validation_index)
    assert len(validated) == len(set(validated))
