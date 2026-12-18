import numpy as np

from xsell.modeling.evaluation import gains_table, lift_at_fraction, precision_at_fraction, top_fraction_mask


def test_top_fraction_selects_highest_scores():
    scores = np.array([0.1, 0.9, 0.5, 0.8])
    assert top_fraction_mask(scores, 0.5).tolist() == [False, True, False, True]


def test_ties_do_not_follow_row_order():
    y_true = np.array([1] * 50 + [0] * 450)
    constant_scores = np.ones(500)
    assert precision_at_fraction(y_true, constant_scores, 0.1) < 0.5


def test_perfect_ranking_reaches_maximum_lift():
    y_true = np.array([1] * 10 + [0] * 90)
    assert lift_at_fraction(y_true, -np.arange(100), 0.1) == 10


def test_gains_table_captures_all_buyers():
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    assert gains_table(y_true, np.linspace(1, 0, 10), n_segments=5)["captured_buyers"].iloc[-1] == 1
