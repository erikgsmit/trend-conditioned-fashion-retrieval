"""
Tests for the history windows in src/data.py.
"""

import numpy as np

from src.data import (
    MAX_HISTORY_LEN,
    PAD_IDX,
    CRDataset,
    Sequences,
    compute_history_ends,
)

TRAIN, VAL, TEST = 0, 1, 2


def _sequences(customer, day, rows, split):
    """Build a Sequences from purchase lists already sorted by (customer, day)."""
    customer = np.array(customer, dtype=np.int32)
    day = np.array(day, dtype=np.int32)
    split = np.array(split, dtype=np.int8)
    customer_start, history_end = compute_history_ends(customer, day, split)
    rows = np.array(rows, dtype=np.int32)
    return Sequences(
        rows=rows,
        condition=np.ones_like(rows),
        split=split,
        customer=customer,
        customer_start=customer_start,
        history_end=history_end,
    )


def test_same_day_purchases_are_not_in_history():
    # Joachim buys article 5 twice and article 6 on day 10, after article 4 on day 1.
    seq = _sequences(
        customer=[0, 0, 0, 0],
        day=[1, 10, 10, 10],
        rows=[4, 5, 5, 6],
        split=[TRAIN] * 4,
    )
    for i in (1, 2, 3):
        assert seq.history_rows(i).tolist() == [4]
    assert seq.history_rows(0).tolist() == []


def test_history_stays_within_the_customer():
    # Two customers, each with two purchases. Each purchase should only see the earlier purchases of the same customer.
    seq = _sequences(
        customer=[0, 0, 1, 1],
        day=[1, 2, 1, 2],
        rows=[4, 5, 6, 7],
        split=[TRAIN] * 4,
    )
    assert seq.history_rows(2).tolist() == []  # customer 1's first purchase
    assert seq.history_rows(3).tolist() == [6]


def test_val_and_test_history_are_frozen_at_the_start_of_their_window():
    # Train on days 1-2, val on days 30-31, test on days 50-51.
    seq = _sequences(
        customer=[0] * 6,
        day=[1, 2, 30, 31, 50, 51],
        rows=[1, 2, 3, 4, 5, 6],
        split=[TRAIN, TRAIN, VAL, VAL, TEST, TEST],
    )
    # Every val purchase sees only train purchases, not the earlier val one.
    assert seq.history_rows(2).tolist() == [1, 2]
    assert seq.history_rows(3).tolist() == [1, 2]
    # Every test purchase sees train and val purchases, not the earlier test one.
    assert seq.history_rows(4).tolist() == [1, 2, 3, 4]
    assert seq.history_rows(5).tolist() == [1, 2, 3, 4]


def test_history_keeps_only_the_most_recent_purchases():
    # Build a sequence with more than MAX_HISTORY_LEN purchases, and check that the history keeps only the most recent ones.
    n = MAX_HISTORY_LEN + 5
    seq = _sequences(
        customer=[0] * (n + 1),
        day=list(range(n + 1)),
        rows=list(range(1, n + 2)),
        split=[TRAIN] * (n + 1),
    )
    history = seq.history_rows(n)
    assert len(history) == MAX_HISTORY_LEN
    assert history[-1] == n  # the purchase right before the target


def test_dataset_split_and_padding():
    # Build a dataset with one user who buys three articles, one in each split.
    seq = _sequences(
        customer=[0, 0, 0],
        day=[1, 30, 50],
        rows=[7, 8, 9],
        split=[TRAIN, VAL, TEST],
    )
    assert len(CRDataset(seq, "train")) == 1
    assert len(CRDataset(seq, "val")) == 1

    history, history_len, target, _ = CRDataset(seq, "test")[0]
    assert target.item() == 9
    assert history_len.item() == 2
    assert history[-2:].tolist() == [7, 8]
    assert (history[:-2] == PAD_IDX).all()
