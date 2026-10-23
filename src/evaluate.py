"""
Evaluation of models and baselines, as defined in docs/evaluation_protocol.md.

A test case is one (customer, trend) pair where the customer bought at least
one article with that trend in the evaluated (val or test) window. Its correct answers are
the articles they actually did buy with that trend in that window. Purchases with
NO_TREND give no test case.

Run from the repo root:

    python -m src.evaluate
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data import NO_TREND, SPLITS, Catalog, Sequences, load_cached
from src.gcp import GCPConfig


@dataclass
class TestCases:
    """
    All test cases of one window ("val" or "test"). A test case c is the pair
    (customer[c], condition[c]); its correct answers are
    answers[answer_start[c]:answer_start[c + 1]].
    """

    split: str  # "val" or "test"
    customer: np.ndarray  # (C,) customer code
    condition: np.ndarray  # (C,) condition code
    history_index: (
        np.ndarray
    )  # (C,) index of one of the customer's purchases in the window
    answer_start: np.ndarray  # (C + 1,) where each case's answers start in `answers`
    answers: np.ndarray  # catalog rows of the correct answers, grouped by case

    def __len__(self) -> int:
        return len(self.customer)

    def answers_of(self, c: int) -> np.ndarray:
        """Catalog rows of the correct answers of case c."""
        return self.answers[self.answer_start[c] : self.answer_start[c + 1]]

    def n_answers(self) -> np.ndarray:
        """(C,) number of correct answers per case."""
        return np.diff(self.answer_start)


def build_test_cases(sequences: Sequences, catalog: Catalog, split: str) -> TestCases:
    """
    Group the purchases of one window into test cases: one per (customer,
    trend), with the distinct articles bought as the correct answers.

    The history of a test case is the history of any of the customer's
    purchases in the window: data.py freezes all of them at the start of the
    window, so they are identical. history_index points at one of them, and
    sequences.history_rows(history_index[c]) gives the history of case c.

    Arguments:
        sequences: The purchases, from load_cached.
        catalog: The catalog, from load_cached.
        split: "val" or "test".
    Returns:
        The TestCases of that window.
    """

    # Validate the split argument.
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    # Select the purchases of that split, excluding NO_TREND.
    no_trend = catalog.condition_vocab.value_to_idx[NO_TREND]
    idx = np.flatnonzero(
        (sequences.split == SPLITS.index(split)) & (sequences.condition != no_trend)
    )

    # Select the relevant fields of those purchases.
    customer = sequences.customer[idx]
    condition = sequences.condition[idx]
    rows = sequences.rows[idx]

    # Sort by (customer, condition, article).
    order = np.lexsort((rows, condition, customer))
    idx, customer, condition, rows = (
        idx[order],
        customer[order],
        condition[order],
        rows[order],
    )

    # Keep each article once per test case as it could be bought multiple times in the window.
    same_as_previous = np.zeros(len(idx), dtype=bool)
    same_as_previous[1:] = (
        (customer[1:] == customer[:-1])
        & (condition[1:] == condition[:-1])
        & (rows[1:] == rows[:-1])
    )
    keep = ~same_as_previous
    idx, customer, condition, rows = (
        idx[keep],
        customer[keep],
        condition[keep],
        rows[keep],
    )

    # A new test case starts wherever the (customer, condition) pair changes.
    new_case = np.ones(len(idx), dtype=bool)
    new_case[1:] = (customer[1:] != customer[:-1]) | (condition[1:] != condition[:-1])
    case_start = np.flatnonzero(new_case)

    return TestCases(
        split=split,
        customer=customer[case_start],
        condition=condition[case_start],
        history_index=idx[case_start],
        answer_start=np.append(case_start, len(idx)).astype(np.int64),
        answers=rows,
    )


def describe(cases: TestCases) -> str:
    """One line with the size of a set of test cases, as in the protocol's table."""
    n = cases.n_answers()
    return (
        f"{cases.split}: {len(cases):,} test cases, "
        f"{len(np.unique(cases.customer)):,} customers, "
        f"{n.mean():.2f} correct answers per case on average (max {n.max()})"
    )


def main():
    # Load the cached data.
    cfg = GCPConfig.from_yaml()
    catalog, sequences = load_cached(cfg)

    # Print the size of the test and validation sets, as in the evaluation protocol.
    for split in ("test", "val"):
        print(describe(build_test_cases(sequences, catalog, split)))


if __name__ == "__main__":
    main()
