"""
Metrics from docs/evaluation_protocol.md. The main metrics are Recall@k and NDCG@k,
which are computed per test case and then averaged over all test cases.
"""

from __future__ import annotations

import numpy as np


def _per_case_sum(values: np.ndarray, answer_start: np.ndarray) -> np.ndarray:
    return np.add.reduceat(values, answer_start[:-1])


def recall_at_k(ranks: np.ndarray, answer_start: np.ndarray, k: int) -> np.ndarray:
    """
    Recall@k per test case.

    Arguments:
        ranks: (A,) 0-based rank of every correct answer.
        answer_start: (C + 1,) where each test case's answers start in `ranks`.
        k: Cut-off.
    Returns:
        (C,) Recall@k of every test case.
    """
    hits = _per_case_sum((ranks < k).astype(np.float64), answer_start)
    return hits / np.diff(answer_start)


def ndcg_at_k(ranks: np.ndarray, answer_start: np.ndarray, k: int = 12) -> np.ndarray:
    """
    NDCG@k per test case

    Arguments:
        ranks: (A,) 0-based rank of every correct answer.
        answer_start: (C + 1,) where each test case's answers start in `ranks`.
        k: Cut-off.
    Returns:
        (C,) NDCG@k of every test case, between 0 and 1.
    """
    # A 0-based rank r is position r + 1, so its weight is 1 / log2(r + 2).
    gains = np.where(ranks < k, 1.0 / np.log2(ranks + 2.0), 0.0)
    dcg = _per_case_sum(gains, answer_start)

    # Best possible outcome: min(number of answers, k) answers at positions 1, 2, ...
    best = np.cumsum(1.0 / np.log2(np.arange(1, k + 1) + 1.0))
    n_answers = np.minimum(np.diff(answer_start), k)
    return dcg / best[n_answers - 1]


def trend_adherence(on_trend: np.ndarray) -> np.ndarray:
    """
    Trend adherence@k per test case: the share of the top k that carry the
    requested trend.

    Arguments:
        on_trend: (C, k) boolean, True where the article at that position of
            a test case's top k carries the requested trend.
    Returns:
        (C,) trend adherence of every test case.
    """
    return on_trend.mean(axis=1)


def bootstrap_ci(
    values: np.ndarray,
    customer: np.ndarray,
    n_samples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    Average of a per-test-case metric, with a bootstrap confidence interval.

    Customers are resampled with replacement, keeping all of a customer's
    test cases together, since they share a history.

    To compare two methods, pass the per-case difference of their metric
    (same test cases, same order): the difference is reliable if the interval
    excludes 0 because that would indicate a significant difference between the methods.

    Arguments:
        values: (C,) metric value of every test case.
        customer: (C,) customer code of every test case.
        n_samples: Number of bootstrap samples.
        level: Confidence level of the interval.
        seed: Random seed, so results are reproducible.
    Returns:
        (mean, lower, upper): the average over all test cases and the bounds
        of the confidence interval.
    """

    # Group the test cases by customer, so we can resample customers with replacement.
    _, customer_idx = np.unique(customer, return_inverse=True)
    n_customers = customer_idx.max() + 1
    sums = np.bincount(customer_idx, weights=values, minlength=n_customers)
    counts = np.bincount(customer_idx, minlength=n_customers).astype(np.float64)

    # Draw bootstrap samples of the customers, and compute the mean of each sample.
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples)
    for s in range(n_samples):
        drawn = np.bincount(
            rng.integers(0, n_customers, n_customers), minlength=n_customers
        )
        means[s] = (drawn @ sums) / (drawn @ counts)

    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return float(values.mean()), float(lower), float(upper)
