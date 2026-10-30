"""
Evaluation of models and baselines, as defined in docs/evaluation_protocol.md.

A test case is one (customer, trend) pair where the customer bought at least
one article with that trend in the evaluated (val or test) window. Its correct answers are
the articles they actually did buy with that trend in that window (see evaluation_protocol.md for example).

Every method returns a ranking of the catalog per test case. From it we take
the rank of every correct answer (0 = first place) and the top 100 articles,
and src/metrics.py turns those into Recall@k, NDCG@12 and trend adherence.

Run from the repo root:

    python -m src.evaluate --split test
    python -m src.evaluate --split val --methods popularity oracle --limit 2000

Results are saved to gs://<bucket>/results/<method>/<split>/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.data import NO_TREND, SPLITS, Catalog, Sequences, load_cached
from src.gcp import GCPConfig
from src.metrics import bootstrap_ci, ndcg_at_k, recall_at_k, trend_adherence

RECALL_KS = (12, 100, 1000)
ADHERENCE_KS = (12, 100)
POPULARITY_DAYS = 7  # popularity = purchases in the days right before the window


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

    def subset(self, cases: np.ndarray) -> "TestCases":
        """
        The test cases at the given positions, e.g. a random sample for a
        quick run.

        Arguments:
            cases: Positions of the test cases to keep.
        Returns:
            A TestCases with only those test cases.
        """
        cases = np.asarray(cases)
        n = self.n_answers()[cases]
        answer_idx = np.concatenate(
            [np.arange(self.answer_start[c], self.answer_start[c + 1]) for c in cases]
        )
        return TestCases(
            split=self.split,
            customer=self.customer[cases],
            condition=self.condition[cases],
            history_index=self.history_index[cases],
            answer_start=np.append(0, np.cumsum(n)).astype(np.int64),
            answers=self.answers[answer_idx],
        )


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


def load_trend_flags(cfg: GCPConfig, catalog: Catalog) -> np.ndarray:
    """
    Which trends each article carries: its `is_<trend>` flags in
    `article_trend_annotations`. An article can carry several trends.

    Arguments:
        cfg: The GCP config.
        catalog: The catalog, for the article rows and the trend codes.
    Returns:
        (n_catalog, n_conditions) boolean matrix: carries[row, code] is True if
        the article in that catalog row carries the trend with that condition
        code. The padding row and the NO_TREND column are always False.
    """
    with cfg.open(cfg.uri("raw", "trends_master.csv"), "rb") as f:
        trends = pd.read_csv(f)
    # The same column names as annotate_articles_with_trends.build_annotations.
    flag_col = {
        row.trend_id: f"is_{row.trend_name.lower().replace(' ', '_').replace('/', '_')}"
        for row in trends.itertuples()
    }

    annotations = cfg.read_table(
        "article_trend_annotations", columns=["article_id"] + list(flag_col.values())
    )
    rows = annotations["article_id"].map(catalog.article_id_to_row)
    known = rows.notna().to_numpy()
    rows = rows[known].astype(int).to_numpy()

    carries = np.zeros(
        (len(catalog.article_ids), len(catalog.condition_vocab)), dtype=bool
    )
    for trend_id, col in flag_col.items():
        code = catalog.condition_vocab.value_to_idx.get(trend_id)
        if code is not None:
            carries[rows, code] = annotations[col].to_numpy(dtype=bool)[known]
    return carries


def load_popularity_ranking(cfg: GCPConfig, catalog: Catalog, split: str) -> np.ndarray:
    """
    The popularity baseline's ranking of the catalog for one window: articles
    by number of purchases in the POPULARITY_DAYS days before the window, then
    by number of purchases in the train split, then by catalog row.

    Arguments:
        cfg: The GCP config.
        catalog: The catalog, for the article rows.
        split: The evaluated window, "val" or "test".
    Returns:
        (n_catalog - 1,) catalog rows 1..N, most popular first.
    """
    table = cfg.table("transactions_labeled")
    counts = cfg.query(f"""
        WITH bounds AS (
          SELECT MIN(t_dat) AS window_start FROM `{table}` WHERE split = '{split}'
        )
        SELECT
          article_id,
          COUNTIF(t_dat >= DATE_SUB(b.window_start, INTERVAL {POPULARITY_DAYS} DAY)
                  AND t_dat < b.window_start) AS recent,
          COUNTIF(split = 'train') AS train
        FROM `{table}`
        CROSS JOIN bounds AS b
        GROUP BY article_id
    """)
    n_catalog = len(catalog.article_ids)
    rows = counts["article_id"].map(catalog.article_id_to_row)
    known = rows.notna().to_numpy()
    rows = rows[known].astype(int).to_numpy()

    recent = np.zeros(n_catalog, dtype=np.int64)
    train = np.zeros(n_catalog, dtype=np.int64)
    recent[rows] = counts["recent"].to_numpy(dtype=np.int64)[known]
    train[rows] = counts["train"].to_numpy(dtype=np.int64)[known]

    real_rows = np.arange(1, n_catalog)
    return real_rows[np.lexsort((real_rows, -train[real_rows], -recent[real_rows]))]


def trend_first_rankings(ranking: np.ndarray, carries: np.ndarray) -> np.ndarray:
    """
    For every condition code, the given ranking with the articles that carry
    that trend moved to the front, keeping their order. Articles without the
    trend follow in their original order, so every list stays complete.

    Arguments:
        ranking: (N,) catalog rows, best first.
        carries: (n_catalog, n_conditions) trend flags, from load_trend_flags.
    Returns:
        (n_conditions, N) one ranking per condition code.
    """
    out = np.empty((carries.shape[1], len(ranking)), dtype=ranking.dtype)
    for code in range(carries.shape[1]):
        off_trend = ~carries[ranking, code]
        out[code] = ranking[np.argsort(off_trend, kind="stable")]
    return out


def rank_per_trend(
    cases: TestCases, rankings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ranks and top lists for a method that gives every customer asking for the
    same trend the same ranking (popularity, trend popularity).

    Arguments:
        cases: The test cases.
        rankings: (n_conditions, N) one ranking of catalog rows per condition code.
    Returns:
        (ranks, top):
            ranks: (A,) 0-based rank of every correct answer.
            top: (C, max(ADHERENCE_KS)) the first catalog rows of each case's ranking.
    """
    n_conditions, n = rankings.shape
    # positions[code, row] = place of that row in the ranking of that code.
    positions = np.full((n_conditions, n + 1), n, dtype=np.int64)
    positions[np.arange(n_conditions)[:, None], rankings] = np.arange(n)[None, :]

    case_of_answer = np.repeat(np.arange(len(cases)), cases.n_answers())
    ranks = positions[cases.condition[case_of_answer], cases.answers]
    top = rankings[cases.condition, : max(ADHERENCE_KS)]
    return ranks, top


def rank_oracle(cases: TestCases) -> np.ndarray:
    """
    Self-check: the ranks a perfect method would give, with every case's
    correct answers at the very top. Must give Recall@100 = Recall@1000 = 1
    and NDCG@12 = 1.
    """
    starts = np.repeat(cases.answer_start[:-1], cases.n_answers())
    return np.arange(len(cases.answers)) - starts


def rank_random(cases: TestCases, n_articles: int, seed: int = 0) -> np.ndarray:
    """
    Self-check: the ranks a random ranking would give. Recall@k must come out
    close to k / n_articles; a higher value means answers leak somewhere.
    """
    return np.random.default_rng(seed).integers(0, n_articles, len(cases.answers))


def score(
    cases: TestCases,
    ranks: np.ndarray,
    top: Optional[np.ndarray] = None,
    carries: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    All metrics of the protocol for every test case.

    Arguments:
        cases: The test cases.
        ranks: (A,) 0-based rank of every correct answer.
        top: (C, max(ADHERENCE_KS)) the first catalog rows of each case's
            ranking, for trend adherence. None skips trend adherence.
        carries: The trend flags, from load_trend_flags. Needed with `top`.
    Returns:
        One row per test case: customer, condition and one column per metric.
    """
    per_case = pd.DataFrame({"customer": cases.customer, "condition": cases.condition})
    for k in RECALL_KS:
        per_case[f"recall@{k}"] = recall_at_k(ranks, cases.answer_start, k)
    per_case["ndcg@12"] = ndcg_at_k(ranks, cases.answer_start, 12)
    if top is not None:
        on_trend = carries[top, cases.condition[:, None]]
        for k in ADHERENCE_KS:
            per_case[f"trend_adherence@{k}"] = trend_adherence(on_trend[:, :k])
    return per_case


def summarize(
    per_case: pd.DataFrame, catalog: Catalog, n_samples: int = 1000
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Averages over all test cases with bootstrap confidence intervals, and
    averages per trend.

    Arguments:
        per_case: From score().
        catalog: The catalog, for the trend IDs.
        n_samples: Bootstrap samples per confidence interval.
    Returns:
        (overall, per_trend):
            overall: one row per metric, with mean, ci_low and ci_high (the
                micro-average), plus the macro-average over trends.
            per_trend: one row per trend with its number of test cases and the
                average of every metric.
    """
    metrics = [c for c in per_case.columns if c not in ("customer", "condition")]
    customer = per_case["customer"].to_numpy()

    per_trend = per_case.groupby("condition")[metrics].mean()
    per_trend.insert(0, "test_cases", per_case.groupby("condition").size())
    per_trend.index = [catalog.condition_vocab.idx_to_value[c] for c in per_trend.index]
    per_trend.index.name = "trend"

    rows = []
    for m in metrics:
        mean, low, high = bootstrap_ci(per_case[m].to_numpy(), customer, n_samples)
        rows.append(
            {
                "metric": m,
                "mean": mean,
                "ci_low": low,
                "ci_high": high,
                "macro_mean": per_trend[m].mean(),
            }
        )
    return pd.DataFrame(rows), per_trend.reset_index()


def save_results(
    cfg: GCPConfig,
    method: str,
    split: str,
    overall: pd.DataFrame,
    per_trend: pd.DataFrame,
    per_case: pd.DataFrame,
) -> str:
    """
    Save a method's results to gs://<bucket>/results/<method>/<split>/.
    per_case.csv keeps every test case's scores, so two methods can later be
    compared with bootstrap_ci on the difference of their per-case scores.

    Returns:
        The gs:// folder the results were saved to.
    """
    for name, df in [
        ("summary", overall),
        ("per_trend", per_trend),
        ("per_case", per_case),
    ]:
        with cfg.open(cfg.uri("results", method, split, f"{name}.csv"), "w") as f:
            df.to_csv(f, index=False)
    return cfg.uri("results", method, split)


BASELINES = ("popularity", "trend_popularity")
SELF_CHECKS = (
    "oracle",
    "random",
)  # Self-checks of the evaluation itself where oracle must give perfect scores, random must give expected scores.


def main():
    # Parse the command line arguments.
    parser = argparse.ArgumentParser(description="Evaluate baselines and models.")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(BASELINES),
        choices=list(BASELINES + SELF_CHECKS),
        help="oracle and random are self-checks of the evaluation itself",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate a random sample of this many test cases (for quick runs)",
    )
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap samples")
    parser.add_argument(
        "--no-save", action="store_true", help="print only, save nothing"
    )
    args = parser.parse_args()

    # Load the cached data and build the test cases.
    cfg = GCPConfig.from_yaml()
    catalog, sequences = load_cached(cfg)
    cases = build_test_cases(sequences, catalog, args.split)
    if args.limit is not None and args.limit < len(cases):
        sample = np.random.default_rng(0).choice(len(cases), args.limit, replace=False)
        cases = cases.subset(np.sort(sample))
    print(describe(cases))

    n_articles = len(catalog.article_ids) - 1
    carries = load_trend_flags(cfg, catalog)
    popularity = load_popularity_ranking(cfg, catalog, args.split)

    # Evaluate every requested method.
    for method in args.methods:
        top = None
        if method == "popularity":
            rankings = np.tile(popularity, (len(catalog.condition_vocab), 1))
            ranks, top = rank_per_trend(cases, rankings)
        elif method == "trend_popularity":
            ranks, top = rank_per_trend(
                cases, trend_first_rankings(popularity, carries)
            )
        elif method == "oracle":
            ranks = rank_oracle(cases)
        else:
            ranks = rank_random(cases, n_articles)

        per_case = score(cases, ranks, top, carries)
        overall, per_trend = summarize(per_case, catalog, args.bootstrap)

        print(f"\n{method} ({args.split}, {len(cases):,} test cases)")
        print(overall.round(4).to_string(index=False))
        if method in SELF_CHECKS:
            expected = {
                k: (1.0 if method == "oracle" else min(1.0, k / n_articles))
                for k in RECALL_KS
            }
            print(
                "expected recall:", {f"@{k}": round(v, 4) for k, v in expected.items()}
            )
        elif not args.no_save:
            print(
                f"saved to {save_results(cfg, method, args.split, overall, per_trend, per_case)}"
            )


if __name__ == "__main__":
    main()
