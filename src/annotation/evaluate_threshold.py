"""
Compare how many articles get a trend label at different similarity
thresholds, overall, per trend and per index group (Ladieswear, Menswear, ...).

Reads the embeddings from the bucket and writes the comparison tables to
gs://<our_bucket>/results/threshold_calibration/. Run from the repo root:

    python -m src.annotation.evaluate_threshold
"""

import pandas as pd
import numpy as np

from src.annotation.annotate_articles_with_trends import compute_similarity
from src.embeddings.embeddings import (
    align_rows,
    load_articles,
    load_embeddings,
    load_trends,
)
from src.gcp import GCPConfig

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]
RESULTS_FOLDER = "threshold_calibration"


def compare_thresholds(similarity_matrix, trends_df, articles_df, thresholds):
    """
    Compares mapped article counts and coverage across similarity thresholds,
    including results per trend, per clothing group, and losses between thresholds.

    Arguments:
        similarity_matrix: Array of article-to-trend similarity scores.
        trends_df: DataFrame containing trend metadata.
        articles_df: DataFrame containing article metadata and clothing groups.
        thresholds: List of similarity thresholds to compare.

    Returns:
        tuple: DataFrames containing overall, per-trend, and per-group results.
    """

    top_scores = np.max(similarity_matrix, axis=1)
    top_trend_indices = np.argmax(similarity_matrix, axis=1)
    article_groups = articles_df["index_group_name"].values

    overall_results = []
    trend_results = []
    group_results = []

    for threshold in sorted(set(thresholds)):
        trend_match = top_scores >= threshold
        sum_mapped_articles = int(trend_match.sum())

        overall_results.append(
            {
                "threshold": threshold,
                "mapped_articles": sum_mapped_articles,
                "ratio_mapped": round(float(trend_match.mean()), 3),
            }
        )

        counts_per_top_trend = np.zeros(len(trends_df), dtype=int)

        for trend_index in top_trend_indices[trend_match]:
            counts_per_top_trend[trend_index] += 1

        for trend in range(len(trends_df)):
            trend_results.append(
                {
                    "trend_name": trends_df.iloc[trend]["trend_name"],
                    "threshold": threshold,
                    "mapped_articles": int(counts_per_top_trend[trend]),
                }
            )

        for group in pd.unique(article_groups):
            belongs_to_group = article_groups == group
            total_articles = int(belongs_to_group.sum())
            mapped_articles = int((trend_match & belongs_to_group).sum())

            group_results.append(
                {
                    "group": group,
                    "threshold": threshold,
                    "total_articles": total_articles,
                    "mapped_articles": mapped_articles,
                    "ratio_mapped": round(
                        float(trend_match[belongs_to_group].mean()), 3
                    ),
                }
            )

    sum_mapped = pd.DataFrame(overall_results)

    articles_mapped_per_trend = (
        pd.DataFrame(trend_results)
        .sort_values(["trend_name", "threshold"])
        .reset_index(drop=True)
    )
    articles_mapped_per_group = (
        pd.DataFrame(group_results)
        .sort_values(["group", "threshold"])
        .reset_index(drop=True)
    )

    sum_mapped["lost_from_previous"] = (-sum_mapped["mapped_articles"].diff()).astype(
        "Int64"
    )
    articles_mapped_per_trend["lost_from_previous"] = (
        -articles_mapped_per_trend.groupby("trend_name")["mapped_articles"].diff()
    ).astype("Int64")
    articles_mapped_per_group["lost_from_previous"] = (
        -articles_mapped_per_group.groupby("group")["mapped_articles"].diff()
    ).astype("Int64")

    return sum_mapped, articles_mapped_per_trend, articles_mapped_per_group


def print_results(sum_mapped, articles_mapped_per_trend, articles_mapped_per_group):
    """
    Prints threshold comparison results for manual inspection.

    Arguments:
        sum_mapped: Overall mapping results.
        articles_mapped_per_trend: Mapping results per trend.
        articles_mapped_per_group: Mapping results per clothing group.
    """

    mapping_coverage = sum_mapped.to_string(index=False)
    articles_per_top_trend = articles_mapped_per_trend.to_string(index=False)
    coverage_per_group = articles_mapped_per_group.pivot(
        index="group", columns="threshold", values="ratio_mapped"
    )

    print(f"\nMapping coverage:\n{mapping_coverage}")
    print(f"\nArticle counts per primary trend:\n{articles_per_top_trend}")
    print(f"\nRatio mapped within each group:\n{coverage_per_group}")


def main():
    """
    Executes the threshold comparison pipeline and saves the results as CSV in the bucket.

    Orchestrates the comparison process by loading embeddings, aligning metadata, computing similarity,
    and generating comparison tables for different thresholds. The results are printed to the console
    and saved to the specified GCP bucket.
    """
    cfg = GCPConfig.from_yaml()

    article_ids, article_embeddings, trend_ids, trend_embeddings = load_embeddings(cfg)
    articles_df = align_rows(
        load_articles(cfg, ["index_group_name"]), "article_id", article_ids
    )
    trends_df = align_rows(load_trends(cfg), "trend_id", trend_ids)
    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)

    results = dict(
        zip(
            [
                "sum_articles_mapped",
                "articles_mapped_per_trend",
                "articles_mapped_per_group",
            ],
            compare_thresholds(similarity_matrix, trends_df, articles_df, THRESHOLDS),
        )
    )

    print_results(*results.values())
    print("\nSaved:")
    for name, df in results.items():
        uri = cfg.uri("results", RESULTS_FOLDER, f"{name}.csv")
        with cfg.open(uri, "w") as f:
            df.to_csv(f, index=False)
        print(f"  - {uri}")


if __name__ == "__main__":
    main()
