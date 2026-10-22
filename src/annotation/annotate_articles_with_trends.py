"""
Annotate every H&M article with the fashion trends it matches.

Compares each article's text embedding with each trend's embedding (cosine
similarity), assigns a primary trend when the best score passes THRESHOLD,
and writes the result to the BigQuery table `article_trend_annotations`.

Run after `python -m src.embeddings.embeddings`, from the repo root:

    python -m src.annotation.annotate_articles_with_trends
"""

import pandas as pd
import numpy as np

from src.embeddings.embeddings import (
    align_rows,
    load_articles,
    load_embeddings,
    load_trends,
)
from src.gcp import GCPConfig

THRESHOLD = 0.40
TOP_N_PRINTED = 3
OUTPUT_TABLE = "article_trend_annotations"


def compute_similarity(article_embeddings, trend_embeddings):
    """
    Computes the cosine similarity matrix between article and trend embeddings.

    Arguments:
        article_embeddings: A 2D NumPy array of shape (n_articles, embedding_dim)
        trend_embeddings: A 2D NumPy array of shape (n_trends, embedding_dim)

    Returns:
        np.ndarray: A 2D NumPy array of shape (n_articles, n_trends) containing pairwise cosine similarity scores.
    """

    return np.dot(article_embeddings, trend_embeddings.T)


def build_annotations(similarity_matrix, trends_df, articles_df, threshold):
    """
    Builds an annotation DataFrame assigning primary and multi-label trends to articles.
    Identifies the highest-scoring trend for each article, applies a similarity threshold
    to classify matches versus baseline items, and appends binary indicator flags for every
    individual trend in the dataset.

    Arguments:
        similarity_matrix: A 2D NumPy array of shape (n_articles, n_trends)
        trends_df: DataFrame containing trend metadata
        articles_df: DataFrame containing catalog metadata
        threshold: Minimum similarity score required to qualify as an active trend match.

    Returns:
        pd.DataFrame: Annotated DataFrame containing article metadata, top trend assignments,
        similarity scores, and boolean match flags.
    """

    top_trend_indices = np.argmax(similarity_matrix, axis=1)
    top_scores = np.max(similarity_matrix, axis=1)

    annotations_df = pd.DataFrame(
        {
            "article_id": articles_df["article_id"],
            "prod_name": articles_df["prod_name"],
            "product_type_name": articles_df["product_type_name"],
            "primary_trend_id": trends_df.loc[top_trend_indices, "trend_id"].values,
            "primary_trend_name": trends_df.loc[top_trend_indices, "trend_name"].values,
            "similarity_score": np.round(top_scores, 4),
            "is_trend_match": top_scores >= threshold,
        }
    )

    no_match = ~annotations_df["is_trend_match"]
    annotations_df.loc[no_match, ["primary_trend_id", "primary_trend_name"]] = [
        "BASELINE",
        "Baseline",
    ]

    # Add binary flags for all 10 trends
    for i, name in enumerate(trends_df["trend_name"]):
        col = f"is_{name.lower().replace(' ', '_').replace('/', '_')}"
        annotations_df[col] = similarity_matrix[:, i] >= threshold

    return annotations_df


def verify_quality(similarity_matrix, top_n, trends_df, articles_df):
    """
    Prints the top matching catalog items for each trend for quality verification.
    """

    for i, name in enumerate(trends_df["trend_name"]):
        top_items = np.argsort(similarity_matrix[:, i])[::-1][:top_n]
        print(f"\n[{name}]")
        for idx in top_items:
            score = similarity_matrix[idx, i]
            prod = articles_df.iloc[idx]["prod_name"]
            cat = articles_df.iloc[idx]["product_type_name"]
            print(f"  - {score:.3f} | {prod} ({cat})")


def load_inputs(cfg):
    """
    Load the embeddings and the matching article and trend metadata, with the
    metadata rows reordered to line up with the embedding rows.

    Returns:
        (article_embeddings, trend_embeddings, articles_df, trends_df)
    """
    article_ids, article_embeddings, trend_ids, trend_embeddings = load_embeddings(cfg)
    articles_df = align_rows(
        load_articles(cfg, ["prod_name", "product_type_name"]),
        "article_id",
        article_ids,
    )
    trends_df = align_rows(load_trends(cfg), "trend_id", trend_ids)
    return article_embeddings, trend_embeddings, articles_df, trends_df


def main(top_n=TOP_N_PRINTED, threshold=THRESHOLD):
    """
    Executes the trend-matching pipeline and writes the article annotations to BigQuery.
    """
    cfg = GCPConfig.from_yaml()
    article_embeddings, trend_embeddings, articles_df, trends_df = load_inputs(cfg)

    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)
    annotations_df = build_annotations(
        similarity_matrix, trends_df, articles_df, threshold
    )

    table = cfg.write_table(annotations_df, OUTPUT_TABLE)

    verify_quality(similarity_matrix, top_n, trends_df, articles_df)
    n_matched = int(annotations_df["is_trend_match"].sum())
    print(
        f"\nWrote {len(annotations_df):,} annotations ({n_matched:,} matched a trend "
        f"at threshold {threshold}) to BigQuery table:\n  - {table}\n"
    )


if __name__ == "__main__":
    main()
