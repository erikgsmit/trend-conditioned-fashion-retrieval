import pandas as pd
import numpy as np
from annotate_articles_with_trends import compute_similarity


def compare_thresholds(similarity_matrix, trends_df, articles_df, thresholds):
    top_scores = np.max(similarity_matrix, axis=1)
    top_trend_indices = np.argmax(similarity_matrix, axis=1)
    total_articles = similarity_matrix.shape[0]

    summary = []
    trend_counts_by_threshold = pd.DataFrame({
        "trend_id": trends_df["trend_id"].values,
        "trend_name": trends_df["trend_name"].values
    })

    previous_threshold_count = None

    for threshold in sorted(thresholds):
        trend_match = top_scores >= threshold
        sum_mapped_articles = int(trend_match.sum())

        if previous_threshold_count is not None:
            lost_from_previous = (previous_threshold_count - sum_mapped_articles)
        else:
            lost_from_previous = None

        summary.append({
            "threshold": threshold,
            "mapped_articles": sum_mapped_articles,
            "ratio_mapped": round(sum_mapped_articles / total_articles, 3),
            "lost_from_previous": lost_from_previous
        })

        counts = np.zeros(len(trends_df), dtype=int)
        for trend_index in top_trend_indices[trend_match]:
            counts[trend_index] += 1

        trend_counts_by_threshold[f"{threshold:.2f}"] = counts
        previous_threshold_count = sum_mapped_articles

    threshold_summary = pd.DataFrame(summary)
    threshold_summary["lost_from_previous"] = (threshold_summary["lost_from_previous"].astype("Int64"))

    print(f"\nMapping coverage: \n{threshold_summary.to_string(index=False)}")
    print(f"\nArticle counts per primary trend:\n{trend_counts_by_threshold.to_string(index=False)}")

    return threshold_summary, trend_counts_by_threshold


def main():
    trend_embeddings = np.load("data/processed/trend_embeddings.npy")
    article_embeddings = np.load("data/processed/article_embeddings.npy")
    trends_df = pd.read_csv("data/raw/trends_master.csv")
    articles_df = pd.read_csv("data/raw/articles.csv")
    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]
    threshold_summary, trend_counts_by_threshold = compare_thresholds(similarity_matrix, trends_df, thresholds)
    threshold_summary.to_csv("data/processed/threshold_calibration/threshold_summary.csv", index=False)
    OUTPUT_PATH = "data/processed/threshold_calibration/trend_counts_by_threshold.csv"
    trend_counts_by_threshold.to_csv(OUTPUT_PATH, index=False)

    print(f"Successfully saved as:\n  - {OUTPUT_PATH}\n")
    

if __name__ == "__main__":
    main()