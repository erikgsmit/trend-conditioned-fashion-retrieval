import pandas as pd
import numpy as np
import os
from annotate_articles_with_trends import compute_similarity


def compare_thresholds(similarity_matrix, trends_df, articles_df, thresholds):
    top_scores = np.max(similarity_matrix, axis=1)
    top_trend_indices = np.argmax(similarity_matrix, axis=1)
    article_groups = articles_df["index_group_name"].values

    overall_results = []
    trend_results = []
    group_results = []

    for threshold in sorted(set(thresholds)):
        trend_match = top_scores >= threshold
        sum_mapped_articles = int(trend_match.sum())

        overall_results.append({
            "threshold": threshold,
            "mapped_articles": sum_mapped_articles,
            "ratio_mapped": round(float(trend_match.mean()), 3)
        })

        counts_per_top_trend = np.zeros(len(trends_df), dtype=int)

        for trend_index in top_trend_indices[trend_match]:
            counts_per_top_trend[trend_index] += 1

        for trend in range(len(trends_df)):
            trend_results.append({
                "trend_name": trends_df.iloc[trend]["trend_name"],
                "threshold": threshold,
                "mapped_articles": int(counts_per_top_trend[trend])
            })

        for group in pd.unique(article_groups):
            belongs_to_group = article_groups == group
            total_articles = int(belongs_to_group.sum())
            mapped_articles = int((trend_match & belongs_to_group).sum())

            group_results.append({
                "group": group,
                "threshold": threshold,
                "total_articles": total_articles,
                "mapped_articles": mapped_articles,
                "ratio_mapped": round(float(trend_match[belongs_to_group].mean()), 3)
            })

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

    sum_mapped["lost_from_previous"] = (-sum_mapped["mapped_articles"].diff()).astype("Int64")
    articles_mapped_per_trend["lost_from_previous"] = (-articles_mapped_per_trend.groupby("trend_name")["mapped_articles"].diff()).astype("Int64")
    articles_mapped_per_group["lost_from_previous"] = (-articles_mapped_per_group.groupby("group")["mapped_articles"].diff()).astype("Int64")

    return sum_mapped, articles_mapped_per_trend, articles_mapped_per_group


def print_results(sum_mapped, articles_mapped_per_trend, articles_mapped_per_group):
    mapping_coverage = sum_mapped.to_string(index=False)
    articles_per_top_trend = articles_mapped_per_trend.to_string(index=False)
    coverage_per_group = articles_mapped_per_group.pivot(
        index="group",
        columns="threshold",
        values="ratio_mapped"
    )

    print(f"\nMapping coverage:\n{mapping_coverage}")
    print(f"\nArticle counts per primary trend:\n{articles_per_top_trend}")
    print(f"\nRatio mapped within each group:\n{coverage_per_group}")


def main():
    trend_embeddings = np.load("data/processed/trend_embeddings.npy")
    article_embeddings = np.load("data/processed/article_embeddings.npy")
    trends_df = pd.read_csv("data/raw/trends_master.csv")
    articles_df = pd.read_csv("data/raw/articles.csv")
    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]
    sum_articles_mapped, articles_mapped_per_trend, articles_mapped_per_group = compare_thresholds(similarity_matrix, trends_df, articles_df, thresholds)

    os.makedirs("data/processed/threshold_calibration", exist_ok=True)
    sum_articles_mapped.to_csv("data/processed/threshold_calibration/sum_articles_mapped.csv", index=False)
    articles_mapped_per_trend.to_csv("data/processed/threshold_calibration/articles_mapped_per_trend.csv", index=False)
    articles_mapped_per_group.to_csv("data/processed/threshold_calibration/articles_mapped_per_group.csv", index=False)

    print_results(sum_articles_mapped, articles_mapped_per_trend, articles_mapped_per_group)
    print(f"Successfully saved as: \nsum_articles_mapped.csv \narticles_mapped_per_trend.csv \narticles_mapped_per_group.csv")
    

if __name__ == "__main__":
    main()
