import pandas as pd
import numpy as np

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

    annotations_df = pd.DataFrame({
        "article_id": articles_df["article_id"],
        "prod_name": articles_df["prod_name"],
        "product_type_name": articles_df["product_type_name"],
        "primary_trend_id": trends_df.loc[top_trend_indices, "trend_id"].values,
        "primary_trend_name": trends_df.loc[top_trend_indices, "trend_name"].values,
        "similarity_score": np.round(top_scores, 4),
        "is_trend_match": top_scores >= threshold
    })

    no_match = ~annotations_df["is_trend_match"]
    annotations_df.loc[no_match, ["primary_trend_id", "primary_trend_name"]] = ["BASELINE", "Baseline"]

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


def compare_thresholds(similarity_matrix, trends_df, thresholds):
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



def main(top_n, threshold):
    """
    Executes the trend-matching pipeline and saves article annotations as CSV.

    Orchestrates the annotation process by:
        1. Loading precomputed embeddings and raw CSV metadata.
        2. Calculating the pairwise similarity matrix between articles and trends.
        3. Generating trend match annotations with binary multi-trend flags.
        4. Saving the final annotated dataset to a CSV file.
        5. Printing the top-N matches per trend for inspection.
    """

    trend_embeddings = np.load("data/processed/trend_embeddings.npy")
    article_embeddings = np.load("data/processed/article_embeddings.npy")
    trends_df = pd.read_csv("data/raw/trends_master.csv")
    articles_df = pd.read_csv("data/raw/articles.csv")

    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)
    annotations_df = build_annotations(similarity_matrix, trends_df, articles_df, threshold)

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]
    threshold_summary, trend_counts_by_threshold = compare_thresholds(similarity_matrix, trends_df, thresholds)
    threshold_summary.to_csv("data/processed/threshold_calibration/threshold_summary.csv", index=False)
    trend_counts_by_threshold.to_csv("data/processed/threshold_calibration/trend_counts_by_threshold.csv", index=False)

    OUTPUT_PATH = "data/processed/article_trend_annotations.csv"
    annotations_df.to_csv(OUTPUT_PATH, index=False)
    
    verify_quality(similarity_matrix, top_n, trends_df, articles_df)
    print(f"Successfully saved as:\n  - {OUTPUT_PATH}\n")
    

if __name__ == "__main__":
    main(3, 0.40)