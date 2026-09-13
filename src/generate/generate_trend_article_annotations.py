import pandas as pd
import numpy as np

def compute_similarity(article_embeddings, trend_embeddings):
    return np.dot(article_embeddings, trend_embeddings.T)


def build_annotations(similarity_matrix, trends_df, articles_df, threshold):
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

    annotations_df.loc[~annotations_df["is_trend_match"], "primary_trend_name"] = "Baseline"  # If below threshold, mark as Baseline/No Match

    # Add binary flags for all 10 trends
    for i, name in enumerate(trends_df["trend_name"]):
        col = f"is_{name.lower().replace(' ', '_').replace('/', '_')}"
        annotations_df[col] = similarity_matrix[:, i] >= threshold

    return annotations_df


def verify_quality(similarity_matrix, top_n, trends_df, articles_df):
    for i, name in enumerate(trends_df["trend_name"]):
        top_items = np.argsort(similarity_matrix[:, i])[::-1][:top_n]
        print(f"\n[{name}]")
        for idx in top_items:
            score = similarity_matrix[idx, i]
            prod = articles_df.iloc[idx]["prod_name"]
            cat = articles_df.iloc[idx]["product_type_name"]
            print(f"  - {score:.3f} | {prod} ({cat})")


def main(top_n, threshold):
    trend_embeddings = np.load("data/processed/trend_embeddings.npy")
    article_embeddings = np.load("data/processed/catalog_embeddings.npy")
    trends_df = pd.read_csv("data/raw/trends_master.csv")
    articles_df = pd.read_csv("data/raw/articles.csv")

    similarity_matrix = compute_similarity(article_embeddings, trend_embeddings)
    annotations_df = build_annotations(similarity_matrix, trends_df, articles_df, threshold)

    output_path = "data/processed/article_trend_annotations.csv"
    annotations_df.to_csv(output_path, index=False)
    
    verify_quality(similarity_matrix, top_n, trends_df, articles_df)
    print(f"DELIVERABLE 1 CREATED: {output_path}")
    

if __name__ == "__main__":
    main(3, 0.40)