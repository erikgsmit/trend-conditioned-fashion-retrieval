import pandas as pd
import numpy as np

# 1. Load the vectors
trend_embeddings = np.load("data/processed/trend_embeddings.npy")
catalog_embeddings = np.load("data/processed/catalog_embeddings.npy")

trends_df = pd.read_csv("data/raw/trends_master.csv")
articles_df = pd.read_csv("data/raw/articles.csv")

# 2. Compute similarity
similarity_matrix = np.dot(catalog_embeddings, trend_embeddings.T)

# 3. Find top trend for each article
top_trend_indices = np.argmax(similarity_matrix, axis=1)
top_scores = np.max(similarity_matrix, axis=1)

# 4. Spot check top 3 items per trend to verify quality
for i, name in enumerate(trends_df["trend_name"]):
    top_items = np.argsort(similarity_matrix[:, i])[::-1][:3]
    print(f"\n[{name}]")
    for idx in top_items:
        score = similarity_matrix[idx, i]
        prod = articles_df.iloc[idx]["prod_name"]
        cat = articles_df.iloc[idx]["product_type_name"]
        print(f"  - {score:.3f} | {prod} ({cat})")

# 5. Build annotation dataset
THRESHOLD = 0.40  # items scoring >= 0.40 are considered trend matches

annotations_df = pd.DataFrame({
    "article_id": articles_df["article_id"],
    "prod_name": articles_df["prod_name"],
    "product_type_name": articles_df["product_type_name"],
    "primary_trend_id": trends_df.loc[top_trend_indices, "trend_id"].values,
    "primary_trend_name": trends_df.loc[top_trend_indices, "trend_name"].values,
    "similarity_score": np.round(top_scores, 4),
    "is_trend_match": top_scores >= THRESHOLD
})

# If below threshold, mark as Baseline/No Match
annotations_df.loc[~annotations_df["is_trend_match"], "primary_trend_name"] = "Baseline"

# Add binary flags for all 10 trends
for i, name in enumerate(trends_df["trend_name"]):
    col = f"is_{name.lower().replace(' ', '_').replace('/', '_')}"
    annotations_df[col] = similarity_matrix[:, i] >= THRESHOLD

# Save Deliverable 1
output_path = "data/processed/article_trend_annotations.csv"
annotations_df.to_csv(output_path, index=False)
print(f"DELIVERABLE 1 CREATED: {output_path}")