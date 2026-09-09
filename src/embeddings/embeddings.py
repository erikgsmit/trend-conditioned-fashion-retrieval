import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Paths
TRENDS_INPUT_PATH = "data/raw/trends_master.csv"
ARTICLES_INPUT_PATH = "data/raw/articles.csv"

TREND_EMBEDDINGS_PATH = "data/processed/trend_embeddings.npy"
ARTICLE_EMBEDDINGS_PATH = "data/processed/catalog_embeddings.npy"
ARTICLE_MAPPINGS_PATH = "data/processed/catalog_id_map.csv"

os.makedirs("data/processed", exist_ok=True)

# Model
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

# Trend encoding
trends_df = pd.read_csv(TRENDS_INPUT_PATH)
trend_texts = trends_df["summary_700char"].tolist()
trend_embeddings = model.encode(
    trend_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

np.save(TREND_EMBEDDINGS_PATH, trend_embeddings)

# Articles encoding
articles_df = pd.read_csv(ARTICLES_INPUT_PATH)

# Build text descriptions from catalog metadata
articles_df["catalog_text"] = (
    articles_df["prod_name"].fillna("") + " " +
    articles_df["product_type_name"].fillna("") + " " +
    articles_df["colour_group_name"].fillna("") + " " +
    articles_df["graphical_appearance_name"].fillna("") + " " +
    articles_df["detail_desc"].fillna("")
)

catalog_texts = articles_df["catalog_text"].tolist()

catalog_embeddings = model.encode(
    catalog_texts,
    batch_size=256,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Save catalog embeddings & ID mapping
np.save(ARTICLE_EMBEDDINGS_PATH, catalog_embeddings)
articles_df[["article_id", "product_code", "prod_name", "product_type_name"]].to_csv(
    ARTICLE_MAPPINGS_PATH, index=False
)
