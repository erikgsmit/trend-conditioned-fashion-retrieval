import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

TRENDS_INPUT_PATH = "data/raw/trends_master.csv"
ARTICLES_INPUT_PATH = "data/raw/articles.csv"

TREND_EMBEDDINGS_PATH = "data/processed/trend_embeddings.npy"
ARTICLE_EMBEDDINGS_PATH = "data/processed/article_embeddings.npy"

os.makedirs("data/processed", exist_ok=True)

def loadEmbeddingModel(column, batch_size, df, EMBEDDINGS_PATH):
    # Loading in embedding model
    MODEL_NAME = "all-MiniLM-L6-v2"
    model = SentenceTransformer(MODEL_NAME)

    column_text = df[column].tolist()
    embeddings = model.encode(
        column_text,
        batch_size = batch_size,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    np.save(EMBEDDINGS_PATH, embeddings)
    return 

def concatenateCols(df, target_col_name, use_cols):
    df[target_col_name] = ""

    for col in use_cols:
        df[target_col_name] += (df[col].fillna("").astype(str) + " " 
        )
    df[target_col_name] = df[target_col_name].str.strip()
    return df

trend_df = pd.read_csv(TRENDS_INPUT_PATH)
articles_df = pd.read_csv(ARTICLES_INPUT_PATH)
usecols = ["prod_name", "product_type_name", "product_group_name", "colour_group_name", "garment_group_name", "detail_desc"]

concat_articles = concatenateCols(articles_df, usecols)

loadEmbeddingModel("summary_700char", None, None, trend_df, TREND_EMBEDDINGS_PATH)
loadEmbeddingModel(concat_articles, 256, articles_df, ARTICLE_EMBEDDINGS_PATH)
