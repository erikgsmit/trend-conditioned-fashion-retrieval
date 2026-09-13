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
    print("Loading {MODEL_NAME} model...")
    model = SentenceTransformer(MODEL_NAME)

    column_text = df[column].tolist()
    print("Encoding {len(column_text):} rows into embeddings...")

    embeddings = model.encode(
        column_text,
        batch_size = batch_size,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Successfully saved embeddings matrix {embeddings.shape} to {EMBEDDINGS_PATH}\n")
    return 

def concatenateCols(df, target_col_name, use_cols):
    df[target_col_name] = ""

    for col in use_cols:
        df[target_col_name] += (df[col].fillna("").astype(str) + " " 
        )
    df[target_col_name] = df[target_col_name].str.strip()
    return df

#Load raw datasets
trend_df = pd.read_csv(TRENDS_INPUT_PATH)
articles_df = pd.read_csv(ARTICLES_INPUT_PATH)

#Define columns to merge 
usecols = ["prod_name", 
           "product_type_name", 
           "product_group_name", 
           "colour_group_name", 
           "garment_group_name", 
           "detail_desc"]

#Concatenate H&M catalog metadata into new column article_text
concat_articles = concatenateCols(articles_df, "article_text", use_cols=usecols)

# Step B: Generate and save trend embeddings
print("--- Encoding Trends ---")
loadEmbeddingModel(
    column="summary_700char",
    batch_size=32,
    df=trend_df, 
    EMBEDDINGS_PATH=TREND_EMBEDDINGS_PATH
)

# Step C: Generate and save catalog embeddings
print("--- Encoding Catalog Items ---")
loadEmbeddingModel(
    column="article_text",
    batch_size=256,
    df= articles_df,
    EMBEDDINGS_PATH=ARTICLE_EMBEDDINGS_PATH
)
"""
loadEmbeddingModel("summary_700char", None, None, trend_df, TREND_EMBEDDINGS_PATH)
loadEmbeddingModel(concat_articles, 256, articles_df, ARTICLE_EMBEDDINGS_PATH)
"""