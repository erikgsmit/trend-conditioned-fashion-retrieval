import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

TRENDS_INPUT_PATH = "data/raw/trends_master.csv"
EMBEDDINGS_OUTPUT_PATH = "data/processed/trend_embeddings.npy"

os.makedirs("data/processed", exist_ok=True)
print(f"Loading trend definitions from {TRENDS_INPUT_PATH}")
trends_df = pd.read_csv(TRENDS_INPUT_PATH)
trend_texts = trends_df["summary_700char"].tolist()
print(f"Found {len(trend_texts)} trend summaries to encode.")

MODEL_NAME = "all-MiniLM-L6-v2"
print(f"Initializing Transformer model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

print("Encoding trend summaries into a dense vector")
trend_embeddings = model.encode(
    trend_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

np.save(EMBEDDINGS_OUTPUT_PATH, trend_embeddings)
print("\n--- Trend Vectorization Complete ---")
print(f"Saved matrix to: {EMBEDDINGS_OUTPUT_PATH}")
print(f"Trend Embeddings Shape: {trend_embeddings.shape}")
