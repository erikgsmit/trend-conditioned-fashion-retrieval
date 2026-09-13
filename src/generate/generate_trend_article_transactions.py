import os
import pandas as pd

# File paths
TRANSACTIONS_PATH = "data/raw/transactions_train.csv"
ANNOTATIONS_PATH = "data/processed/article_trend_annotations.csv"
OUTPUT_PATH = "data/processed/trend_conditioned_transactions.csv"

# 1. Load Deliverable 1 (Trend Annotations)
print("Loading Deliverable 1 (article_trend_annotations.csv)...")
annotations_df = pd.read_csv(ANNOTATIONS_PATH)

# Select only the essential columns needed to enrich transactions
trend_lookup = annotations_df[[
    "article_id",
    "primary_trend_id",
    "primary_trend_name",
    "similarity_score",
    "is_trend_match"
]]

# 2. Load Transactions
# We only load the columns we need: customer, item, date, and price
usecols = ["t_dat", "customer_id", "article_id", "price"]

# OPTIONAL FILTER: Load only the last 3-6 months (e.g., from 2020-06-01 onwards)
# To load all 31M rows, remove the date filter
tx_df = pd.read_csv(TRANSACTIONS_PATH, usecols=usecols)

# 3. Join Transactions with Trend Annotations
trend_conditioned_tx = tx_df.merge(trend_lookup, on="article_id", how="left")

# Clean unassigned or missing matches
trend_conditioned_tx["primary_trend_name"] = trend_conditioned_tx["primary_trend_name"].fillna("Baseline")
trend_conditioned_tx["is_trend_match"] = trend_conditioned_tx["is_trend_match"].fillna(False)

# 5. Export Deliverable 2
os.makedirs("data/processed", exist_ok=True)

# Export as CSV
trend_conditioned_tx.to_csv(OUTPUT_PATH, index=False)
print(f"Deliverable 2 successfully saved as:\n  - {OUTPUT_PATH}\n")