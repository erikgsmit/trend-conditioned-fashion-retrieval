import os
import pandas as pd


def merge(df, annotations, index_label):  #Join Transactions with Trend Annotations
    trend_conditioned_df = df.merge(annotations, on=index_label, how="left")

    # Clean unassigned or missing matches
    trend_conditioned_df["primary_trend_name"] = trend_conditioned_df["primary_trend_name"].fillna("Baseline")
    trend_conditioned_df["is_trend_match"] = trend_conditioned_df["is_trend_match"].fillna(False)

    return trend_conditioned_df


def main():
    TRANSACTIONS_PATH = "data/raw/transactions_train.csv"
    ANNOTATIONS_PATH = "data/processed/article_trend_annotations.csv"
    OUTPUT_PATH = "data/processed/trend_conditioned_transactions.csv"

    # 1. Load Deliverable 1 (Trend Annotations)
    print("Loading article_trend_annotations.csv...")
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
    transactions_df = pd.read_csv(TRANSACTIONS_PATH, usecols=usecols)

    trend_conditioned_df = merge(transactions_df, trend_lookup, "article_id")

    os.makedirs("data/processed", exist_ok=True)

    # Export as CSV
    trend_conditioned_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Successfully saved as:\n  - {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()



