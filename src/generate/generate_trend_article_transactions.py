import os
import pandas as pd


def build_df(ANNOTATIONS_PATH, df, index_label):
    """
    Loads trend annotations and enriches an input DataFrame via a left join.
    Reads article trend annotations, extracts relevant trend metadata columns,
    and merges them onto the provided DataFrame along `index_label`. Missing or
    unmatched records are assigned default baseline values.

    Arguments:
        ANNOTATIONS_PATH: File path to the CSV file containing article trend annotations.
        df: The primary DataFrame to be enriched.
        index_label: The column name to join on.

    Returns:
        pd.DataFrame: Merged DataFrame containing the original data enriched
        with trend IDs, trend names, similarity scores, and match flags.
    """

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

    trend_conditioned_df = df.merge(trend_lookup, on=index_label, how="left")

    # Clean unassigned or missing matches
    trend_conditioned_df["primary_trend_name"] = trend_conditioned_df["primary_trend_name"].fillna("Baseline")
    trend_conditioned_df["primary_trend_id"] = trend_conditioned_df["primary_trend_id"].fillna("BASELINE")
    trend_conditioned_df["is_trend_match"] = trend_conditioned_df["is_trend_match"].fillna(False)
    
    return trend_conditioned_df


def filter_transactions(TRANSACTIONS_PATH):
    """
    Loads a filtered subset of columns from the raw transactions dataset.
    Optimizes memory usage by reading only the transaction date, customer
    identifier, article identifier, and purchase price.

    Arguments:
        TRANSACTIONS_PATH: File path to the raw transactions CSV file.

    Returns:
        pd.DataFrame: DataFrame restricted to the columns ['t_dat',
            'customer_id', 'article_id', 'price'].
    """

    # We only load the columns we need: customer, item, date, and price
    usecols = ["t_dat", "customer_id", "article_id", "price"]
    transactions_df = pd.read_csv(TRANSACTIONS_PATH, usecols=usecols)

    return transactions_df


def main():
    """
    Runs the transaction enrichment pipeline and exports the conditioned data.

    Coordinates loading selected transaction columns, annotating them with
    trend metadata, ensuring target directories exist, and saves the
    final dataset as a CSV.
    """

    TRANSACTIONS_PATH = "data/raw/transactions_train.csv"
    ANNOTATIONS_PATH = "data/processed/article_trend_annotations.csv"
    OUTPUT_PATH = "data/processed/trend_conditioned_transactions.csv"

    os.makedirs("data/processed", exist_ok=True)

    transactions_df = filter_transactions(TRANSACTIONS_PATH)
    trend_conditioned_df = build_df(ANNOTATIONS_PATH, transactions_df, "article_id")

    # Export as CSV
    trend_conditioned_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Successfully saved as:\n  - {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()