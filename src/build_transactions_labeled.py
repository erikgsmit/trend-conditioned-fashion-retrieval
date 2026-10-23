"""
Build the BigQuery table `transactions_labeled` (Deliverable 2): every H&M
purchase with its trend condition and its train/val/test split. All models
and baselines train and evaluate on this table.

The table is built by sql/transactions_labeled.sql. Run from the repo root:

    python -m src.build_transactions_labeled

"""

from pathlib import Path

from src.gcp import GCPConfig

SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "transactions_labeled.sql"
OUTPUT_TABLE = "transactions_labeled"


def build_sql(cfg: GCPConfig) -> str:
    """
    Read sql/transactions_labeled.sql and fill in the full table IDs.

    Arguments:
        cfg: The GCP config.
    Returns:
        The SQL query, ready to run.
    """
    return SQL_PATH.read_text().format(
        transactions_train=cfg.table("transactions_train"),
        article_trend_annotations=cfg.table("article_trend_annotations"),
        transactions_labeled=cfg.table(OUTPUT_TABLE),
    )


def summarize_table(cfg: GCPConfig):
    """
    Count rows, customers, dates and NO_TREND purchases per split.

    Arguments:
        cfg: The GCP config.
    Returns:
        A pandas DataFrame with one row per split, in date order.
    """
    return cfg.query(f"""
        SELECT
          split,
          COUNT(*) AS purchases,
          COUNT(DISTINCT customer_id) AS customers,
          MIN(t_dat) AS first_day,
          MAX(t_dat) AS last_day,
          ROUND(AVG(IF(condition = 'NO_TREND', 1, 0)), 3) AS no_trend_share
        FROM `{cfg.table(OUTPUT_TABLE)}`
        GROUP BY split
        ORDER BY first_day
    """)


def main():
    # Build the transactions_labeled table and print a summary per split.
    cfg = GCPConfig.from_yaml()

    print(f"Building {cfg.table(OUTPUT_TABLE)} from {SQL_PATH.name}...")
    cfg.bigquery_client().query(build_sql(cfg)).result()

    print("\nSummary per split:")
    print(summarize_table(cfg).to_string(index=False))


if __name__ == "__main__":
    main()
