from pathlib import Path
import pandas as pd
from sklearn.utils import resample

# Constants
RAW_TRANS_PATH = Path("data/raw/transactions_train.csv")
PROCESSED_ARTICLES_PATH = Path("data/processed/article_trend_annotations.csv")
OUTPUT_DIR = Path("data/processed/training")

VAL_DAYS = 14
BASELINE_RATIO = 0.5  # Downsample Baseline items to 50% of Trend Mapped count
SEED = 42


def load_and_split_transactions(trans_path: Path, val_days: int = 14):
    """Split transaction history by time (last N days for validation)."""
    print("Loading transactions...")
    df_trans = pd.read_csv(trans_path)
    df_trans["t_dat"] = pd.to_datetime(df_trans["t_dat"])
    
    cutoff_date = df_trans["t_dat"].max() - pd.Timedelta(days=val_days)
    
    train_trans = df_trans[df_trans["t_dat"] < cutoff_date]
    val_trans = df_trans[df_trans["t_dat"] >= cutoff_date]
    
    print(f"Transactions Split -> Train: {len(train_trans):,}, Val: {len(val_trans):,}")
    return train_trans, val_trans


def load_articles(articles_path: Path) -> pd.DataFrame:
    """Load article trend annotations and fill missing values as 'Baseline'."""
    print("Loading article trend annotations...")
    df_articles = pd.read_csv(articles_path)
    df_articles["primary_trend_name"] = df_articles["primary_trend_name"].fillna("Baseline")
    return df_articles


def downsample_train_baseline(
    df_articles: pd.DataFrame, 
    train_trans: pd.DataFrame, 
    target_ratio: float = 0.5, 
    seed: int = 42
) -> pd.DataFrame:
    """Filter training articles and downsample Baseline items using stratified resampling."""
    print("Downsampling Baseline articles for training set...")
    
    # Filter articles appearing in training transactions
    train_article_ids = set(train_trans["article_id"].unique())
    train_articles = df_articles[df_articles["article_id"].isin(train_article_ids)].copy()

    # Split mapped vs baseline
    mapped_items = train_articles[train_articles["primary_trend_name"] != "Baseline"]
    baseline_items = train_articles[train_articles["primary_trend_name"] == "Baseline"]

    # Calculate target sample size
    desired_samples = int(len(mapped_items) * target_ratio)

    n_samples = min(desired_samples, len(baseline_items))

    if n_samples < len(baseline_items):
            baseline_downsampled = resample(
                baseline_items,
                replace=False,
                n_samples=n_samples,
                random_state=seed,
                stratify=baseline_items["product_type_name"],
            )
    else:
        print(f"Target sample size ({desired_samples}) exceeds available baseline items ({len(baseline_items)}). Keeping all baseline items.")
        baseline_downsampled = baseline_items

    # Recombine mapped + downsampled baseline
    final_train_catalog = (
        pd.concat([mapped_items, baseline_downsampled])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    print(
        f"Train Catalog -> Mapped: {len(mapped_items):,}, "
        f"Baseline: {len(baseline_downsampled):,} (Filtered from {len(baseline_items):,})"
    )
    return final_train_catalog


def save_splits(train_catalog: pd.DataFrame, full_catalog: pd.DataFrame, output_dir: Path):
    """Export processed catalog splits to csv format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / "train_articles.csv"
    val_path = output_dir / "val_articles.csv"
    
    train_catalog.to_csv(train_path, index=False)
    full_catalog.to_csv(val_path, index=False)
    
    print(f"Successfully saved:")
    print(f" - Train Catalog: {train_path} ({len(train_catalog):,} rows)")
    print(f" - Val Catalog (Full Unfiltered): {val_path} ({len(full_catalog):,} rows)")


def main():
    # 1. Split transactions by date cutoff
    train_trans, val_trans = load_and_split_transactions(RAW_TRANS_PATH, val_days=VAL_DAYS)

    # 2. Load articles catalog
    df_articles = load_articles(PROCESSED_ARTICLES_PATH)

    # 3. Downsample Baseline items for training
    train_catalog = downsample_train_baseline(
        df_articles=df_articles,
        train_trans=train_trans,
        target_ratio=BASELINE_RATIO,
        seed=SEED,
    )

    # 4. Save train and val datasets
    save_splits(
        train_catalog=train_catalog,
        full_catalog=df_articles,
        output_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()