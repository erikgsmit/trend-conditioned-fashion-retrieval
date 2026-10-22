"""
Text embeddings for the trend annotation pipeline.

Reads the article catalog from BigQuery and the trend summaries from the
bucket, encodes both with the same sentence-transformer, and saves the
embeddings to gs://<bucket>/data/processed/embeddings/.

Run (from the repo root):

    python -m src.embeddings.embeddings

Outputs (all in the bucket):
    article_ids.npy         (n_articles,)       article_id strings, sorted
    article_embeddings.npy  (n_articles, 384)   row i belongs to article_ids[i]
    trend_ids.npy           (n_trends,)         trend_id strings, in file order
    trend_embeddings.npy    (n_trends, 384)     row j belongs to trend_ids[j]

The id files are saved next to the embeddings because BigQuery returns rows
in no guaranteed order. Anything that uses the embeddings should load them
with load_embeddings(), which returns ids and vectors together, instead of
assuming they line up with some other table's row order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.gcp import GCPConfig

MODEL_NAME = "all-MiniLM-L6-v2"

# Article columns combined into the text that gets embedded.
ARTICLE_TEXT_COLS = [
    "prod_name",
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "garment_group_name",
    "detail_desc",
]

TRENDS_FILE = "trends_master.csv"
TREND_TEXT_COL = "summary_700char"
EMBEDDINGS_FOLDER = "embeddings"  # under the bucket's processed/ prefix


def load_articles(cfg: GCPConfig, columns: list[str]) -> pd.DataFrame:
    """
    Read the article catalog from BigQuery, sorted by article_id so the order
    is the same on every run.

    article_id stays a string (e.g. "0108775015"), exactly as it is in the
    BigQuery tables, so later joins on article_id match.

    Arguments:
        cfg: The GCP config.
        columns: Article columns to read in addition to article_id.
    Returns:
        DataFrame with article_id followed by `columns`.
    """
    cols = ", ".join(["article_id"] + [c for c in columns if c != "article_id"])
    return cfg.query(
        f"SELECT {cols} FROM `{cfg.table('articles')}` ORDER BY article_id"
    )


def load_trends(cfg: GCPConfig) -> pd.DataFrame:
    """
    Read trends_master.csv from the bucket's raw/ folder.

    Arguments:
        cfg: The GCP config.
    Returns:
        DataFrame with all columns in trends_master.csv.
    """
    with cfg.open(cfg.uri("raw", TRENDS_FILE), "rb") as f:
        return pd.read_csv(f)


def _embedding_uri(cfg: GCPConfig, name: str) -> str:
    return cfg.uri("processed", EMBEDDINGS_FOLDER, f"{name}.npy")


def save_array(cfg: GCPConfig, array: np.ndarray, name: str) -> str:
    """
    Save one array as <name>.npy in the bucket's embeddings folder.

    Arguments:
        cfg: The GCP config.
        array: The array to save.
        name: The name of the array, e.g. "article_embeddings".
    Returns:
        The URI of the saved file.
    """
    uri = _embedding_uri(cfg, name)
    with cfg.open(uri, "wb") as f:
        np.save(f, array)
    return uri


def load_array(cfg: GCPConfig, name: str) -> np.ndarray:
    """
    Load one <name>.npy array from the bucket's embeddings folder.
    Arguments:
        cfg: The GCP config.
        name: The name of the array, e.g. "article_embeddings".
    Returns:
        The loaded array.
    """
    with cfg.open(_embedding_uri(cfg, name), "rb") as f:
        return np.load(f)


def load_embeddings(
    cfg: GCPConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the saved embeddings together with the ids they belong to.

    Returns:
        (article_ids, article_embeddings, trend_ids, trend_embeddings)
    """
    article_ids = load_array(cfg, "article_ids")
    article_emb = load_array(cfg, "article_embeddings")
    trend_ids = load_array(cfg, "trend_ids")
    trend_emb = load_array(cfg, "trend_embeddings")
    if len(article_ids) != len(article_emb) or len(trend_ids) != len(trend_emb):
        raise ValueError(
            "ids and embeddings have different lengths; re-run "
            "`python -m src.embeddings.embeddings`"
        )
    return article_ids, article_emb, trend_ids, trend_emb


def align_rows(df: pd.DataFrame, id_col: str, ids: np.ndarray) -> pd.DataFrame:
    """
    Reorder `df` so that row i has id ids[i], i.e. so it lines up with the
    embedding rows saved next to `ids`. Raises if any id is missing or
    duplicated, instead of silently mismatching rows and vectors.

    Arguments:
        df: DataFrame containing the id column.
        id_col: Name of the column in `df` containing the ids.
        ids: Array of ids to align to.
    Returns:
        DataFrame with the same columns as `df`, but rows reordered to match `ids`.
    """
    if df[id_col].duplicated().any():
        raise ValueError(f"duplicate values in {id_col}")
    indexed = df.set_index(df[id_col].astype(str), drop=False)
    missing = pd.Index(ids).difference(indexed.index)
    if len(missing):
        raise ValueError(
            f"{len(missing)} ids from the embeddings are not in the table "
            f"(e.g. {list(missing[:3])}); re-run `python -m src.embeddings.embeddings`"
        )
    return indexed.loc[ids].reset_index(drop=True)


def loadEmbeddingModel(column, batch_size, df, model=None):
    """
    Encode a text column of a DataFrame into normalized sentence embeddings.

    Arguments:
        column: Name of the column in `df` containing the text to encode.
        batch_size: Number of texts encoded per batch.
        df: DataFrame containing the text.
        model: An already loaded SentenceTransformer. None loads MODEL_NAME,
            so pass one in when encoding several columns to load it only once.

    Returns:
        np.ndarray of shape (len(df), embedding_dim), L2-normalized rows.
    """
    if model is None:
        print(f"Loading {MODEL_NAME} model...")
        model = SentenceTransformer(MODEL_NAME)

    column_text = df[column].tolist()
    print(f"Encoding {len(column_text):,} rows into embeddings...")

    return model.encode(
        column_text,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )


def concatenateCols(df, target_col_name, use_cols):
    """
    Concatenates multiple DataFrame columns into a single target payload string.

    This function safely converts column inputs into strings, filling missing values (NaNs)
    with empty strings, performs row-wise concatenation and normalises formatting by collapsing
    duplicate internal whitespaces and trimming leading/trailing spaces.

    Parameters:
        df (pd.DataFrame): The input DataFrame containing the columns to combine.
        target_col_name (str): The name of the new column created to store concatenated text payloads.
        use_cols (list[str]): An ordered list of column names in `df` to merge.

    Returns:
        pd.DataFrame: The modified DataFrame containing the newly created `target_col_name` column.
    """
    # Ensure use_cols is evaluated over a DataFrame structure
    sub_df = df[use_cols].copy()

    sub_df = sub_df.fillna("").astype(str)

    # Join row-wise across columns if multiple, or convert directly if single
    if isinstance(sub_df, pd.DataFrame):
        df[target_col_name] = sub_df.agg(" ".join, axis=1)
    else:
        df[target_col_name] = sub_df

    # Collapse multiple consecutive spaces into a single space and trim edges
    df[target_col_name] = (
        df[target_col_name].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    return df


def main():
    """
    Encode trends and articles and save the embeddings (plus their ids) to the bucket. The basic flow is:

        1. Read trend summaries from the bucket and articles from BigQuery.
        2. Combine the article text columns into one string per article.
        3. Encode both with the same model and save to data/processed/embeddings/.
    """
    cfg = GCPConfig.from_yaml()

    print("Loading trends from the bucket and articles from BigQuery...")
    trend_df = load_trends(cfg)
    articles_df = load_articles(cfg, ARTICLE_TEXT_COLS)
    articles_df = concatenateCols(articles_df, "article_text", ARTICLE_TEXT_COLS)
    print(f"{len(trend_df)} trends, {len(articles_df):,} articles\n")

    print(f"Loading {MODEL_NAME} model...")
    model = SentenceTransformer(MODEL_NAME)

    print("--- Encoding Trends ---")
    trend_emb = loadEmbeddingModel(TREND_TEXT_COL, 32, trend_df, model)
    print("--- Encoding Catalog Items ---")
    article_emb = loadEmbeddingModel("article_text", 256, articles_df, model)

    saved = [
        save_array(cfg, trend_df["trend_id"].to_numpy(dtype=str), "trend_ids"),
        save_array(cfg, trend_emb, "trend_embeddings"),
        save_array(cfg, articles_df["article_id"].to_numpy(dtype=str), "article_ids"),
        save_array(cfg, article_emb, "article_embeddings"),
    ]
    print(
        f"\nSaved trend embeddings {trend_emb.shape} and article embeddings {article_emb.shape}:"
    )
    for uri in saved:
        print(f"  - {uri}")


if __name__ == "__main__":
    main()
