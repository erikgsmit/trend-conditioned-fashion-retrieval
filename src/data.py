"""
Turns the BigQuery tables `articles`, `article_trend_annotations` and
`transactions_labeled` into the (user history, target item, condition)
examples the Conditional Retrieval (CR) baseline trains and evaluates on.

Run
    `python -m src.data`
once to build the cache in the bucket (gs://<bucket>/data/processed/training/), then call
    `load_cached(cfg)`
to get a (Catalog, Sequences) pair and wrap it in `CRDataset(sequences, split)` or 
`DCMDataset(sequences, split)` with split "train", "val" or "test".

"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.gcp import GCPConfig

CONDITION_COL = "condition"
NO_TREND = "NO_TREND"

ITEM_FEATURE_COLS = [
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "department_name",
    "index_group_name",
    "garment_group_name",
]

MAX_HISTORY_LEN = 50
PAD_IDX = 0  # reserved in every Vocab, and catalog row 0 is a padding article
SPLITS = ("train", "val", "test")  # a purchase's split code is its index here
CACHE_FOLDER = "training"  # under the bucket's processed/ prefix


@dataclass
class Vocab:
    """
    A string <-> integer-code mapping, with index 0 reserved for
    padding / missing / unrecognized values.
    """

    value_to_idx: dict
    idx_to_value: list

    @classmethod
    def build(cls, values: pd.Series) -> "Vocab":
        """
        Build a Vocab from a pandas Series of strings, dropping NaNs and
        sorting the unique values to make the mapping deterministic.

        Arguments:
            values: A pandas Series containing the categorical values to encode.
        Returns:
            A Vocab object containing the mapping from values to indices and vice versa.
        """
        uniq = sorted(v for v in values.dropna().unique())
        idx_to_value = ["<PAD>"] + list(uniq)
        value_to_idx = {v: i for i, v in enumerate(idx_to_value)}
        return cls(value_to_idx=value_to_idx, idx_to_value=idx_to_value)

    @classmethod
    def from_idx_to_value(cls, idx_to_value: list) -> "Vocab":
        """
        Reconstruct a Vocab from an idx_to_value list.In example, one loaded
        back from vocabs.json, rather than re-deriving it from raw data.
        The inverse of reading the idx_to_value attribute off a Vocab.

        Arguments:
            idx_to_value: A list of values where the index represents the encoded integer code.
        Returns:
            A Vocab object containing the mapping from values to indices and vice versa.
        """
        idx_to_value = list(idx_to_value)
        value_to_idx = {v: i for i, v in enumerate(idx_to_value)}
        return cls(value_to_idx=value_to_idx, idx_to_value=idx_to_value)

    def encode(self, values: pd.Series) -> np.ndarray:
        return values.map(self.value_to_idx).fillna(PAD_IDX).astype("int32").to_numpy()

    def __len__(self) -> int:
        return len(self.idx_to_value)


@dataclass
class Catalog:
    """
    Encoded article catalog. Each article's row index is its "item ID" in the
    CR baseline. Row 0 is a padding article (every code PAD_IDX), so real
    articles are rows 1..N, sorted by article_id.
    """

    article_ids: np.ndarray  # article_id strings by row ("" for the padding row)
    article_id_to_row: dict  # article_id -> row index in catalog
    features: dict  # col -> np.ndarray of int32 feature codes, one per row
    feature_vocabs: dict  # col -> Vocab for that feature
    condition: np.ndarray  # int32 trend code of each article (NO_TREND if none)
    condition_vocab: Vocab  # Vocab for the condition: the trends plus NO_TREND


def _with_padding_row(codes: np.ndarray) -> np.ndarray:
    """Prepend PAD_IDX, so row 0 is the padding article and real rows start at 1."""
    return np.concatenate([[PAD_IDX], codes]).astype("int32")


def load_catalog(cfg: GCPConfig) -> Catalog:
    """
    Load the article catalog from BigQuery, with each article's trend as its
    condition, and encode the categorical features and the condition into
    integer codes.

    Arguments:
        cfg: The GCP config.
    Returns:
        A Catalog whose row 0 is a padding article and rows 1..N are the
        articles sorted by article_id.
    """
    cols = ", ".join(f"a.{col}" for col in ITEM_FEATURE_COLS)
    articles = cfg.query(f"""
        SELECT
          a.article_id,
          {cols},
          IF(t.is_trend_match, t.primary_trend_id, '{NO_TREND}') AS {CONDITION_COL}
        FROM `{cfg.table("articles")}` AS a
        LEFT JOIN `{cfg.table("article_trend_annotations")}` AS t
          ON a.article_id = t.article_id
    """)
    # Sort here rather than in SQL: BigQuery may return rows in any order, and
    # the purchase query numbers articles in this same article_id order.
    articles = articles.sort_values("article_id").reset_index(drop=True)

    feature_vocabs = {col: Vocab.build(articles[col]) for col in ITEM_FEATURE_COLS}
    features = {
        col: _with_padding_row(feature_vocabs[col].encode(articles[col]))
        for col in ITEM_FEATURE_COLS
    }
    condition_vocab = Vocab.build(articles[CONDITION_COL])
    condition = _with_padding_row(condition_vocab.encode(articles[CONDITION_COL]))

    article_ids = np.concatenate([[""], articles["article_id"].to_numpy(dtype=str)])
    return Catalog(
        article_ids=article_ids,
        article_id_to_row={aid: row for row, aid in enumerate(article_ids) if row > 0},
        features=features,
        feature_vocabs=feature_vocabs,
        condition=condition,
        condition_vocab=condition_vocab,
    )


def _read_purchases(cfg: GCPConfig) -> dict[str, np.ndarray]:
    """
    Read `transactions_labeled` as small integer columns.

        customer: 0..C-1, customers numbered in customer_id order
        day:      the purchase date as days since 1970-01-01
        row:      the article's catalog row, 1..N in article_id order, the
                  same numbering as load_catalog (row 0 is padding)
        split:    0 = train, 1 = val, 2 = test (index into SPLITS)

    Arguments:
        cfg: The GCP config.
    Returns:
        A dict of int32 numpy arrays, one entry per purchase, in no particular order.
    """
    df = cfg.query(f"""
        WITH catalog AS (
          SELECT article_id, ROW_NUMBER() OVER (ORDER BY article_id) AS item_row
          FROM `{cfg.table("articles")}`
        ),
        customers AS (
          SELECT customer_id, ROW_NUMBER() OVER (ORDER BY customer_id) - 1 AS customer
          FROM (SELECT DISTINCT customer_id FROM `{cfg.table("transactions_labeled")}`)
        )
        SELECT
          u.customer,
          UNIX_DATE(p.t_dat) AS purchase_day,
          c.item_row,
          CASE p.split WHEN 'train' THEN 0 WHEN 'val' THEN 1 ELSE 2 END AS split
        FROM `{cfg.table("transactions_labeled")}` AS p
        JOIN catalog AS c ON c.article_id = p.article_id
        JOIN customers AS u ON u.customer_id = p.customer_id
    """)
    return {
        "customer": df["customer"].to_numpy(dtype="int32"),
        "day": df["purchase_day"].to_numpy(dtype="int32"),
        "row": df["item_row"].to_numpy(dtype="int32"),
        "split": df["split"].to_numpy(dtype="int32"),
    }


def _segment_starts(sorted_keys: np.ndarray) -> np.ndarray:
    """
    Given a sorted array of keys (e.g. customer codes), return the indices
    where each new key starts.

    Arguments:
        sorted_keys: A numpy array of sorted keys.
    Returns:
        A numpy array of the indices where a new key starts.
    """
    is_new = np.empty(len(sorted_keys), dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return np.flatnonzero(is_new)


def compute_history_ends(
    customer: np.ndarray, day: np.ndarray, split: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    For every purchase, find where its customer's history starts and ends in
    the sorted purchase arrays. The history is rows[customer_start:history_end].

    Assumes the purchases are sorted by (customer, day), so each customer's
    purchases form one block, and that every split comes after the previous
    one in time (train < val < test), so each split is a later part of the block.

    Arguments:
        customer: Per-purchase customer code, sorted.
        day: Per-purchase date as an integer, sorted within each customer.
        split: Per-purchase split code (0 = train, 1 = val, 2 = test).
    Returns:
        (customer_start, history_end), both int64 arrays of the same length:
            customer_start: index of the customer's first purchase.
            history_end: index one past the customer's last purchase that may
                be in this purchase's history:
                train: the first purchase on the same day, so same-day
                       purchases are excluded;
                val:   one past the customer's last train purchase;
                test:  one past the customer's last val (or train) purchase.
    """
    n = len(customer)
    idx = np.arange(n, dtype=np.int64)

    seg_starts = _segment_starts(customer)
    seg_lens = np.diff(np.append(seg_starts, n))
    seg_id = np.repeat(np.arange(len(seg_starts)), seg_lens)
    customer_start = seg_starts[seg_id].astype(np.int64)

    # Index of the first purchase of each (customer, day) block.
    new_day = np.empty(n, dtype=bool)
    new_day[0] = True
    new_day[1:] = (customer[1:] != customer[:-1]) | (day[1:] != day[:-1])
    day_start = np.maximum.accumulate(np.where(new_day, idx, 0))

    # Number of each customer's purchases in train, and in train + val.
    n_train = np.add.reduceat((split == 0).astype(np.int64), seg_starts)
    n_train_val = np.add.reduceat((split <= 1).astype(np.int64), seg_starts)

    history_end = np.select(
        [split == 0, split == 1],
        [day_start, customer_start + n_train[seg_id]],
        default=customer_start + n_train_val[seg_id],
    )
    return customer_start, history_end.astype(np.int64)


@dataclass
class Sequences:
    """
    One row per purchase, sorted by (customer, date). Each row carries enough
    to derive its own history window lazily, see `history_rows`, used by
    CRDataset.
    """

    rows: np.ndarray  # catalog row of the purchased article
    condition: np.ndarray  # condition code of the purchase (the article's trend)
    split: np.ndarray  # 0 = train, 1 = val, 2 = test
    customer: np.ndarray  # customer code
    customer_start: np.ndarray  # index of this customer's first purchase
    history_end: np.ndarray  # one past the last purchase allowed in the history

    def __len__(self) -> int:
        return len(self.rows)

    def history_rows(self, i: int) -> np.ndarray:
        """
        Catalog rows of the purchase history for purchase i: the last
        MAX_HISTORY_LEN purchases before history_end[i] (see compute_history_ends).
        """
        end = int(self.history_end[i])
        start = max(int(self.customer_start[i]), end - MAX_HISTORY_LEN)
        return self.rows[start:end]


def build_sequences(cfg: GCPConfig, catalog: Catalog) -> Sequences:
    """
    Read the purchases from `transactions_labeled`, sort them by
    (customer, date) and compute each purchase's history window.

    Arguments:
        cfg: The GCP config.
        catalog: The article catalog from load_catalog.
    Returns:
        The built Sequences object.
    """
    purchases = _read_purchases(cfg)
    if purchases["row"].max() >= len(catalog.article_ids):
        raise ValueError("purchase article rows don't match the catalog; rebuild both")

    order = np.lexsort((purchases["day"], purchases["customer"]))
    customer = purchases["customer"][order]
    day = purchases["day"][order]
    rows = purchases["row"][order]
    split = purchases["split"][order].astype(np.int8)
    del purchases, order

    customer_start, history_end = compute_history_ends(customer, day, split)
    return Sequences(
        rows=rows,
        condition=catalog.condition[rows],
        split=split,
        customer=customer,
        customer_start=customer_start,
        history_end=history_end,
    )


def pad_history(history_rows: np.ndarray, max_len: int = MAX_HISTORY_LEN) -> np.ndarray:
    """
    Left-pad (or truncate to the most recent max_len) a history array to
    a fixed length, using PAD_IDX.

    Arguments:
        history_rows: The history array to pad.
        max_len: The maximum length of the padded array.
    Returns:
        The padded history array.
    """
    trimmed = history_rows[-max_len:]
    if len(trimmed) == max_len:
        return trimmed.astype("int64")
    pad = np.full(max_len - len(trimmed), PAD_IDX, dtype="int64")
    return np.concatenate([pad, trimmed.astype("int64")])


class CRDataset:
    """
    PyTorch Dataset for the Conditional Retrieval (CR) baseline. Each example consists of:
        - history: left-padded catalog rows of the customer's purchase history, up to MAX_HISTORY_LEN.
        - history_len: the number of real purchases in the history (before padding).
        - target: the catalog row of the purchased article.
        - condition: the condition code of the purchase (the article's trend, or NO_TREND).
    """

    def __init__(self, sequences: Sequences, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.indices = np.flatnonzero(sequences.split == SPLITS.index(split))
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        i = int(self.indices[idx])
        seq = self.sequences
        hist_rows = seq.history_rows(i)
        return (
            torch.from_numpy(pad_history(hist_rows)),
            torch.tensor(min(len(hist_rows), MAX_HISTORY_LEN), dtype=torch.int64),
            torch.tensor(int(seq.rows[i]), dtype=torch.int64),
            torch.tensor(int(seq.condition[i]), dtype=torch.int64),
        )


class DCMDataset(CRDataset):
    """
    PyTorch Dataset for the Differentiable Clustering Module (DCM), adapting
    CRDataset. Each example is a dictionary of torch.int64 tensors containing:
        - history_ids: left-padded catalog rows of the customer's purchase history, up to MAX_HISTORY_LEN.
        - history_len: the number of real purchases in the history (before padding).
        - trend_id: the shared condition code of the purchase (the article's trend, or NO_TREND).
        - target_article_id: the shared catalog row of the purchased article.

    Histories keep the latest MAX_HISTORY_LEN (50) eligible purchases and use PAD_IDX (0) for padding. 
    Training excludes same-day and later purchases; validation uses training purchases; testing uses training 
    and validation purchases. Empty histories have all-zero history_ids and history_len 0.
    Shared article and trend IDs, including NO_TREND purchases, are preserved.

    Default DataLoader collation produces history_ids of shape (B, MAX_HISTORY_LEN) and history_len, 
    trend_id and target_article_id of shape (B,). Pass history_ids and history_len to DCMEncoder.

    Arguments:
        sequences: The shared purchase sequences from load_cached(cfg).
        split: The split to select: "train", "val" or "test".
    """

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Return one shared purchase example as a dictionary for DCM consumers.

        Arguments:
            idx: The example's index within the selected split.
        Returns:
            A dictionary of torch.int64 tensors containing history_ids,
            history_len, trend_id and target_article_id.
        """
        history, history_len, target, condition = super().__getitem__(idx)
        return {
            "history_ids": history,
            "history_len": history_len,
            "trend_id": condition,
            "target_article_id": target,
        }


def _save_npz(cfg: GCPConfig, name: str, **arrays) -> str:
    """Save arrays as <name>.npz in the bucket's cache folder."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    uri = cfg.uri("processed", CACHE_FOLDER, f"{name}.npz")
    with cfg.open(uri, "wb") as f:
        f.write(buffer.getvalue())
    return uri


def _load_npz(cfg: GCPConfig, name: str) -> dict:
    """Load all arrays of <name>.npz from the bucket's cache folder."""
    with cfg.open(cfg.uri("processed", CACHE_FOLDER, f"{name}.npz"), "rb") as f:
        npz = np.load(io.BytesIO(f.read()))
        return {key: npz[key] for key in npz.files}


def build_and_cache(cfg: GCPConfig) -> None:
    """
    Build the catalog and the purchase sequences from BigQuery and save them to
    gs://<bucket>/data/processed/training/:

    - catalog.npz: article ids, encoded features and conditions, one per catalog row.
    - sequences.npz: the sorted purchases with their history windows.
    - vocabs.json: the vocabularies, mapping integer codes back to strings.

    Arguments:
        cfg: The GCP config.
    """
    print("Loading catalog from BigQuery...")
    catalog = load_catalog(cfg)
    print(f"Articles: {len(catalog.article_ids) - 1:,} (+ 1 padding row)")
    print(f"Conditions: {catalog.condition_vocab.idx_to_value[1:]}\n")

    print("Building purchase sequences from transactions_labeled...")
    seq = build_sequences(cfg, catalog)
    counts = {name: int((seq.split == code).sum()) for code, name in enumerate(SPLITS)}
    print(
        f"Purchases: {len(seq):,} ({', '.join(f'{v:,} {k}' for k, v in counts.items())})"
    )
    print(f"Max history length: {MAX_HISTORY_LEN}\n")

    saved = [
        _save_npz(
            cfg,
            "catalog",
            article_ids=catalog.article_ids,
            condition=catalog.condition,
            **{f"feat__{col}": arr for col, arr in catalog.features.items()},
        ),
        _save_npz(
            cfg,
            "sequences",
            rows=seq.rows,
            condition=seq.condition,
            split=seq.split,
            customer=seq.customer,
            customer_start=seq.customer_start,
            history_end=seq.history_end,
        ),
    ]
    vocabs = {CONDITION_COL: catalog.condition_vocab.idx_to_value}
    vocabs.update({col: v.idx_to_value for col, v in catalog.feature_vocabs.items()})
    vocabs_uri = cfg.uri("processed", CACHE_FOLDER, "vocabs.json")
    with cfg.open(vocabs_uri, "w") as f:
        json.dump(vocabs, f, indent=1)
    saved.append(vocabs_uri)

    print("Saved:")
    for uri in saved:
        print(f"  - {uri}")


def load_cached(cfg: GCPConfig) -> tuple[Catalog, Sequences]:
    """
    Load a (Catalog, Sequences) pair from the cache written by build_and_cache.
    Run `python -m src.data` first if the cache doesn't exist yet.

    Arguments:
        cfg: The GCP config.
    Returns:
        A tuple containing the loaded Catalog and Sequences objects.
    """
    with cfg.open(cfg.uri("processed", CACHE_FOLDER, "vocabs.json"), "r") as f:
        vocabs = json.load(f)

    cat = _load_npz(cfg, "catalog")
    article_ids = cat["article_ids"]
    catalog = Catalog(
        article_ids=article_ids,
        article_id_to_row={
            str(aid): row for row, aid in enumerate(article_ids) if row > 0
        },
        features={col: cat[f"feat__{col}"] for col in ITEM_FEATURE_COLS},
        feature_vocabs={
            col: Vocab.from_idx_to_value(vocabs[col]) for col in ITEM_FEATURE_COLS
        },
        condition=cat["condition"],
        condition_vocab=Vocab.from_idx_to_value(vocabs[CONDITION_COL]),
    )

    sequences = Sequences(**_load_npz(cfg, "sequences"))
    return catalog, sequences


if __name__ == "__main__":
    build_and_cache(GCPConfig.from_yaml())
