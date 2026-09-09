"""
Turns the raw H&M transaction log + article catalog into the (user history,
target item, condition) examples the Conditional Retrieval (CR) baseline
trains and evaluates on.

When you want to use, run `python -m src.data` to build the cache, then call `load_cached()` to get a (Catalog, Sequences) pair.
The Catalog is the encoded article catalog, and the Sequences is the encoded transaction log with each purchase's history, target item, and condition.
After loading the cache, create a CRDataset with either the train or eval split to get PyTorch examples.

Design decisions:

  - CONDITION_COL = product_group_name. This is the CR "condition"
    the explicit-interest label attached to each purchase. Currently it's read straight off
    the item that was bought. It's a placeholder for the real fashion-trend
    label until that dataset exists.

  - Train/eval split: purchases before EVAL_START are train; purchases on
    or after EVAL_START (the last EVAL_WINDOW_DAYS days of data) are eval.

  - History is causal: a training example's history is only that customer's
    purchases strictly before that specific purchase's own date. An eval
    example's history is then frozen at the split date. This means that every eval example
    for a given customer uses the same pre-split history, not other
    eval-window purchases. This mirrors the paper's 14-day-train /
    15th-day-eval setup and avoids leaking eval-window future purchases
    into a user's representation.s
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import json
import numpy as np
import pandas as pd
import torch
import gc

CONDITION_COL = "product_group_name"

# No photos just yet
ITEM_FEATURE_COLS = [
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "department_name",
    "index_group_name",
    "garment_group_name",
]

MAX_HISTORY_LEN = 50
EVAL_WINDOW_DAYS = 7
PAD_IDX = 0  # reserved in every Vocab


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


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
    Encoded article catalog, with integer codes for categorical features and
    condition. Each article's row index is its "item ID" in the CR baseline.
    """

    article_ids: np.ndarray  # ids of all articles (ids in csv), sorted ascending
    article_id_to_row: dict  # article_id -> row index in catalog
    features: dict  # col -> np.ndarray of int32 feature codes
    feature_vocabs: dict  # col -> Vocab for that feature
    condition: np.ndarray  # int32 condition codes for each article
    condition_vocab: Vocab  # Vocab for the condition column


def load_catalog(data_raw: Path) -> Catalog:
    """
    Load the article catalog and encode its categorical features and
    condition column into integer codes, returning a Catalog object.
    So each row in the catalog corresponds to a unique article, and the
    features and condition are encoded as integer codes.

    Arguments:
        data_raw: The path to the raw data directory containing the articles.csv file.
    Returns:
        A Catalog object containing the article IDs, encoded features, and condition codes.
    """

    # Read the articles.csv file into a pandas DataFrame (this preserves the original order).
    articles = pd.read_csv(data_raw / "articles.csv")

    # Build vocabularies (one for each feature) and encode the features (create dict of encoded arrays).
    feature_vocabs = {col: Vocab.build(articles[col]) for col in ITEM_FEATURE_COLS}
    features = {
        col: feature_vocabs[col].encode(articles[col]) for col in ITEM_FEATURE_COLS
    }

    # Build the condition vocabulary and encode the condition column.
    condition_vocab = Vocab.build(articles[CONDITION_COL])
    condition = condition_vocab.encode(articles[CONDITION_COL])

    # Build a mapping from article_id to its row index (idx in all arrays) in the catalog, and get the array of article_ids.
    article_ids = articles["article_id"].to_numpy()
    article_id_to_row = {int(aid): i for i, aid in enumerate(article_ids)}

    return Catalog(
        article_ids=article_ids,
        article_id_to_row=article_id_to_row,
        features=features,
        feature_vocabs=feature_vocabs,
        condition=condition,
        condition_vocab=condition_vocab,
    )


def _segment_starts(sorted_keys: np.ndarray) -> np.ndarray:
    """
    Given a sorted array of keys (in our case, customer codes), return the indices where each new key starts.
    This is used to identify the start of each customer's transactions in the sorted transaction log.

    Arguments:
        sorted_keys: A numpy array of sorted keys (e.g., customer codes).
    Returns:
        A numpy array of indices indicating the start of each new key in the sorted_keys array.
    """
    is_new = np.empty(len(sorted_keys), dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return np.flatnonzero(is_new)


@dataclass
class Sequences:
    """
    One row per transaction, globally sorted by (customer, date). Each
    row carries enough to derive its own history window lazily, see
    `history_rows`, used by CRDataset. The columns are:
        - rows: article catalog row index of the purchased item
        - condition: condition code of the purchased item
        - is_eval: whether this transaction is in the evaluation window
        - customer_start: start index of this customer's transactions
        - pos: position of this transaction within the customer's history
        - frozen_end: end index of the frozen (eval) history for this customer
        - customer_code: integer code for the customer
        - customer_id_vocab: mapping from customer code to customer ID
        - split_date: the train/eval split date used to build this Sequences
    """

    rows: np.ndarray  # article catalog row index of the purchased item
    condition: np.ndarray  # condition code of the purchased item
    is_eval: np.ndarray  # whether this transaction is in the evaluation window
    customer_start: np.ndarray  # start index of this customer's transactions
    pos: np.ndarray  # position of this transaction within the customer's history
    frozen_end: np.ndarray  # end index of the frozen (eval) history for this customer
    customer_code: np.ndarray  # integer code for the customer
    customer_id_vocab: np.ndarray  # mapping from customer code to customer ID
    split_date: pd.Timestamp  # the train/eval split date used to build this Sequences

    def __len__(self) -> int:
        return len(self.rows)

    def customer_id_at(self, i: int) -> str:
        return self.customer_id_vocab[self.customer_code[i]]

    def history_rows(self, i: int) -> np.ndarray:
        """
        Return the article catalog row indices of the customer's purchase history
        for the transaction at index i. The history is causal, meaning it only includes
        purchases strictly before the transaction at index i. For eval transactions, the history
        is frozen at the split date, so it does not include any purchases in the evaluation window
        """
        end = (
            self.frozen_end[i]
            if self.is_eval[i]
            else self.customer_start[i] + self.pos[i]
        )
        start = max(int(self.customer_start[i]), int(end) - MAX_HISTORY_LEN)
        return self.rows[start:end]


def _read_transaction_arrays(
    data_raw: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read transactions_train.csv and return its columns as plain numpy
    arrays. customer_id is read as a pandas categorical column, which
    stores it internally as (unique values, per-row integer code) --
    exactly the split this function returns it as -- so sorting/grouping
    downstream can work on cheap int32 codes instead of strings.

    Arguments:
        data_raw: The path to the raw transaction data.
    Returns:
        A tuple (article_id_arr, customer_id_vocab, customer_codes, t_dat_arr):
            article_id_arr: raw article_id (int64) per transaction.
            customer_id_vocab: unique customer_id strings, indexed by
                customer code (i.e. the decode table for customer_codes).
            customer_codes: per-transaction customer code (int32), an
                index into customer_id_vocab.
            t_dat_arr: purchase date (datetime64) per transaction.
    """
    transactions = pd.read_csv(
        data_raw / "transactions_train.csv",
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": "int64", "customer_id": "category"},
        parse_dates=["t_dat"],
        date_format="%Y-%m-%d",
    )

    article_id_arr = transactions["article_id"].to_numpy()
    customer_id_vocab = transactions["customer_id"].cat.categories.to_numpy()
    customer_codes = transactions["customer_id"].cat.codes.to_numpy().astype("int32")
    t_dat_arr = transactions["t_dat"].to_numpy()

    # Delete the original DataFrame to free up memory, since we only need the numpy arrays now.
    del transactions
    gc.collect()

    return article_id_arr, customer_id_vocab, customer_codes, t_dat_arr


def map_ids_to_rows(query_ids: np.ndarray, catalog_ids: np.ndarray) -> np.ndarray:
    """
    Map each id in query_ids to its position (row index) in catalog_ids,
    via binary search.

    Arguments:
        query_ids: Ids to look up (e.g. a transaction history's article_id column).
        catalog_ids: Reference array whose position of each id is that
            id's row index (e.g. Catalog.article_ids).
    Returns:
        An int32 array the same length as query_ids: the row index in
        catalog_ids for each id that is present, or -1 for any id not
        found in catalog_ids.
    """
    sort_order = np.argsort(catalog_ids)
    sorted_ids = catalog_ids[sort_order]

    # searchsorted gives an insertion point even for ids that aren't present,
    # so clip it into range and then confirm the id actually matches there.
    pos_in_sorted = np.clip(
        np.searchsorted(sorted_ids, query_ids), 0, len(sorted_ids) - 1
    )
    found = sorted_ids[pos_in_sorted] == query_ids
    return np.where(found, sort_order[pos_in_sorted], -1).astype("int32")


def _customer_positions(
    customer_codes: np.ndarray, is_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute each transaction's position within its customer's purchase
    history. Assumes transactions are already sorted by (customer, date),
    so each customer's transactions form a contiguous block.

    Arguments:
        customer_codes: Per-transaction customer code, sorted so each
            customer's transactions form a contiguous block.
        is_eval: Per-transaction eval-window flag (same order).
    Returns:
        A tuple (customer_start, pos, frozen_end):
            customer_start: start index of this transaction's customer's block.
            pos: this transaction's offset within its customer's block, i.e.
                how many of that customer's purchases precede it.
            frozen_end: end index (exclusive) of this customer's frozen,
                pre-split history. The same value for every one of that
                customer's eval-window transactions, so their history
                never grows to include other eval-window purchases.
    """
    seg_starts = _segment_starts(customer_codes).astype("int32")
    seg_ends = np.append(seg_starts[1:], len(customer_codes)).astype("int32")
    seg_id = np.repeat(np.arange(len(seg_starts), dtype="int32"), seg_ends - seg_starts)

    customer_start = seg_starts[seg_id]
    pos = np.arange(len(customer_codes), dtype="int32") - customer_start

    seg_len = seg_ends - seg_starts
    eval_count = np.add.reduceat(is_eval.astype("int32"), seg_starts)
    n_frozen = seg_len - eval_count
    frozen_end = customer_start + n_frozen[seg_id]

    return customer_start, pos, frozen_end


def build_sequences(data_raw: Path, catalog: Catalog) -> Sequences:
    """
    Build the Sequences object from the raw transaction log and the article catalog.
    Each transaction is encoded with its corresponding article index, condition, and customer information.
    The transactions are sorted by (customer, date) to enable history construction.

    Arguments:
        data_raw: The path to the raw transaction data.
        catalog: The article catalog.
    Returns:
        The built Sequences object.
    """

    article_id_arr, customer_id_vocab, customer_codes, t_dat_arr = (
        _read_transaction_arrays(data_raw)
    )

    # Compute the split date for train/eval. Last EVAL_WINDOW_DAYS days of data are eval, the rest are train.
    split_date = pd.Timestamp(t_dat_arr.max()) - pd.Timedelta(days=EVAL_WINDOW_DAYS - 1)

    # Map article_id to catalog row index.
    row = map_ids_to_rows(article_id_arr, catalog.article_ids)
    del article_id_arr
    gc.collect()

    # Drop any purchases of articles not in the catalog, and print how many were dropped.
    found = row != -1
    n_missing = int((~found).sum())
    if n_missing:
        print(
            f"build_sequences: dropping {n_missing:,} purchases of articles not in the catalog"
        )
        row = row[found]
        customer_codes = customer_codes[found]
        t_dat_arr = t_dat_arr[found]
    del found
    gc.collect()

    # Sort the data by date and customer.
    order = np.lexsort((t_dat_arr, customer_codes)).astype("int32")
    customer_codes = customer_codes[order]
    t_dat_arr = t_dat_arr[order]
    row = row[order]
    del order
    gc.collect()

    # Build the condition array and the is_eval boolean array, which indicates whether each transaction is in the evaluation window.
    cond_arr = catalog.condition[row]
    is_eval = t_dat_arr >= np.datetime64(split_date)

    customer_start, pos_arr, frozen_end = _customer_positions(customer_codes, is_eval)

    return Sequences(
        rows=row,
        condition=cond_arr,
        is_eval=is_eval,
        customer_start=customer_start.astype("int64"),
        pos=pos_arr,
        frozen_end=frozen_end.astype("int64"),
        customer_code=customer_codes,
        customer_id_vocab=customer_id_vocab,
        split_date=split_date,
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
        - history: a left-padded array of article catalog row indices representing the customer's purchase history, up to MAX_HISTORY_LEN.
        - history_len: the actual length of the customer's purchase history (before padding).
        - target: the article catalog row index of the purchased item (the target for retrieval).
        - condition: the condition code of the purchased item (the explicit-interest label).
    The dataset is split into "train" and "eval" based on the is_eval flag in the Sequences object.
    """

    def __init__(self, sequences: Sequences, split: str):
        self._torch = torch
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        want_eval = split == "eval"
        self.indices = np.flatnonzero(sequences.is_eval == want_eval)
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        """
        Return a single example from the dataset, consisting of:
            - history: a left-padded array of article catalog row indices representing the customer's purchase history, up to MAX_HISTORY_LEN.
            - history_len: the actual length of the customer's purchase history (before padding).
            - target: the article catalog row index of the purchased item (the target for retrieval).
            - condition: the condition code of the purchased item (the explicit-interest label).

        Arguments:
            idx: The index of the example to retrieve from the dataset.
        """

        torch = self._torch
        i = int(self.indices[idx])
        seq = self.sequences
        hist_rows = seq.history_rows(i)
        history = pad_history(hist_rows)
        history_len = min(len(hist_rows), MAX_HISTORY_LEN)
        return (
            torch.from_numpy(history),
            torch.tensor(history_len, dtype=torch.int64),
            torch.tensor(int(seq.rows[i]), dtype=torch.int64),
            torch.tensor(int(seq.condition[i]), dtype=torch.int64),
        )


def build_and_cache(
    data_raw: Optional[Path] = None, out_dir: Optional[Path] = None
) -> None:
    """
    Build and cache the dataset. Meaning, load the raw transaction log and article catalog, encode them into integer codes,
    and write out the processed sequences, catalog, and vocabularies to disk for later use in training and evaluation. The output files are:

    - sequences.npz: Contains the transaction sequences with their corresponding article indices, conditions, evaluation
        flags, customer start indices, positions, frozen end indices, and customer codes.
    - catalog.npz: Contains the article catalog with article IDs, conditions, and encoded features.
    - vocabs.json: Contains the vocabularies for conditions and features, mapping integer codes back to their original string values.

    Arguments:
        data_raw: Optional path to the directory containing the raw data.
        out_dir: Optional path to the directory where the cached files will be stored.
    """

    # Basic setup for input and output directories.
    root = project_root()
    data_raw = data_raw or (root / "data" / "raw")
    out_dir = out_dir or (root / "data" / "processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load the article catalog
    print("Loading catalog:")
    catalog = load_catalog(data_raw)
    print(f"Num of articles: {len(catalog.article_ids)}")
    print(f"Num of feature columns: {len(catalog.features)}")
    print(f"Num of condition codes: {len(catalog.condition_vocab)} \n")

    # Build the purchase sequences from the transaction log
    print("Building purchase sequences:")
    seq = build_sequences(data_raw, catalog)
    n_train = int((~seq.is_eval).sum())
    n_eval = int(seq.is_eval.sum())
    print(
        f"Built {len(seq):,} purchase sequences ({n_train:,} train, {n_eval:,} eval) from transaction log"
    )
    print(
        f"Max history length: {MAX_HISTORY_LEN}, eval window: {EVAL_WINDOW_DAYS} days"
    )
    print(f"Train/eval split date: {seq.split_date}\n")

    # Save the sequences and catalog to disk in compressed .npz format, and save the vocabularies to a JSON file.
    np.savez_compressed(
        out_dir / "sequences.npz",
        rows=seq.rows,
        condition=seq.condition,
        is_eval=seq.is_eval,
        customer_start=seq.customer_start,
        pos=seq.pos,
        frozen_end=seq.frozen_end,
        customer_code=seq.customer_code,
        customer_id_vocab=seq.customer_id_vocab,
        split_date=np.datetime64(seq.split_date),
    )

    np.savez_compressed(
        out_dir / "catalog.npz",
        article_ids=catalog.article_ids,
        condition=catalog.condition,
        **{f"feat__{col}": arr for col, arr in catalog.features.items()},
    )

    vocabs = {"condition": catalog.condition_vocab.idx_to_value}
    vocabs.update({col: v.idx_to_value for col, v in catalog.feature_vocabs.items()})
    with open(out_dir / "vocabs.json", "w") as f:
        json.dump(vocabs, f, indent=1)

    print(f"Wrote cache to {out_dir}/ (sequences.npz, catalog.npz, vocabs.json)")


def load_cached(processed_dir: Optional[Path] = None) -> tuple[Catalog, Sequences]:
    """
    Load a (Catalog, Sequences) pair from the cache written by
    build_and_cache. Call build_and_cache first if the cache doesn't exist yet.

    Arguments:
        processed_dir: Optional path to the directory containing the cached files.

    Returns:
        A tuple containing the loaded Catalog and Sequences objects.
    """
    processed_dir = processed_dir or (project_root() / "data" / "processed")

    with open(processed_dir / "vocabs.json") as f:
        vocabs = json.load(f)

    cat_npz = np.load(processed_dir / "catalog.npz", allow_pickle=True)
    article_ids = cat_npz["article_ids"]
    catalog = Catalog(
        article_ids=article_ids,
        article_id_to_row={int(aid): i for i, aid in enumerate(article_ids)},
        features={col: cat_npz[f"feat__{col}"] for col in ITEM_FEATURE_COLS},
        feature_vocabs={
            col: Vocab.from_idx_to_value(vocabs[col]) for col in ITEM_FEATURE_COLS
        },
        condition=cat_npz["condition"],
        condition_vocab=Vocab.from_idx_to_value(vocabs["condition"]),
    )

    seq_npz = np.load(processed_dir / "sequences.npz", allow_pickle=True)
    sequences = Sequences(
        rows=seq_npz["rows"],
        condition=seq_npz["condition"],
        is_eval=seq_npz["is_eval"],
        customer_start=seq_npz["customer_start"],
        pos=seq_npz["pos"],
        frozen_end=seq_npz["frozen_end"],
        customer_code=seq_npz["customer_code"],
        customer_id_vocab=seq_npz["customer_id_vocab"],
        split_date=pd.Timestamp(seq_npz["split_date"][()]),
    )

    return catalog, sequences


if __name__ == "__main__":
    build_and_cache()
