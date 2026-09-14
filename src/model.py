"""
Model building blocks for the Conditional Retrieval (CR) baseline.

Currently just the field-embedding layer: turns the integer feature codes
`src/data.py` already encodes (via `Vocab`) into equal-dimension "field"
vectors, the input DHEN's feature-crossing block will consume next.



"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data import CONDITION_COL, PAD_IDX, Catalog, Vocab


class FieldEmbedding(nn.Module):
    """
    One nn.Embedding per feature column, each producing a `field_dim`
    vector, stacked into a fixed column order.
    """

    def __init__(self, feature_vocabs: dict[str, Vocab], field_dim: int):
        super().__init__()

        # Get all cols, and build an embedding for each col's vocab, with the same field_dim.
        self.feature_cols = list(feature_vocabs.keys())
        self.field_dim = field_dim

        # Embedding layer for each feature column, with padding index set to PAD_IDX.
        self.embeddings = nn.ModuleDict(
            {
                col: nn.Embedding(len(vocab), field_dim, padding_idx=PAD_IDX)
                for col, vocab in feature_vocabs.items()
            }
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Stack the field embeddings for a batch of feature codes, in the same
        order as `feature_cols`. Needed because the feature codes are stored in a dict, but the DHEN
        model expects a single tensor of shape (batch, num_fields, field_dim).

        Arguments:
            features: col -> int64 tensor of feature codes, one entry per column in `feature_cols`.
        Returns:
            (batch, num_fields, field_dim) tensor, fields in the same
            order as `feature_cols`.
        """
        fields = [self.embeddings[col](features[col]) for col in self.feature_cols]
        return torch.stack(fields, dim=1)


def gather_item_features(
    catalog: Catalog, rows: torch.Tensor
) -> dict[str, torch.Tensor]:
    """
    Look up a batch of catalog row indices' feature codes, ready to feed
    into a FieldEmbedding built from the same catalog's feature_vocabs.

    Arguments:
        catalog: The article catalog (see src/data.py).
        rows: int64 tensor of catalog row indices.
    Returns:
        col (str) -> int64 tensor of feature codes, one entry per
        column in catalog.features.
    """
    rows_np = rows.cpu().numpy()
    return {
        col: torch.from_numpy(feat_arr[rows_np]).long()
        for col, feat_arr in catalog.features.items()
    }


def build_condition_embedding(condition_vocab: Vocab, field_dim: int) -> FieldEmbedding:
    """
    Embedding for the user tower's condition field, kept as a separate
    table from the item tower's feature embeddings. CONDITION_COL
    happens to share a vocab with an item feature today,
    but condition and "this article's own feature value" are different
    roles, thus a shared table would stop making sense once CONDITION_COL
    is replaced by a real trend label.

    Arguments:
        condition_vocab: Vocab for the condition column (Catalog.condition_vocab).
        field_dim: Embedding dimension, matching the item tower's fields.
    Returns:
        A FieldEmbedding with a single field, keyed by CONDITION_COL.
        Given {CONDITION_COL: (batch,) condition codes}, returns
        (batch, 1, field_dim).
    """
    return FieldEmbedding({CONDITION_COL: condition_vocab}, field_dim)


def pool_history(
    item_embeddings: torch.Tensor, history_len: torch.Tensor
) -> torch.Tensor:
    """
    Mean-pool a batch of per-user history item embeddings into one vector
    per user, masking out padded slots.

    Arguments:
        item_embeddings: (batch, max_history_len, embed_dim), an
            embedding for every history slot.
        history_len: (batch,) actual number of real purchases per user,
            <= max_history_len.
    Returns:
        (batch, embed_dim) mean-pooled history vector per user. A user
        with history_len == 0 gets an all-zero vector.
    """
    batch, max_len, embed_dim = item_embeddings.shape
    positions = torch.arange(max_len, device=item_embeddings.device).unsqueeze(0)
    start = (max_len - history_len).unsqueeze(1)

    # Mask out the left-padded slots, and compute the mean over the remaining slots.
    mask = (positions >= start).to(item_embeddings.dtype).unsqueeze(-1)

    # Sum the embeddings over the history slots, and divide by the number of real slots (history_len).
    summed = (item_embeddings * mask).sum(dim=1)
    counts = history_len.clamp(min=1).to(item_embeddings.dtype).unsqueeze(-1)
    return summed / counts
