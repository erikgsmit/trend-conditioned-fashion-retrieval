"""
Model building blocks for the Conditional Retrieval (CR) baseline.

Currently just the field-embedding layer: turns the integer feature codes
`src/data.py` already encodes (via `Vocab`) into equal-dimension "field"
vectors, the input DHEN's feature-crossing block will consume next.

"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import CONDITION_COL, PAD_IDX, Catalog, Vocab
from src.fc_model import FeatureCrossing, FeatureCrossingConfig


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
            (batch, num_fields, field_dim) for (batch,) codes, or
            (batch, L, num_fields, field_dim) for (batch, L) codes such as a
            purchase history. Fields are in the same order as `feature_cols`.
            order as `feature_cols`.
        """
        fields = [self.embeddings[col](features[col]) for col in self.feature_cols]
        return torch.stack(fields, dim=-2)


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
        column in catalog.features, on the same device as `rows`.
    """
    rows_np = rows.cpu().numpy()
    return {
        col: torch.from_numpy(feat_arr[rows_np]).long().to(rows.device)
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

class ItemTower(nn.Module):
    """
    One article -> one vector of `output_dim` numbers with length 1.

    Looks up the article's categorical codes, embeds each one, crosses them
    with the DHEN block, and normalises so the dot product with a query
    vector is a cosine similarity.
    """

    def __init__(self, catalog: Catalog, cfg: FeatureCrossingConfig):
        super().__init__()
        self.catalog = catalog
        self.embedding = FieldEmbedding(catalog.feature_vocabs, cfg.field_dim)
        self.crossing = FeatureCrossing(None, cfg, num_fields=len(catalog.features))

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            rows: (B,) int64 catalog row indices.
        Returns:
            (B, output_dim) item vectors, each with unit norm.
        """
        codes = gather_item_features(self.catalog, rows)   # 6 x (B,)
        fields = self.embedding(codes)                     # (B, 6, field_dim)
        crossed = self.crossing(fields)                    # (B, output_dim)
        return F.normalize(crossed, dim=-1)
    
class UserTower(nn.Module):
    """
    A customer's purchase history plus a condition -> one vector of
    `output_dim` numbers with length 1, in the same space as ItemTower's.

    Two input fields: the pooled purchase history, and the condition. The
    DHEN block mixes them, so the condition reweights the taste rather than
    merely sitting beside it. Either field can be switched off to produce
    the user_only and trend_only variants.
    """
    
    def __init__(
        self,
        item_tower: "ItemTower",
        cfg: FeatureCrossingConfig,
        use_history: bool = True,
        use_condition: bool = True,
    ):
        super().__init__()
        if not (use_history or use_condition):
            raise ValueError("at least one of use_history and use_condition must be True")

        self.catalog = item_tower.catalog
        # Shared with the item tower, so an article means the same thing
        # whether it is being retrieved or describing a customer.
        self.embedding = item_tower.embedding
        self.use_history = use_history
        self.use_condition = use_condition

        if use_history:
            n_features = len(self.catalog.features)
            self.history_proj = nn.Linear(n_features * cfg.field_dim, cfg.field_dim)
        if use_condition:
            self.condition_emb = build_condition_embedding(
                self.catalog.condition_vocab, cfg.field_dim
            )

        num_fields = int(use_history) + int(use_condition)
        self.crossing = FeatureCrossing(None, cfg, num_fields=num_fields)
        
    def forward(
        self,
        history: torch.Tensor,
        history_len: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Arguments:
            history: (B, L) int64 catalog row indices, left-padded.
            history_len: (B,) number of real purchases per customer.
            condition: (B,) int64 condition codes.
        Returns:
            (B, output_dim) query vectors, each with unit norm.
        """
        fields = []

        if self.use_history:
            codes = gather_item_features(self.catalog, history)
            h = self.embedding(codes)                   # (B, L, 6, d)
            h = h.flatten(start_dim=-2)                 # (B, L, 6*d)
            h = pool_history(h, history_len)            # (B, 6*d)
            fields.append(self.history_proj(h))         # (B, d)

        if self.use_condition:
            c = self.condition_emb({CONDITION_COL: condition})   # (B, 1, d)
            fields.append(c.squeeze(1))                          # (B, d)

        stacked = torch.stack(fields, dim=1)            # (B, num_fields, d)
        return F.normalize(self.crossing(stacked), dim=-1)
    
class CRModel(nn.Module):
    """
    The Conditional Retrieval two-tower model.

    Holds both towers and exposes them separately, because they are used at
    different times: every article is encoded once and indexed, while a query
    is encoded per request.
    """
    def __init__(
        self,
        catalog: Catalog,
        cfg: FeatureCrossingConfig,
        use_history: bool = True,
        use_condition: bool = True,
    ):
        super().__init__()
        self.item_tower = ItemTower(catalog, cfg)
        self.user_tower = UserTower(
            self.item_tower, cfg, use_history=use_history, use_condition=use_condition
        )

    def encode_items(self, rows: torch.Tensor) -> torch.Tensor:
        """(B,) catalog rows -> (B, output_dim) unit-norm item vectors."""
        return self.item_tower(rows)

    def encode_queries(
        self,
        history: torch.Tensor,
        history_len: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """A batch of customers and conditions -> (B, output_dim) unit-norm queries."""
        return self.user_tower(history, history_len, condition)
    