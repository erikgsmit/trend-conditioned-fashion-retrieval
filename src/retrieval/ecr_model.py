"""Trend-conditioned multi-vector retrieval model assembled from both towers."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data import PAD_IDX, Catalog
from src.fc_model import FeatureCrossingConfig
from src.model import ItemTower
from src.retrieval.dcm_encoder import DCMEncoder
from src.retrieval.ecr_tower import ExtendedConditionRetrieval, ExtendedCRConfig


class ExtendedCRModel(nn.Module):
    """DCM and trend fusion paired with the existing categorical ItemTower.

    The history encoder has its own learned article-ID table, indexed by the
    same catalog rows as ItemTower. It does not share the item tower's feature
    embeddings: ID embeddings describe past purchases, while the item tower
    represents candidate articles through their categorical attributes. Both
    paths are registered in this model so a retrieval loss can train them
    jointly into the same output space.

    Condition IDs come from catalog.condition_vocab, including NO_TREND;
    PAD_IDX remains reserved for padding in both new embedding tables.
    """

    def __init__(
        self,
        catalog: Catalog,
        cfg: FeatureCrossingConfig,
        extended_cfg: ExtendedCRConfig | None = None,
    ):
        super().__init__()
        extended_cfg = extended_cfg if extended_cfg is not None else ExtendedCRConfig()
        self.num_interests = extended_cfg.num_interests
        self.item_tower = ItemTower(catalog, cfg)
        # FeatureCrossing also supports output_dim=None. Use its resolved
        # width, so both towers agree even without an explicit projection.
        self.output_dim = self.item_tower.crossing.output_dim

        history_embeddings = nn.Embedding(
            len(catalog.article_ids), extended_cfg.history_embed_dim, padding_idx=PAD_IDX
        )
        condition_embeddings = nn.Embedding(
            len(catalog.condition_vocab), extended_cfg.trend_embed_dim, padding_idx=PAD_IDX
        )
        dcm = DCMEncoder(
            history_embeddings,
            num_interests=self.num_interests,
            output_dim=self.output_dim,
        )
        self.user_tower = ExtendedConditionRetrieval(
            dcm_encoder=dcm,
            trend_embed_layer=condition_embeddings,
            output_dim=self.output_dim,
        )

    def encode_items(self, rows: torch.Tensor) -> torch.Tensor:
        """(N,) catalog row indices -> (N, D) unit-norm item vectors."""
        return self.item_tower(rows)

    def encode_queries(
        self,
        history: torch.Tensor,
        history_len: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Left-padded histories and condition codes -> (B, K, D) queries.

        K=1 retains the head dimension. Empty histories use a trend-only
        query repeated across heads, produced by the same fusion network.
        """
        return self.user_tower(history, history_len, condition)
