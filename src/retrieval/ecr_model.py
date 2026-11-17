"""Trend-conditioned multi-vector retrieval model assembled from both towers."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data import PAD_IDX, Catalog
from src.fc_model import FeatureCrossingConfig
from src.model import FieldEmbedding, ItemTower
from src.retrieval.dcm_encoder import DCMEncoder
from src.retrieval.ecr_tower import ExtendedCR, ExtendedCRConfig


class HistoryFeatureEmbedding(nn.Module):
    """Map shared catalog rows to concatenated categorical feature embeddings.

    These feature tables are separate from the candidate ItemTower. Catalog
    codes move with the module, avoiding CPU lookups on the history path.
    They are reconstructed from the same catalog when loading a checkpoint.
    """

    padding_idx = PAD_IDX

    def __init__(self, catalog: Catalog, field_dim: int):
        super().__init__()
        self.embedding = FieldEmbedding(catalog.feature_vocabs, field_dim)
        self.embedding_dim = len(self.embedding.feature_cols) * field_dim
        self.register_buffer(
            "feature_codes",
            torch.stack([
                torch.as_tensor(catalog.features[name], dtype=torch.long)
                for name in self.embedding.feature_cols
            ], dim=-1),
            persistent=False,
        )

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        codes = self.feature_codes[rows]
        fields = self.embedding({
            name: codes[..., index]
            for index, name in enumerate(self.embedding.feature_cols)
        })
        return fields.flatten(start_dim=-2)

    def valid_mask(self, rows: torch.Tensor) -> torch.Tensor:
        """Paper history items require every categorical feature to be present."""
        return (rows != PAD_IDX) & (self.feature_codes[rows] > PAD_IDX).all(dim=-1)


class ExtendedCRModel(nn.Module):
    """Paper DCM and trend fusion paired with the categorical ItemTower.

    History article IDs look up categorical features, then DCM summarizes each
    item and dynamically clusters the resulting vectors. There is no learned
    article-ID embedding table in this path. Old DCM checkpoints are loaded
    with the code revision used to train them.

    Condition IDs come from catalog.condition_vocab, including NO_TREND;
    PAD_IDX remains reserved for missing features and condition padding.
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

        condition_embeddings = nn.Embedding(
            len(catalog.condition_vocab), extended_cfg.trend_embed_dim, padding_idx=PAD_IDX
        )
        history_embeddings = HistoryFeatureEmbedding(
            catalog, extended_cfg.history_embed_dim
        )
        dcm = DCMEncoder(
            history_embeddings, num_interests=self.num_interests,
            output_dim=self.output_dim,
            num_iterations=extended_cfg.dcm_iterations,
            summary_hidden_dim=extended_cfg.dcm_hidden_dim,
        )
        self.user_tower = ExtendedCR(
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
