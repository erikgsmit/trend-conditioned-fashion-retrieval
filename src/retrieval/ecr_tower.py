"""Trend-conditioned multi-interest query tower and its configuration."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.retrieval.dcm_encoder import DCMEncoder


@dataclass
class ExtendedCRConfig:
    """
    Query-tower settings; retrieval width comes from the item tower.

    history_embed_dim is the width of the DCM's article-ID embedding table.
    trend_embed_dim is the width of the separate condition embedding table.
    num_interests=1 keeps a single head; larger values enable multiple heads.
    """

    num_interests: int = 4
    history_embed_dim: int = 64
    trend_embed_dim: int = 64

    def __post_init__(self) -> None:
        for name in ("num_interests", "history_embed_dim", "trend_embed_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    @classmethod
    def from_dict(cls, cfg: dict) -> "ExtendedCRConfig":
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
        return cls(**cfg)

    @classmethod
    def from_yaml(
        cls, path: Union[str, Path], key: Optional[str] = "extended_cr"
    ) -> "ExtendedCRConfig":
        """Read query settings, e.g. from configs/ecr_model.yaml."""
        import yaml

        with open(path) as f:
            doc = yaml.safe_load(f) or {}
        if key is not None:
            if key not in doc:
                raise KeyError(f"{path} has no top-level '{key}' section")
            doc = doc[key] or {}
        return cls.from_dict(doc)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_max_sim_queries(
        query_vectors : torch.Tensor, target_item_embeds : torch.Tensor
) -> torch.Tensor:

    """
    Extracts the best-matching query vector out of K heads per user instance.

    Uses argmax routing: k* = argmax_k <q_{u,t}^k, V_v> to select the single 
    query vector that best aligns with the positive target item embedding before
    passing it into the InfoNCE loss function. 

    Arguments:
        query_vectors (torch.Tensor): Shape (batch_size, K, output_dim) containing
        K trend-conditioned query vectors per batch_item
        target_item_embeds (torch.Tensor): Shape (batch_size, output_dim) containing
        positive target item embeddings
    """
    sims = torch.bmm(
        query_vectors, target_item_embeds.unsqueeze(-1)
    ).squeeze(-1)

    best_head_idx = torch.argmax(sims, dim=1)

    batch_indices = torch.arange(
        query_vectors.size(0)
    )
    return query_vectors[batch_indices, best_head_idx, :]

class ExtendedCR(nn.Module):
    def __init__(
            self,
            dcm_encoder: DCMEncoder,
            trend_embed_layer: nn.Embedding,
            output_dim: int = 64,
    ):
        super().__init__()
        if dcm_encoder.output_dim != output_dim:
            raise ValueError("DCM and query tower must use the same output_dim")
        self.dcm_encoder = dcm_encoder
        self.trend_embeddings = trend_embed_layer
        self.output_dim = output_dim

        self.trend_proj = nn.Linear(
            trend_embed_layer.embedding_dim, output_dim
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(output_dim *2, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(
            self,
            history_ids: torch.Tensor,
            history_len: torch.Tensor,
            trend_ids: torch.Tensor,
    ) -> torch.Tensor:

        """
        Forward pass projecting history sequences and trend IDs into K query vectors.

        Arguments:
            history_ids (torch.Tensor): Shape (batch_size, max_history_len)
            history_len (torch.Tensor): Shape (batch_size,)
            trend_ids (torch.Tensor): Shape (batch_size,) containing target trend ids 

        Returns:
            torch.Tensor: Shape (batch_size, K, output_dim) containing K L2-normalized 
            trend-conditioned query-vectors Q_{u,t}. Empty histories use the
            same fusion network with zero interests, giving a trend-only query
            repeated across all K heads.
        """

        u_implicit = self.dcm_encoder(history_ids, history_len)
        num_interests = u_implicit.size(1)

        c_trend = self.trend_embeddings(trend_ids)
        c_trend = F.normalize(self.trend_proj(c_trend), p=2, dim=-1)

        trend_alignment = torch.bmm(
            u_implicit, c_trend.unsqueeze(-1)
        ).squeeze(-1)

        alpha_K = F.softmax(trend_alignment, dim=-1).unsqueeze(-1)

        u_gated = alpha_K * u_implicit

        c_trend_expanded = c_trend.unsqueeze(1).expand(-1, num_interests, -1)

        joint_representation = torch.cat([u_gated, c_trend_expanded], dim=-1)

        fused_queries = self.fusion_mlp(joint_representation)

        """DCM already returns zero interests for empty histories.
        Keep the trend signal here so cold-start requests can still retrieve articles."""
        return F.normalize(fused_queries, p=2, dim=-1)
