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

    history_embed_dim is the width of each history categorical feature field.
    trend_embed_dim is the width of the separate condition embedding table.
    num_interests=1 keeps a single head; larger values enable multiple heads.
    """

    num_interests: int = 4
    history_embed_dim: int = 64
    trend_embed_dim: int = 64
    dcm_type: str = "paper"
    dcm_iterations: int = 3
    dcm_hidden_dim: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "num_interests", "history_embed_dim", "trend_embed_dim", "dcm_iterations"
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.dcm_hidden_dim is not None and (
            type(self.dcm_hidden_dim) is not int or self.dcm_hidden_dim < 1
        ):
            raise ValueError("dcm_hidden_dim must be a positive integer or None")
        if self.dcm_type != "paper":
            raise ValueError("dcm_type must be 'paper'; use the old code for old DCM models")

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

        # Paper DCM returns squashed centroids, whose lengths carry routing
        # confidence. Normalize only for trend similarity; preserve their
        # original magnitudes in the fusion input.
        active_heads = u_implicit.norm(dim=-1) > 0
        directions = F.normalize(u_implicit, p=2, dim=-1)
        trend_alignment = torch.bmm(
            directions, c_trend.unsqueeze(-1)
        ).squeeze(-1)
        # All-empty histories retain uniform trend-only heads without NaNs.
        gate_mask = active_heads | ~active_heads.any(dim=1, keepdim=True)
        trend_alignment = trend_alignment.masked_fill(~gate_mask, float("-inf"))

        alpha_K = F.softmax(trend_alignment, dim=-1).unsqueeze(-1)

        u_gated = alpha_K * u_implicit

        c_trend_expanded = c_trend.unsqueeze(1).expand(-1, num_interests, -1)

        joint_representation = torch.cat([u_gated, c_trend_expanded], dim=-1)

        fused_queries = self.fusion_mlp(joint_representation)

        """DCM already returns zero interests for empty histories.
        Keep the trend signal here so cold-start requests can still retrieve articles."""
        queries = F.normalize(fused_queries, p=2, dim=-1)
        # Short histories have fewer than K active centroids. Repeating an
        # active query keeps their catalog maximum unchanged; a trend-only
        # inactive head could otherwise spuriously outrank the real interests.
        first_active = active_heads.long().argmax(dim=1)
        first_query = queries[
            torch.arange(len(queries), device=queries.device), first_active
        ].unsqueeze(1)
        return torch.where(active_heads.unsqueeze(-1), queries, first_query)
