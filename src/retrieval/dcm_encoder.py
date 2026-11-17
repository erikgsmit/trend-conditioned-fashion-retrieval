"""History-dependent DCM clustering from Fan et al. (KDD 2025), Eqs. 2–7.

History features are summarized with a GELU MLP, initialized by validity-aware
farthest-point selection, and clustered using single-assignment routing.
Unspecified paper settings and the reproducible evaluation initialization are
documented in docs/dcm_reproduction.md.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class DCMEncoder(nn.Module):
    """Construct implicit interests from each customer's own valid history.

    ``item_embed_layer`` maps catalog rows to concatenated item features and
    exposes ``embedding_dim``. It may also expose ``padding_idx`` and a
    ``valid_mask(rows)`` method. A plain Embedding can be supplied for standalone
    experiments; ExtendedCRModel supplies categorical article features.

    Unlike retrieval queries, these condition vectors retain the capsule
    squash magnitude (norm below 1). Empty or inactive clusters are zero.
    """

    def __init__(
        self,
        item_embed_layer: nn.Module,
        num_interests: int = 4,
        output_dim: int = 64,
        *,
        num_iterations: int = 3,
        summary_hidden_dim: int | None = None,
    ):
        super().__init__()
        input_dim = getattr(item_embed_layer, "embedding_dim", None)
        hidden_dim = output_dim if summary_hidden_dim is None else summary_hidden_dim
        for name, value in (
            ("embedding_dim", input_dim), ("num_interests", num_interests),
            ("output_dim", output_dim), ("num_iterations", num_iterations),
            ("summary_hidden_dim", hidden_dim),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.item_embeddings = item_embed_layer
        self.embed_dim = input_dim
        self.num_interests = num_interests
        self.output_dim = output_dim
        self.num_iterations = num_iterations
        self.item_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    @staticmethod
    def squash(vectors: torch.Tensor) -> torch.Tensor:
        """Eq. 3, extended continuously to zero with finite gradients."""
        norm = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        squared_norm = norm.square()
        return (squared_norm / (1 + squared_norm)) * (
            vectors / norm.clamp_min(torch.finfo(vectors.dtype).eps)
        )

    def initialize_centroids(
        self,
        item_vectors: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validity-aware farthest-point seeds, with distinct valid positions.

        Return centroids (B,K,D) and their history positions (B,K), using -1
        for inactive heads. Training picks the first valid position uniformly
        at random; evaluation picks the first valid position reproducibly.
        Selection is discrete, while gathered seed vectors retain gradients.
        """
        self._check_vectors(item_vectors, valid_mask)
        batch, length, width = item_vectors.shape
        if length == 0 or batch == 0:
            zeros = item_vectors.sum(dim=1, keepdim=True).expand(-1, self.num_interests, -1) * 0
            indices = torch.full(
                (batch, self.num_interests), -1,
                device=item_vectors.device, dtype=torch.long,
            )
            return zeros, indices

        # FPI uses dot products, as in Eqs. 5–6, without a routing temperature.
        with torch.no_grad():
            vectors = item_vectors.detach().masked_fill(~valid_mask.unsqueeze(-1), 0)
            count = valid_mask.sum(dim=1)
            if self.training:
                draws = torch.rand(
                    (batch, length), device=item_vectors.device, generator=generator,
                ).masked_fill(~valid_mask, -1)
                next_index = draws.argmax(dim=1)
            else:
                next_index = valid_mask.long().argmax(dim=1)
            selected = torch.zeros_like(valid_mask)
            max_similarity = item_vectors.new_full((batch, length), -torch.inf)
            indices = torch.full(
                (batch, self.num_interests), -1,
                device=item_vectors.device, dtype=torch.long,
            )
            batch_index = torch.arange(batch, device=item_vectors.device)
            for head in range(self.num_interests):
                active = count > head
                indices[:, head] = torch.where(active, next_index, -1)
                selected[batch_index, next_index] = True
                seed = vectors[batch_index, next_index]
                similarity = torch.bmm(vectors, seed.unsqueeze(-1)).squeeze(-1)
                max_similarity = torch.where(
                    active.unsqueeze(-1),
                    torch.maximum(max_similarity, similarity), max_similarity,
                )
                # Multiplying invalid scores by zero is insufficient: zero
                # can win against negative similarities. Exclude them strictly.
                candidates = max_similarity.masked_fill(~valid_mask | selected, torch.inf)
                next_index = candidates.argmin(dim=1)

        centroids = item_vectors.gather(
            1, indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, width),
        )
        return centroids.masked_fill((indices < 0).unsqueeze(-1), 0), indices

    @staticmethod
    def _check_vectors(item_vectors: torch.Tensor, valid_mask: torch.Tensor) -> None:
        if item_vectors.ndim != 3 or valid_mask.shape != item_vectors.shape[:2]:
            raise ValueError("expected item vectors (B,L,D) and valid_mask (B,L)")
        if valid_mask.dtype != torch.bool or valid_mask.device != item_vectors.device:
            raise ValueError("valid_mask must be boolean and on the item-vector device")

    @staticmethod
    def single_assignment_weights(
        item_vectors: torch.Tensor,
        centroids: torch.Tensor,
        valid_mask: torch.Tensor,
        active_heads: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. 7: cluster-axis softmax, retaining only its winning probability.

        No post-mask renormalization is applied. Inactive heads and invalid
        purchases contribute zero. Exact ties choose the lowest head index.
        """
        vectors = item_vectors.masked_fill(~valid_mask.unsqueeze(-1), 0)
        logits = torch.bmm(vectors, centroids.transpose(1, 2))
        logits = logits.masked_fill(~active_heads.unsqueeze(1), -torch.inf)
        # All-empty histories have no active cluster; avoid softmax(-inf,...).
        logits = torch.where(active_heads.any(dim=1)[:, None, None], logits, 0)
        probabilities = F.softmax(logits, dim=-1)
        winner = F.one_hot(logits.argmax(dim=-1), num_classes=centroids.size(1)).bool()
        keep = winner & valid_mask.unsqueeze(-1) & active_heads.unsqueeze(1)
        return probabilities.masked_fill(~keep, 0)

    def cluster(
        self,
        item_vectors: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Route summarized history items and return squashed cluster vectors."""
        self._check_vectors(item_vectors, valid_mask)
        if item_vectors.size(-1) != self.output_dim:
            raise ValueError("summarized item width must equal output_dim")
        centroids, indices = self.initialize_centroids(
            item_vectors, valid_mask, generator=generator,
        )
        if item_vectors.size(1) == 0 or item_vectors.size(0) == 0:
            return centroids
        active_heads = indices >= 0
        vectors = item_vectors.masked_fill(~valid_mask.unsqueeze(-1), 0)
        for _ in range(self.num_iterations):
            weights = self.single_assignment_weights(
                vectors, centroids, valid_mask, active_heads,
            )
            # Replace the assignment each round; do not accumulate logits.
            pooled = torch.bmm(weights.transpose(1, 2), vectors)
            centroids = self.squash(pooled).masked_fill(~active_heads.unsqueeze(-1), 0)
        return centroids

    def forward(
        self,
        history_ids: torch.Tensor,
        history_len: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Left-padded catalog rows and lengths -> (B,K,D) DCM conditions.

        Padding, missing-feature entries and optional invalid-action flags are
        excluded from initialization and routing. Purchases are positive actions
        in the H&M adapter; callers can mask other action types explicitly.
        """
        if history_ids.ndim != 2 or history_len.shape != history_ids.shape[:1]:
            raise ValueError("expected history_ids (B,L) and history_len (B,)")
        if history_ids.device != history_len.device:
            raise ValueError("history IDs and lengths must be on the same device")
        if history_ids.dtype not in (torch.int32, torch.int64) or history_len.dtype not in (torch.int32, torch.int64):
            raise ValueError("history IDs and lengths must be integer tensors")
        length = history_ids.size(1)
        if torch.any((history_len < 0) | (history_len > length)):
            raise ValueError("history_len must be between zero and the history width")
        positions = torch.arange(length, device=history_ids.device)
        valid = positions.unsqueeze(0) >= (length - history_len).unsqueeze(1)
        padding_idx = getattr(self.item_embeddings, "padding_idx", 0)
        if padding_idx is not None:
            valid &= history_ids != padding_idx
        provider_mask = getattr(self.item_embeddings, "valid_mask", None)
        if callable(provider_mask):
            valid &= provider_mask(history_ids)
        if valid_mask is not None:
            if valid_mask.shape != history_ids.shape or valid_mask.dtype != torch.bool or valid_mask.device != history_ids.device:
                raise ValueError("valid_mask must be boolean with the history shape and device")
            valid &= valid_mask
        item_features = self.item_embeddings(history_ids)
        item_vectors = self.item_mlp(item_features).masked_fill(~valid.unsqueeze(-1), 0)
        return self.cluster(item_vectors, valid, generator=generator)


__all__ = ["DCMEncoder"]
