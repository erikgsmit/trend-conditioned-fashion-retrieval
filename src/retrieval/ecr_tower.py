import torch 
import torch.nn as nn
import torch.nn.functional as F

def extract_max_sim_queries(
        query_vectors : torch.Tensor, target_item_embeds : torch.Tensor
) -> torch.Tensor:

    """Extracts the best-matching query vector out of K heads per user instance.

    Uses argmax routing: k* = argmax_k <q_{u,t}^k, V_v> to select the single 
    query vector that best aligns with the positive target item embedding before
    passing it into the InfoNCE loss function. 

    Args:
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

class ExtendedConditionRetrieval(nn.Module):
    def __init__(
            self,
            dcm_encoder = nn.Module,
            trend_embed_layer = nn.Embedding,
            output_dim: int = 64,
    ):
        super().__init__()
        self.dcm_encoder = dcm_encoder,
        self.trend_embeddings = trend_embed_layer,
        self.output_dim = output_dim,

        self.trend_proj = nn.Linear(
            trend_embed_layer.embedding_dim, output_dim
        )
        self.fusion_mlp == nn.Sequential(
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

        """Forward pass projecting history sequences and trend IDs into K query vectors.

        Args:
            history_ids (torch.Tensor): Shape (batch_size, max_history_len)
            history_len (torch.Tensor): Shape (batch_size,)
            trend_ids (torch.Tensor): Shape (batch_size,) containing target trend ids 

        Returns:
            torch.Tensor: Shape (batch_size, K, output_dim) containing K L2-normalized 
            trend-conditioned query-vectors Q_{u,t}. Cold start  users yields clean 0s.
        """

        batch_size = history_ids.size(0)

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

        has_history = (history_len > 0).unsqueeze(1).unsqueeze(2).float()
        norms = torch.norm(fused_queries, p=2, dim=-1, keepdim=True).clamp(
            min=1e-12
        )
        normalized_queries = fused_queries / norms

        return normalized_queries * has_history
        
    