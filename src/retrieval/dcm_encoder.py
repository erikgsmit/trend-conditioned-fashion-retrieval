import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model import pool_history

class DCMEncoder(nn.Module):
    def __init__(
            self, 
            item_embed_layer: nn.Embedding,
            num_interests: int = 4,
            output_dim: int = 64,
    ):
        super().__init__()
        self.item_embeddings = item_embed_layer
        self.num_interests = num_interests
        self.embded_dim = item_embed_layer.embedding_dim
        self.output_dim = output_dim

        #learnable K latent cluster centers in embedding space
        self.latent_clusters = nn.Parameter(
            torch.randn(num_interests, self.embded_dim)
        )
        nn.init.xavier_uniform_(self.latent_clusters)

        #linear projection head mapping pooled interets into joint space D
        self.proj = nn.Linear(self.embded_dim, output_dim)

    def forward(self, history_ids: torch.Tensor, history_len: torch.Tensor) -> torch.Tensor:
        batch_size, max_len = history_ids

        #step 1: embed historial items (batch_size, max_len, embed_dim)
        seq_embeds = self.item_embeddings(history_ids)

        #step 2: Compute soft-assignment (attention) between past items and K clusters
        #normalize clusters and sequence embeddings for stable cosine similarity
        norm_seq = F.normalize(seq_embeds, p=2, dim=-1)
        norm_clusters = F.normalize(self.latent_clusters, p=2, dim=-1)

        #sim: (batch_size, max_len, K)
        sim = torch.matmul(norm_seq, norm_clusters.T)

        #create left-padded positional mask
        seq_idx = torch.arange(max_len, device=history_ids.device).unsqueeze(0)
        start_idx = max_len - history_len.unsqueeze(1)
        mask = seq_idx >= start_idx  # Shape: (batch_size, max_len)

        #mask padding slots with large negative values for softmax assignment
        mask_expanded = mask.unsqueeze(-1)  # (batch_size, max_len, 1)
        sim_masked = sim.masked_fill(~mask_expanded, -1e9)

        #softmax over sequence dimension -> (batch_size, max_len, K)
        attn_weights = F.softmax(sim_masked, dim=1)

        #step 3: pool history according to cluster assignment weights
        #(batch_size, K, embed_dim)
        cluster_pooled = torch.bmm(attn_weights.transpose(1, 2), seq_embeds)

        #step 4: handle zero-history users (history_len == 0) safely
        has_history = (history_len > 0).unsqueeze(1).unsqueeze(2).float()
        cluster_pooled = cluster_pooled * has_history

        #step 5: project to output retrieval dimension and L2-normalize
        #(batch_size, K, output_dim)
        user_interests = self.proj(cluster_pooled)
        return F.normalize(user_interests, p=2, dim=-1)



    