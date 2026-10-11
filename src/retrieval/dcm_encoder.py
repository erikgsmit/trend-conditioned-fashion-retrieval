import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Differentiable Clustering Module (DCM) for Trend Conditioned Fashion Retrieval.

This module implements the implicit user interest stream, converting left-padded 
purchase history sequences into K latent, unconditioned user interest vectors 
representing distinct style preferences
"""

class DCMEncoder(nn.Module):
    """_summary_
    Differentiable Clustering Module (DCM) User Interest Encoder

    Extracts K unconditioned latent user interest vectors from a user's chronological 
    purchase history ('history_article_ids') using soft-assignment attention over
    learnable clusters anchors in embedding space.

    Attributes:
        item_embeddings (nn.Embedding): Embedding lookup-layer catalog items/article IDs.
        num_interests (int): Number of latent user interest clusters heads (K).
        embed_dim (int): dimension of item embedding space.
        output_dim (int): dimension of output joint retrieval space (D).
        latent_clusters (nn.Parameter): Learnable clusters anchors in embedding space 
        of shape '(num_interests, embed_dim)'.
        proj (nn.Linear): Linear projection mapping pooled cluster embeddings to 'output_dim'.
    """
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
        """
        Forward pass transforming purchase sequences into K-latent user interest vectors.

        Computes cosine similarity between purchase sequence item embeddings and K learnable 
        latent cluster anchors, applied left-padded sequence masking, pools items using 
        softmax attention weights, and projects the resulting vectors to unit-normalized
        retrieval representations.

        Args:
            history_ids (torch.Tensor): Integer tensor of shape '(batch_size, max_len)'
            containing left-padded past purchase article IDs.
            history_len (torch.Tensor): 1D integer tensor of shape '(batch_size)', specifying
            the actual number of valid (non-padding) past purchases per user.

        Returns:
            torch.Tensor: L2-normalized user interest representation tensor of shape 
            '(batch_size, num_interests, output_dim)' where each vector has 
            unit L2 norm (||u_i^(k)||_2 = 1.0). For zero-history users '(history_len == 0)'
            returns zero-filled tensor of shape '(num_interests, output_dim)' safely.
        """
        batch_size, max_len = history_ids.shape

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
        sim_masked = sim.masked_fill(~mask_expanded, -1e4)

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

        norms = torch.norm(user_interests, p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        user_interests_normalized = user_interests / norms
        
        return user_interests_normalized * has_history



    