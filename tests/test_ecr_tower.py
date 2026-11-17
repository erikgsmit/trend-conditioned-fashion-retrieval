from copy import deepcopy

import pytest
import torch
import torch.nn as nn 
from src.retrieval.ecr_tower import (
    ExtendedCR,
    extract_max_sim_queries,
)
from src.retrieval.dcm_encoder import DCMEncoder

@pytest.fixture
def tower_setup():
    item_vocab_size = 100
    trend_vocab_size = 10
    embded_dim = 16
    output_dim = 32
    num_interests = 4

    item_embed_layer = nn.Embedding(item_vocab_size, embded_dim, padding_idx=0)
    trend_embed_layer = nn.Embedding(trend_vocab_size, embded_dim)

    dcm_encoder = DCMEncoder(
        item_embed_layer, 
        num_interests=num_interests, 
        output_dim=output_dim
    )
    tower = ExtendedCR(
        dcm_encoder=dcm_encoder,
        trend_embed_layer=trend_embed_layer,
        output_dim=output_dim
    )
    return {
        "tower": tower, 
        "num_interests": num_interests,
        "output_dim": output_dim, 
        "item_vocab_size": item_embed_layer,
        "trend_vocab_size": trend_embed_layer
    }

def test_tower_forward_shape_and_normalization(tower_setup):
    """Verifies output shape (batch_size, K, output_dim) and L2 unit norm."""
    tower = tower_setup["tower"]
    num_interests = tower_setup["num_interests"]
    output_dim = tower_setup["output_dim"]

    batch_size = 3
    max_history = 3

    history_ids = torch.tensor([
        [0, 0, 10, 20, 30, 40, 50, 60],
        [0, 0, 0, 0, 15, 25, 35, 45],
        [0, 0, 0, 0, 0, 0, 0, 5],
    ], dtype=torch.long)

    history_len = torch.tensor([6, 4, 1], dtype=torch.long)
    trend_ids = torch.tensor([1, 2, 3], dtype=torch.long)

    queries = tower(history_ids, history_len, trend_ids)

    assert queries.shape == (batch_size, num_interests, output_dim)

    norms = torch.norm(queries, p=2, dim=-1)
    expected_norms = torch.ones((batch_size, num_interests))
    assert torch.allclose(norms, expected_norms, atol=1e-5)

def test_tower_zero_history_uses_trend_only_query(tower_setup):
    """Empty histories keep a trainable trend signal in every head."""
    tower = tower_setup["tower"]
    num_interests = tower_setup["num_interests"]
    output_dim = tower_setup["output_dim"]

    history_ids = torch.tensor([
        [0, 0, 10, 20, 30, 40],
        [0, 0, 0, 0, 0, 0],
        [0, 5, 15, 25, 35, 45],
    ])
    history_len = torch.tensor([4,0,5])
    trend_ids = torch.tensor([1,1,2])

    queries =  tower(history_ids, history_len, trend_ids)

    assert torch.isfinite(queries).all()
    cold_queries = queries[1]
    assert cold_queries.shape == (num_interests, output_dim)
    assert torch.allclose(cold_queries.norm(dim=-1), torch.ones(num_interests), atol=1e-5)
    assert torch.allclose(cold_queries, cold_queries[:1].expand_as(cold_queries))

    # Ignore all history positions when history_len is zero, even if IDs are
    # present, and change the query when the requested trend changes.
    empty_len = torch.zeros(1, dtype=torch.long)
    ignored_history = torch.full_like(history_ids[1:2], 9)
    same_trend = tower(ignored_history, empty_len, torch.tensor([1]))
    other_trend = tower(ignored_history, empty_len, torch.tensor([2]))
    assert torch.allclose(same_trend[0], cold_queries, atol=1e-5)
    assert not torch.allclose(other_trend[0], cold_queries)


def test_tower_rejects_incompatible_dcm_dimension(tower_setup):
    tower = tower_setup["tower"]
    with pytest.raises(ValueError, match="same output_dim"):
        ExtendedCR(
            tower.dcm_encoder, tower.trend_embeddings, output_dim=7
        )


def test_short_history_repeats_active_queries_without_changing_scores(tower_setup):
    tower = tower_setup["tower"].eval()
    single = deepcopy(tower)
    single.dcm_encoder.num_interests = 1
    history = torch.tensor([[0, 0, 5]])
    lengths = torch.tensor([1])
    trends = torch.tensor([1])
    queries = tower(history, lengths, trends)
    single_query = single(history, lengths, trends)
    torch.testing.assert_close(queries, single_query.expand_as(queries))
    candidates = torch.randn(10, tower.output_dim)
    torch.testing.assert_close(
        (queries @ candidates.T).amax(dim=1),
        (single_query @ candidates.T).squeeze(1),
    )


def test_extract_max_sim_queries_argmax_routing():
    """Verifies Max-Sim argmax query selection logic."""
    batch_size = 2
    num_interests = 4
    output_dim = 4

    query_vectors = torch.zeros((batch_size, num_interests, output_dim))

    # User 0: Head 0=[1,0,0,0], Head 1=[0,1,0,0], Head 2=[0,0,1,0]
    query_vectors[0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    query_vectors[0, 1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    query_vectors[0, 2] = torch.tensor([0.0, 0.0, 1.0, 0.0])

    # User 1: Head 0=[0,0,0,1], Head 1=[0,0,1,0], Head 2=[1,0,0,0]
    query_vectors[1, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    query_vectors[1, 1] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    query_vectors[1, 2] = torch.tensor([1.0, 0.0, 0.0, 0.0])

    target_embeds = torch.tensor([
        [0.1, 0.9, 0.0, 0.0],  # User 0 target
        [0.0, 0.0, 0.2, 0.8],  # User 1 target
    ])

    best_queries = extract_max_sim_queries(query_vectors, target_embeds)

    assert best_queries.shape == (batch_size, output_dim)

    assert torch.allclose(best_queries[0], query_vectors[0, 1])

    assert torch.allclose(best_queries[1], query_vectors[1, 0])

