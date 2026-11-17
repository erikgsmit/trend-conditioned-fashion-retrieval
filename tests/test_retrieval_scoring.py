"""Tests for single- and multi-vector catalog scoring."""

import pytest
import torch
from src.retrieval.scoring import score_items, score_pairs, topk_catalog


@pytest.fixture
def vectors():
    queries = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],
        [[-1.0, 0.0], [0.0, -1.0]],
    ])
    items = torch.tensor([
        [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.6, 0.8],
    ])
    return queries, items


def test_candidates_use_their_best_head(vectors):
    """Different articles can match different interest heads."""
    queries, items = vectors
    expected = torch.tensor([
        [1.0, 1.0, 0.0, 0.0, 0.8],
        [0.0, 0.0, 1.0, 1.0, -0.6],
    ])
    assert torch.allclose(score_items(queries, items), expected)


def test_single_head_matches_single_vector(vectors):
    queries, items = vectors
    flat = queries[:, 0]
    expected = flat @ items.T
    assert torch.allclose(score_items(flat, items), expected)
    assert torch.allclose(score_items(flat.unsqueeze(1), items), expected)


def test_chunked_topk_matches_full_catalog(vectors):
    queries, items = vectors
    scores, rows = topk_catalog(queries, items, k=3, chunk_size=2)
    full_scores = (queries @ items.T).amax(dim=1)
    expected = torch.tensor([[1.0, 1.0, 0.8], [1.0, 1.0, 0.0]])
    assert torch.allclose(scores, expected)
    assert torch.allclose(scores, full_scores.topk(3, dim=1).values)
    assert rows.tolist() == [[1, 2, 5], [3, 4, 1]]


def test_topk_handles_large_k_and_ties(vectors):
    queries, items = vectors
    for chunk_size in (1, 3, 10):
        _, rows = topk_catalog(queries, items, k=1000, chunk_size=chunk_size)
        # Every real article appears once. Exact ties use the lower row first.
        assert rows.tolist() == [[1, 2, 5, 3, 4], [3, 4, 1, 2, 5]]


def test_aligned_answer_scores(vectors):
    queries, items = vectors
    answers = items[[0, 2]]
    assert torch.allclose(score_pairs(queries, answers), torch.ones(2))
    assert torch.allclose(score_pairs(queries[:, 0], answers), torch.ones(2))


def test_empty_catalog_is_rejected():
    with pytest.raises(ValueError, match="at least one real article"):
        topk_catalog(torch.ones(1, 2), torch.empty(0, 2))
