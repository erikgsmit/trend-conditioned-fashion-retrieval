"""Exact catalog scoring for single- and multi-vector retrieval queries.

Catalog vectors must contain real articles only, in catalog-row order:
vector j represents catalog row j + 1, as returned by encode_catalog().
"""

from collections.abc import Iterator

import torch

DEFAULT_CATALOG_CHUNK_SIZE = 4096


def _check_vectors(queries: torch.Tensor, items: torch.Tensor) -> None:
    if queries.ndim not in (2, 3) or items.ndim != 2:
        raise ValueError("expected queries (B, D) or (B, K, D) and items (N, D)")
    if queries.shape[-1] != items.shape[-1]:
        raise ValueError("query and item retrieval dimensions must match")
    if queries.ndim == 3 and queries.size(1) == 0:
        raise ValueError("multi-vector queries must have at least one head")


def score_items(queries: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
    """Return (B, N) dot products, maximized over heads for (B, K, D) queries.

    Reduce one head at a time to avoid allocating a (B, K, N) score tensor.
    Inputs are already normalized by their towers; no target items are used
    to select a single head for inference.
    """
    _check_vectors(queries, items)
    if queries.ndim == 2:
        return queries @ items.T
    scores = queries[:, 0] @ items.T
    for head in range(1, queries.size(1)):
        scores = torch.maximum(scores, queries[:, head] @ items.T)
    return scores


def score_pairs(queries: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
    """Score aligned query/item pairs, returning (B,) instead of (B, B).

    Used to locate known answers within evaluation rankings. It applies the
    same max-over-heads rule as score_items(), independently for each item.
    """
    _check_vectors(queries, items)
    if len(queries) != len(items):
        raise ValueError("aligned queries and items must have the same batch size")
    if queries.ndim == 2:
        return (queries * items).sum(dim=-1)
    return (queries * items.unsqueeze(1)).sum(dim=-1).amax(dim=1)


def iter_catalog_scores(
    queries: torch.Tensor,
    items: torch.Tensor,
    chunk_size: int = DEFAULT_CATALOG_CHUNK_SIZE,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (zero-based vector offset, scores) for bounded catalog chunks."""
    _check_vectors(queries, items)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if len(items) == 0:
        raise ValueError("catalog must contain at least one real article")
    for start in range(0, len(items), chunk_size):
        yield start, score_items(queries, items[start : start + chunk_size])


def merge_topk(
    best: tuple[torch.Tensor, torch.Tensor] | None,
    scores: torch.Tensor,
    first_row: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge a catalog chunk into (top scores, catalog rows).

    Chunks must arrive in increasing catalog-row order, without overlaps.
    Exact score ties are resolved by lower catalog row, independent of chunk
    size. Keeping one entry per catalog row makes the final list unique.
    """
    if k < 1:
        raise ValueError("k must be positive")
    rows = torch.arange(
        first_row, first_row + scores.size(1), device=scores.device
    ).expand(scores.size(0), -1)
    if best is not None:
        scores = torch.cat((best[0], scores), dim=1)
        rows = torch.cat((best[1], rows), dim=1)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return scores.gather(1, order), rows.gather(1, order)


@torch.no_grad()
def topk_catalog(
    queries: torch.Tensor,
    items: torch.Tensor,
    k: int = 1000,
    chunk_size: int = DEFAULT_CATALOG_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top scores and catalog rows for each query, without target labels.

    Scores are computed in catalog chunks, retaining only the best k entries
    between chunks. If k exceeds the number of articles, return all articles.
    Item vectors exclude padding; returned catalog rows therefore start at 1.
    Call once per query batch to bound memory in both dimensions.
    """
    best = None
    for start, scores in iter_catalog_scores(queries, items, chunk_size):
        best = merge_topk(best, scores, start + 1, k)
    return best
