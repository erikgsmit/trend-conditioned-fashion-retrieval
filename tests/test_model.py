import numpy as np
import pandas as pd
import torch

from src.data import CONDITION_COL, PAD_IDX, Catalog, Vocab
from src.model import (
    FieldEmbedding,
    build_condition_embedding,
    gather_item_features,
    pool_history,
)

FIELD_DIM = 8


def _synthetic_feature_vocabs() -> dict[str, Vocab]:
    return {
        "colour": Vocab.build(pd.Series(["red", "blue", "green", "red"])),
        "group": Vocab.build(pd.Series(["tops", "bottoms", "tops"])),
    }


def _synthetic_catalog() -> Catalog:
    feature_vocabs = _synthetic_feature_vocabs()
    colour_vals = pd.Series(["red", "blue", "green", "red", "blue"])
    group_vals = pd.Series(["tops", "tops", "bottoms", "bottoms", "tops"])
    features = {
        "colour": feature_vocabs["colour"].encode(colour_vals),
        "group": feature_vocabs["group"].encode(group_vals),
    }
    condition_vocab = feature_vocabs["group"]
    article_ids = np.array([101, 102, 103, 104, 105])
    return Catalog(
        article_ids=article_ids,
        article_id_to_row={int(a): i for i, a in enumerate(article_ids)},
        features=features,
        feature_vocabs=feature_vocabs,
        condition=features["group"],
        condition_vocab=condition_vocab,
    )


def test_output_shape():
    feature_vocabs = _synthetic_feature_vocabs()
    embed = FieldEmbedding(feature_vocabs, FIELD_DIM)
    batch = {
        "colour": torch.tensor([1, 2, 3]),
        "group": torch.tensor([1, 2, 1]),
    }
    out = embed(batch)
    assert out.shape == (3, len(feature_vocabs), FIELD_DIM)


def test_padding_idx_is_zero():
    feature_vocabs = _synthetic_feature_vocabs()
    embed = FieldEmbedding(feature_vocabs, FIELD_DIM)
    batch = {
        "colour": torch.tensor([PAD_IDX]),
        "group": torch.tensor([PAD_IDX]),
    }
    out = embed(batch)
    assert torch.equal(out, torch.zeros_like(out))


def test_gradients_flow_to_non_pad_rows():
    feature_vocabs = _synthetic_feature_vocabs()
    embed = FieldEmbedding(feature_vocabs, FIELD_DIM)
    batch = {
        "colour": torch.tensor([1, 2]),
        "group": torch.tensor([1, 2]),
    }
    out = embed(batch)
    out.sum().backward()

    for col, codes in batch.items():
        grad = embed.embeddings[col].weight.grad
        assert grad is not None
        for code in codes.tolist():
            assert torch.any(grad[code] != 0)
        assert torch.all(grad[PAD_IDX] == 0)


def test_gather_item_features_roundtrip():
    catalog = _synthetic_catalog()
    embed = FieldEmbedding(catalog.feature_vocabs, FIELD_DIM)

    rows = torch.tensor([0, 2, 4])
    features = gather_item_features(catalog, rows)

    assert set(features.keys()) == set(catalog.features.keys())
    for col, codes in features.items():
        assert torch.equal(
            codes, torch.from_numpy(catalog.features[col][rows.numpy()]).long()
        )

    out = embed(features)
    assert out.shape == (len(rows), len(catalog.feature_vocabs), FIELD_DIM)


def test_condition_embedding_output_shape():
    catalog = _synthetic_catalog()
    condition_embed = build_condition_embedding(catalog.condition_vocab, FIELD_DIM)

    batch = {CONDITION_COL: torch.tensor([1, 2, 1])}
    out = condition_embed(batch)
    assert out.shape == (3, 1, FIELD_DIM)


def test_condition_embedding_distinguishes_codes():
    catalog = _synthetic_catalog()
    condition_embed = build_condition_embedding(catalog.condition_vocab, FIELD_DIM)

    out = condition_embed({CONDITION_COL: torch.tensor([1, 2])})
    # Different condition codes must get different vectors -- this is the
    # property Conditional Retrieval depends on at the phi(u, c) level.
    assert not torch.equal(out[0], out[1])

    same = condition_embed({CONDITION_COL: torch.tensor([1, 1])})
    assert torch.equal(same[0], same[1])


def test_condition_embedding_is_a_separate_table_from_item_features():
    catalog = _synthetic_catalog()
    item_embed = FieldEmbedding(catalog.feature_vocabs, FIELD_DIM)
    condition_embed = build_condition_embedding(catalog.condition_vocab, FIELD_DIM)

    # condition_vocab and feature_vocabs["group"] hold the same values in
    # this synthetic catalog, but must not be the same nn.Embedding --
    # updating one must not affect the other.
    assert (
        condition_embed.embeddings[CONDITION_COL] is not item_embed.embeddings["group"]
    )


def test_pool_history_masks_padding_and_averages():
    max_len = 4
    embed_dim = 3
    item_embeddings = torch.zeros(3, max_len, embed_dim)

    # user 0: history_len=2 -- real values in the last 2 (left-padded)
    # slots, garbage in the first 2 that must be ignored.
    item_embeddings[0, 0] = torch.tensor([100.0, 100.0, 100.0])
    item_embeddings[0, 1] = torch.tensor([-100.0, -100.0, -100.0])
    item_embeddings[0, 2] = torch.tensor([1.0, 1.0, 1.0])
    item_embeddings[0, 3] = torch.tensor([3.0, 3.0, 3.0])

    # user 1: history_len=0 -- every slot is garbage, none of it real.
    item_embeddings[1] = torch.full((max_len, embed_dim), 999.0)

    # user 2: history_len=4 (full history) -- plain mean over all slots.
    item_embeddings[2] = torch.tensor(
        [[1.0] * embed_dim, [2.0] * embed_dim, [3.0] * embed_dim, [4.0] * embed_dim]
    )

    history_len = torch.tensor([2, 0, 4])
    out = pool_history(item_embeddings, history_len)

    assert torch.allclose(out[0], torch.tensor([2.0, 2.0, 2.0]))
    assert torch.allclose(out[1], torch.zeros(embed_dim))
    assert torch.allclose(out[2], torch.tensor([2.5, 2.5, 2.5]))


def test_pool_history_output_shape():
    item_embeddings = torch.randn(5, 10, FIELD_DIM)
    history_len = torch.tensor([0, 3, 10, 7, 1])
    out = pool_history(item_embeddings, history_len)
    assert out.shape == (5, FIELD_DIM)


def test_pool_history_gradients_skip_padding():
    item_embeddings = torch.randn(2, 4, FIELD_DIM, requires_grad=True)
    history_len = torch.tensor([2, 0])
    out = pool_history(item_embeddings, history_len)
    out.sum().backward()

    grad = item_embeddings.grad
    # user 0: only the last 2 (real, left-padded) slots should get gradient.
    assert torch.all(grad[0, :2] == 0)
    assert torch.any(grad[0, 2:] != 0)
    # user 1: history_len=0 -> no real slots -> zero gradient everywhere.
    assert torch.all(grad[1] == 0)
