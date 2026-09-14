import numpy as np
import pandas as pd
import torch

from src.data import PAD_IDX, Catalog, Vocab
from src.model import FieldEmbedding, gather_item_features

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
        assert torch.equal(codes, torch.from_numpy(catalog.features[col][rows.numpy()]).long())

    out = embed(features)
    assert out.shape == (len(rows), len(catalog.feature_vocabs), FIELD_DIM)
