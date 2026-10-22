import numpy as np
import torch

from src.data import Catalog, Vocab, ITEM_FEATURE_COLS
from src.fc_model import FeatureCrossingConfig
from src.model import ItemTower
from src.model import ItemTower, UserTower
from src.model import CRModel

def fake_catalog(n_articles=100, n_values=20):
    """A small stand-in for the real catalog, so the towers can be tested
    without the Kaggle data."""
    rng = np.random.default_rng(0)
    vocabs = {
        c: Vocab.from_idx_to_value(["<PAD>"] + [f"{c}_{i}" for i in range(n_values)])
        for c in ITEM_FEATURE_COLS
    }
    return Catalog(
        article_ids=np.arange(n_articles),
        article_id_to_row={i: i for i in range(n_articles)},
        features={c: rng.integers(1, n_values + 1, n_articles).astype("int32")
                  for c in ITEM_FEATURE_COLS},
        feature_vocabs=vocabs,
        condition=rng.integers(1, 11, n_articles).astype("int32"),
        condition_vocab=Vocab.from_idx_to_value(
            ["<PAD>"] + [f"trend_{i}" for i in range(10)]
        ),
    )


def test_item_tower_shape_and_norm():
    catalog = fake_catalog()
    cfg = FeatureCrossingConfig.from_yaml("configs/model.yaml")
    tower = ItemTower(catalog, cfg)

    v = tower(torch.tensor([0, 1, 2]))

    assert v.shape == (3, cfg.output_dim)
    assert torch.allclose(v.norm(dim=-1), torch.ones(3), atol=1e-5)
    
def _towers(**flags):
    catalog = fake_catalog()
    cfg = FeatureCrossingConfig.from_yaml("configs/model.yaml")
    item = ItemTower(catalog, cfg)
    return cfg, item, UserTower(item, cfg, **flags)


def _batch(b=4, length=50, real=3):
    history = torch.zeros(b, length, dtype=torch.long)
    history[:, -real:] = torch.arange(1, real + 1)
    return history, torch.full((b,), real), torch.ones(b, dtype=torch.long)


def test_user_tower_shape_and_norm():
    cfg, _, user = _towers()
    q = user(*_batch())
    assert q.shape == (4, cfg.output_dim)
    assert torch.allclose(q.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_user_tower_variants():
    """user_only and trend_only must produce the same-shaped vectors."""
    for flags in [{"use_condition": False}, {"use_history": False}]:
        cfg, _, user = _towers(**flags)
        q = user(*_batch())
        assert q.shape == (4, cfg.output_dim)
        
def test_user_tower_shares_embedding_with_item_tower():
    _, item, user = _towers()
    assert user.embedding is item.embedding


def test_condition_changes_the_query():
    """The whole point of CR: a different trend must move the vector."""
    _, _, user = _towers()
    history, history_len, _ = _batch()
    a = user(history, history_len, torch.ones(4, dtype=torch.long))
    b = user(history, history_len, torch.full((4,), 5))
    assert not torch.allclose(a, b)
    
def test_crmodel_returns_comparable_vectors():
    catalog = fake_catalog()
    cfg = FeatureCrossingConfig.from_yaml("configs/model.yaml")
    model = CRModel(catalog, cfg)
    history, history_len, condition = _batch()

    e = model.encode_items(torch.tensor([0, 1, 2, 3]))
    q = model.encode_queries(history, history_len, condition)

    assert e.shape == (4, cfg.output_dim)
    assert q.shape == (4, cfg.output_dim)
    assert torch.allclose(e.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(q.norm(dim=-1), torch.ones(4), atol=1e-5)

    scores = q @ e.T
    assert scores.shape == (4, 4)
    assert scores.min() >= -1.001 and scores.max() <= 1.001
    
def test_crmodel_every_parameter_gets_a_gradient():
    """Catches a layer that was built and stored but never used in forward."""
    catalog = fake_catalog()
    cfg = FeatureCrossingConfig.from_yaml("configs/model.yaml")
    model = CRModel(catalog, cfg)
    history, history_len, condition = _batch()

    q = model.encode_queries(history, history_len, condition)
    e = model.encode_items(torch.tensor([0, 1, 2, 3]))
    (q @ e.T).sum().backward()

    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient reached: {missing}"