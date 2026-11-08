"""
Tests for model selection, loss and checkpoints in src/train.py.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.data import NO_TREND, Catalog, Vocab
from src.fc_model import FeatureCrossingConfig
from src.model import CRModel
from src.retrieval.ecr_model import ExtendedCRModel
from src.retrieval.ecr_tower import ExtendedCRConfig
from src.train import TrainConfig, build_model, load_checkpoint, save_checkpoint, ssm_loss


def _catalog() -> Catalog:
    article_ids = np.array(["", "001", "002", "003", "004"])
    return Catalog(
        article_ids=article_ids,
        article_id_to_row={aid: i for i, aid in enumerate(article_ids) if i > 0},
        features={"group": np.array([0, 1, 2, 1, 2], dtype=np.int32)},
        feature_vocabs={"group": Vocab.from_idx_to_value(["<PAD>", "tops", "bottoms"])},
        condition=np.array([0, 1, 2, 1, 2], dtype=np.int32),
        condition_vocab=Vocab.from_idx_to_value(["<PAD>", NO_TREND, "TRD_001"]),
    )


def _model_configs():
    item_cfg = FeatureCrossingConfig(
        field_dim=4,
        num_heads=2,
        transformer_layers=1,
        mlp_hidden_dim=8,
        masknet_blocks=1,
        masknet_hidden_dim=4,
        output_dim=4,
    )
    query_cfg = ExtendedCRConfig(
        num_interests=2, history_embed_dim=4, trend_embed_dim=4
    )
    return item_cfg, query_cfg


def _checkpoint(tmp_path, model_type="extended_cr"):
    catalog = _catalog()
    item_cfg, query_cfg = _model_configs()
    cfg = TrainConfig(
        model_type=model_type,
        model_config=str(tmp_path / "missing_item.yaml"),
        extended_model_config=str(tmp_path / "missing_query.yaml"),
    )
    model = build_model(catalog, cfg, item_cfg, query_cfg).eval()
    path = tmp_path / "model.pt"
    save_checkpoint(
        path, model, cfg, item_cfg, torch.zeros(len(catalog.article_ids)),
        "test_run", 0, 0.0,
        extended_cfg=query_cfg if model_type == "extended_cr" else None,
    )
    return catalog, model, path


def test_build_model_selects_baseline_and_extended():
    catalog = _catalog()
    item_cfg, query_cfg = _model_configs()

    for model_type, expected in [("cr", CRModel), ("extended_cr", ExtendedCRModel)]:
        cfg = TrainConfig(model_type=model_type)
        model = build_model(catalog, cfg, item_cfg, query_cfg)
        assert isinstance(model, expected)


def test_multi_vector_loss():
    queries = torch.tensor([
        [[0.0, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 1.0]],
    ], requires_grad=True)
    items = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    targets = torch.tensor([1, 2, 1])
    log_prob = torch.tensor([0.0, -0.1, -1.5])
    tau = 0.3

    # Heads 1, 1 and 0 match their positives. Mask duplicate articles
    # off the diagonal and apply the article's logQ correction.
    expected_logits = torch.tensor([
        [1 / tau + 0.1, 1.5, -float("inf")],
        [0.1, 1 / tau + 1.5, 0.1],
        [-float("inf"), 1.5, 1 / tau + 0.1],
    ])
    expected = F.cross_entropy(expected_logits, torch.arange(3))

    loss = ssm_loss(queries, items, targets, log_prob, tau)
    loss.backward()

    assert torch.allclose(loss, expected, atol=1e-6)
    assert queries.grad is not None
    assert torch.isfinite(queries.grad).all()
    assert torch.all(queries.grad[[0, 1, 2], [0, 0, 1]] == 0)
    assert torch.all(queries.grad[[0, 1, 2], [1, 1, 0]].norm(dim=-1) > 0)


def test_extended_checkpoint_round_trip(tmp_path):
    catalog, model, path = _checkpoint(tmp_path)
    history = torch.tensor([[0, 1, 2], [0, 0, 3]])
    history_len = torch.tensor([2, 1])
    conditions = torch.tensor([2, 2])
    rows = torch.tensor([3, 4])

    # Reload must use the saved architecture, since the YAML paths do not exist.
    restored = load_checkpoint(path, catalog)

    assert isinstance(restored, ExtendedCRModel)
    assert not restored.training
    assert torch.allclose(
        restored.encode_queries(history, history_len, conditions),
        model.encode_queries(history, history_len, conditions),
        atol=1e-6,
    )
    assert torch.allclose(restored.encode_items(rows), model.encode_items(rows), atol=1e-6)


def test_older_baseline_checkpoint(tmp_path):
    catalog, model, path = _checkpoint(tmp_path, "cr")
    checkpoint = torch.load(path, weights_only=True)

    # Older baseline checkpoints have no model selector or query architecture.
    del checkpoint["config"]["model_type"]
    del checkpoint["config"]["extended_model_config"]
    del checkpoint["extended_cr"]
    torch.save(checkpoint, path)

    restored = load_checkpoint(path, catalog)

    assert isinstance(restored, CRModel)
    assert not restored.training
    for name, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], value)
