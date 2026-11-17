"""
Tests for model selection, loss and checkpoints in src/train.py.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from src.data import NO_TREND, Catalog, Sequences, Vocab, compute_history_ends
from src.fc_model import FeatureCrossingConfig
from src.model import CRModel
from src.retrieval.ecr_model import ExtendedCRModel
from src.retrieval.ecr_tower import ExtendedCRConfig
from src.retrieval.dcm_encoder import DCMEncoder
from src.retrieval.scoring import topk_catalog
import src.train as training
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
    assert isinstance(restored.user_tower.dcm_encoder, DCMEncoder)


@pytest.mark.parametrize("encoder_type", [None, "old_anchor"])
def test_old_extended_checkpoint_requires_old_code(tmp_path, encoder_type):
    catalog, _, path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=True)
    if encoder_type is None:
        del checkpoint["extended_cr"]["dcm_type"]
    else:
        checkpoint["extended_cr"]["dcm_type"] = encoder_type
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Old DCM checkpoint.*Git commit"):
        load_checkpoint(path, catalog)


def test_extended_checkpoint_records_code_revision(tmp_path, monkeypatch):
    source = {"source_revision": "a" * 40, "source_dirty": True}
    monkeypatch.setattr(training, "_checkpoint_source", lambda: source)
    _, _, path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["extended_cr"]["dcm_type"] == "paper"
    for name, value in source.items():
        assert checkpoint[name] == value


def test_source_metadata_is_explicit_when_git_is_unavailable(monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(training.subprocess, "run", missing_git)
    assert training._checkpoint_source() == {
        "source_revision": None, "source_dirty": None,
    }


def test_new_dcm_training_smoke(tmp_path, monkeypatch):
    catalog = _catalog()
    item_cfg, query_cfg = _model_configs()
    customer = np.repeat(np.arange(3, dtype=np.int32), 5)
    days = np.tile(np.arange(1, 6, dtype=np.int32), 3)
    split = np.tile(np.array([0, 0, 0, 1, 2], dtype=np.int8), 3)
    rows = np.resize(np.array([1, 2, 3, 4], dtype=np.int32), len(customer))
    starts, ends = compute_history_ends(customer, days, split)
    sequences = Sequences(
        rows=rows, condition=catalog.condition[rows], split=split,
        customer=customer, customer_start=starts, history_end=ends,
    )
    item_path = tmp_path / "item.yaml"
    query_path = tmp_path / "query.yaml"
    item_path.write_text(yaml.safe_dump({"feature_crossing": item_cfg.to_dict()}))
    query_path.write_text(yaml.safe_dump({"extended_cr": query_cfg.to_dict()}))
    cfg = TrainConfig(
        model_type="extended_cr", model_config=str(item_path),
        extended_model_config=str(query_path), batch_size=2, epochs=1,
        max_steps=3, log_every=1, val_every_steps=2, val_sample=100,
        val_k=2, upload_to_bucket=False, out_dir=str(tmp_path),
    )
    old_path = tmp_path / "extended_cr.pt"
    old_path.write_bytes(b"existing old checkpoint")
    monkeypatch.setattr(training, "load_cached", lambda _: (catalog, sequences))
    monkeypatch.setattr(training.GCPConfig, "from_yaml", lambda: None)
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))

    training.set_seed(cfg.seed)
    initial = build_model(catalog, cfg, item_cfg, query_cfg)
    initial_weights = initial.item_tower.crossing.out_proj.weight.detach().clone()
    training.train(cfg, "smoke_ecr_paper_dcm")

    path = tmp_path / "smoke_ecr_paper_dcm.pt"
    restored = load_checkpoint(path, catalog)
    assert old_path.read_bytes() == b"existing old checkpoint"
    assert not torch.equal(restored.item_tower.crossing.out_proj.weight, initial_weights)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["extended_cr"]["dcm_type"] == "paper"
    assert "source_revision" in checkpoint and "source_dirty" in checkpoint
    with torch.no_grad():
        queries = restored.encode_queries(
            torch.tensor([[0, 1, 2], [0, 0, 0]]),
            torch.tensor([2, 0]), torch.tensor([2, 2]),
        )
        items = training.encode_catalog(restored, len(catalog.article_ids), torch.device("cpu"))
        scores, top = topk_catalog(queries, items, k=2)
    assert queries.shape == (2, query_cfg.num_interests, item_cfg.output_dim)
    assert torch.isfinite(queries).all() and torch.isfinite(scores).all()
    assert top.shape == (2, 2) and (top > 0).all()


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
