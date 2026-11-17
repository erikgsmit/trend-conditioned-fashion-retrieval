"""Integration checks for the extended two-tower architecture, without cloud IO."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.data import (
    ITEM_FEATURE_COLS,
    NO_TREND,
    PAD_IDX,
    CRDataset,
    Catalog,
    Sequences,
    Vocab,
    compute_history_ends,
)
from src.fc_model import FeatureCrossingConfig
from src.retrieval.ecr_model import ExtendedCRModel, HistoryFeatureEmbedding
from src.retrieval.ecr_tower import ExtendedCRConfig, extract_max_sim_queries
from src.retrieval.scoring import topk_catalog


@pytest.fixture
def catalog():
    rng = np.random.default_rng(0)
    article_ids = np.array([""] + [f"0{9000 + i}" for i in range(1, 32)])
    vocabs = {
        name: Vocab.from_idx_to_value(["<PAD>", "a", "b", "c"])
        for name in ITEM_FEATURE_COLS
    }
    conditions = Vocab.from_idx_to_value(["<PAD>", NO_TREND, "TRD_001", "TRD_002"])
    return Catalog(
        article_ids=article_ids,
        article_id_to_row={aid: i for i, aid in enumerate(article_ids) if i > 0},
        features={
            name: np.concatenate(([PAD_IDX], rng.integers(1, 4, 31))).astype("int32")
            for name in ITEM_FEATURE_COLS
        },
        feature_vocabs=vocabs,
        condition=np.array([PAD_IDX] + [1, 2, 3] * 10 + [1], dtype=np.int32),
        condition_vocab=conditions,
    )


def _model(catalog, num_interests=4, output_dim=12):
    torch.manual_seed(17)
    item_cfg = FeatureCrossingConfig(
        field_dim=8,
        num_heads=2,
        transformer_layers=1,
        mlp_hidden_dim=32,
        masknet_blocks=2,
        masknet_hidden_dim=8,
        output_dim=output_dim,
    )
    query_cfg = ExtendedCRConfig(
        num_interests=num_interests, history_embed_dim=7, trend_embed_dim=5
    )
    return ExtendedCRModel(catalog, item_cfg, query_cfg)


def _batch(catalog):
    return (
        torch.tensor([[0, 0, 0, 1, 2, 3], [0, 0, 0, 0, 4, 5], [0, 0, 0, 0, 0, 0]]),
        torch.tensor([3, 2, 0]),
        torch.from_numpy(
            catalog.condition_vocab.encode(pd.Series(["TRD_001", "TRD_002", NO_TREND]))
        ).long(),
    )


@pytest.mark.parametrize("num_interests", [1, 4])
@pytest.mark.parametrize("output_dim", [12, None])
def test_queries_and_items_share_retrieval_dimension(catalog, num_interests, output_dim):
    model = _model(catalog, num_interests, output_dim).eval()
    queries = model.encode_queries(*_batch(catalog))
    items = model.encode_items(torch.arange(1, len(catalog.article_ids)))
    expected_dim = output_dim if output_dim is not None else len(ITEM_FEATURE_COLS) * 8

    assert queries.shape == (3, num_interests, expected_dim)
    assert items.shape == (31, expected_dim)
    assert torch.isfinite(queries).all() and torch.isfinite(items).all()
    torch.testing.assert_close(queries.norm(dim=-1), torch.ones(3, num_interests))
    torch.testing.assert_close(items.norm(dim=-1), torch.ones(31))
    scores = queries @ items.T
    assert scores.shape == (3, num_interests, 31)
    assert scores.abs().max() <= 1.00001


def test_shared_catalog_ids_and_condition_codes(catalog):
    model = _model(catalog).eval()
    dcm_embeddings = model.user_tower.dcm_encoder.item_embeddings
    trend_embeddings = model.user_tower.trend_embeddings
    assert isinstance(dcm_embeddings, HistoryFeatureEmbedding)
    assert dcm_embeddings.feature_codes.shape == (
        len(catalog.article_ids), len(ITEM_FEATURE_COLS)
    )
    assert dcm_embeddings.embedding_dim == len(ITEM_FEATURE_COLS) * 7
    assert trend_embeddings.num_embeddings == len(catalog.condition_vocab)
    assert dcm_embeddings.padding_idx == trend_embeddings.padding_idx == PAD_IDX
    for name in ITEM_FEATURE_COLS:
        assert (
            dcm_embeddings.embedding.embeddings[name]
            is not model.item_tower.embedding.embeddings[name]
        )

    # Use examples produced by the shared dataset, including an empty history
    # and the real NO_TREND code, rather than inventing a second ID mapping.
    customer = np.zeros(3, dtype=np.int32)
    split = np.zeros(3, dtype=np.int8)
    starts, ends = compute_history_ends(customer, np.array([1, 2, 3]), split)
    seq = Sequences(
        rows=np.array([7, 8, 9], dtype=np.int32),
        condition=np.full(3, catalog.condition_vocab.value_to_idx[NO_TREND], dtype=np.int32),
        split=split,
        customer=customer,
        customer_start=starts,
        history_end=ends,
    )
    history, lengths, targets, conditions = next(
        iter(torch.utils.data.DataLoader(CRDataset(seq, "train"), batch_size=3))
    )
    assert history[2, -2:].tolist() == [7, 8]
    assert model.encode_queries(history, lengths, conditions).shape == (3, 4, 12)
    assert model.encode_items(targets).shape == (3, 12)


def test_history_representation_depends_on_features_instead_of_article_id(catalog):
    # Two catalog rows with identical content must have identical history
    # representations: there is no learned article-ID table in paper DCM.
    for codes in catalog.features.values():
        codes[2] = codes[1]
    model = _model(catalog).eval()
    dcm = model.user_tower.dcm_encoder
    output = dcm(torch.tensor([[0, 1], [0, 2]]), torch.tensor([1, 1]))
    torch.testing.assert_close(output[0], output[1])


def test_history_with_any_missing_feature_excludes_that_item(catalog):
    catalog.features[ITEM_FEATURE_COLS[0]][1] = PAD_IDX
    model = _model(catalog).eval()
    provider = model.user_tower.dcm_encoder.item_embeddings
    assert provider.valid_mask(torch.tensor([[0, 1, 2]])).tolist() == [[False, False, True]]
    history = torch.tensor([[0, 1, 2], [0, 0, 2], [0, 0, 1]])
    lengths = torch.tensor([2, 1, 1])
    conditions = torch.full((3,), catalog.condition_vocab.value_to_idx["TRD_001"])
    queries = model.encode_queries(history, lengths, conditions)
    torch.testing.assert_close(queries[0], queries[1])
    empty = model.encode_queries(
        torch.zeros_like(history[:1]), torch.tensor([0]), conditions[:1]
    )
    torch.testing.assert_close(queries[2], empty[0])


def test_queries_depend_on_history_and_trend_but_not_padding(catalog):
    model = _model(catalog).eval()
    history, lengths, conditions = _batch(catalog)
    original = model.encode_queries(history, lengths, conditions)

    positions = torch.arange(history.size(1)).unsqueeze(0)
    padded_positions = positions < (history.size(1) - lengths).unsqueeze(1)
    changed_padding = history.masked_fill(padded_positions, 31)
    torch.testing.assert_close(
        original, model.encode_queries(changed_padding, lengths, conditions)
    )

    other_trend = torch.full_like(conditions, catalog.condition_vocab.value_to_idx["TRD_002"])
    assert not torch.allclose(
        original[0], model.encode_queries(history, lengths, other_trend)[0]
    )
    # Cold-start results still depend on the requested condition, with all
    # heads identical because there is no history to separate interests.
    assert not torch.allclose(
        original[2], model.encode_queries(history, lengths, other_trend)[2]
    )
    torch.testing.assert_close(original[2], original[2, :1].expand_as(original[2]))

    changed_history = history.clone()
    changed_history[0, -3:] = torch.tensor([10, 11, 12])
    assert not torch.allclose(
        original[0], model.encode_queries(changed_history, lengths, conditions)[0]
    )


def test_catalog_retrieval_for_warm_and_cold_requests(catalog):
    model = _model(catalog).eval()
    with torch.no_grad():
        # The shared batch includes a customer with an empty history.
        queries = model.encode_queries(*_batch(catalog))
        items = model.encode_items(torch.arange(1, len(catalog.article_ids)))
        scores, rows = topk_catalog(queries, items, k=12, chunk_size=7)
        dense = (queries @ items.T).amax(dim=1)

    assert rows.shape == (3, 12)
    assert (rows > PAD_IDX).all()
    assert all(len(row.unique()) == 12 for row in rows)
    torch.testing.assert_close(scores, dense.topk(12, dim=1).values)
    torch.testing.assert_close(scores, dense.gather(1, rows - 1))
    # A cold-start request still has useful scores from its requested trend.
    assert torch.isfinite(scores[2]).all()
    assert scores[2].abs().sum() > 0


def test_retrieval_loss_reaches_both_towers_and_preserves_padding(catalog):
    model = _model(catalog)
    queries = model.encode_queries(*_batch(catalog))
    items = model.encode_items(torch.tensor([6, 7, 8]))
    selected = extract_max_sim_queries(queries, items)
    loss = F.cross_entropy(selected @ items.T / 0.1, torch.arange(3))
    assert torch.isfinite(loss)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"nonfinite gradient for {name}"

    tower = model.user_tower
    for parameter in (
        tower.dcm_encoder.item_mlp[0].weight,
        tower.dcm_encoder.item_mlp[2].weight,
        tower.trend_embeddings.weight,
        tower.trend_proj.weight,
        tower.fusion_mlp[0].weight,
        model.item_tower.crossing.out_proj.weight,
    ):
        assert parameter.grad.abs().sum() > 0

    embeddings = list(tower.dcm_encoder.item_embeddings.embedding.embeddings.values())
    assert all(embedding.weight.grad.abs().sum() > 0 for embedding in embeddings)
    embeddings.append(tower.trend_embeddings)
    embeddings.extend(model.item_tower.embedding.embeddings.values())
    for embedding in embeddings:
        assert torch.count_nonzero(embedding.weight.grad[PAD_IDX]) == 0
        assert torch.count_nonzero(embedding.weight[PAD_IDX]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_extended_model_on_cuda(catalog):
    model = _model(catalog).cuda()
    queries = model.encode_queries(*(tensor.cuda() for tensor in _batch(catalog)))
    items = model.encode_items(torch.tensor([1, 2, 3], device="cuda"))
    loss = (queries @ items.T).sum()
    loss.backward()
    assert queries.is_cuda and items.is_cuda
    assert torch.isfinite(loss)


def test_example_config_and_serialization():
    config = ExtendedCRConfig.from_yaml("configs/ecr_model.yaml")
    assert config.dcm_type == "paper"
    assert ExtendedCRConfig.from_dict(config.to_dict()) == config


def test_unversioned_experiment_dict_uses_paper_encoder():
    assert ExtendedCRConfig.from_dict({"num_interests": 2}).dcm_type == "paper"


def test_unversioned_yaml_uses_paper_encoder(tmp_path):
    path = tmp_path / "ecr.yaml"
    path.write_text("extended_cr:\n  num_interests: 2\n")
    assert ExtendedCRConfig.from_yaml(path).dcm_type == "paper"


@pytest.mark.parametrize("name", [
    "num_interests", "history_embed_dim", "trend_embed_dim", "dcm_iterations",
    "dcm_hidden_dim",
])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_config_rejects_invalid_dimensions(name, value):
    with pytest.raises(ValueError, match=name):
        ExtendedCRConfig.from_dict({name: value})


def test_config_rejects_unknown_dcm_type():
    with pytest.raises(ValueError, match="dcm_type"):
        ExtendedCRConfig(dcm_type="attention")


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown ExtendedCRConfig keys"):
        ExtendedCRConfig.from_dict({"num_interest": 4})
