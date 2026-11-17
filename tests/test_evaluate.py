"""Model ranking and training validation integration with known catalog vectors."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import Sequences, compute_history_ends
from src.evaluate import (
    TIE_TOLERANCE,
    load_trained_model,
    rank_model,
    save_results,
)
from src.evaluate import (
    TestCases as Cases,
)
from src.train import TrainConfig, validate


def test_local_checkpoint_does_not_read_model_from_gcp(monkeypatch, tmp_path):
    checkpoint = tmp_path / "extended_cr_gpu.pt"
    checkpoint.touch()
    catalog = object()
    device = torch.device("cpu")
    model = object()
    loaded = {}

    def fake_load_checkpoint(source, passed_catalog, passed_device):
        loaded.update(source=source, catalog=passed_catalog, device=passed_device)
        return model

    monkeypatch.setattr("src.evaluate.load_checkpoint", fake_load_checkpoint)
    result = load_trained_model(
        None, catalog, "extended_cr", device, checkpoint_path=checkpoint
    )

    assert result is model
    assert loaded == {
        "source": checkpoint,
        "catalog": catalog,
        "device": device,
    }


def test_save_results_writes_csvs_locally(tmp_path):
    overall = pd.DataFrame({"metric": ["recall@12"], "mean": [0.5]})
    per_trend = pd.DataFrame({"trend": ["trend_a"], "recall@12": [0.5]})
    per_case = pd.DataFrame({"customer": [1], "recall@12": [0.5]})

    saved_to = save_results(
        None, "extended_cr", "test", overall, per_trend, per_case, tmp_path
    )

    output = tmp_path / "extended_cr" / "test"
    assert saved_to == str(output)
    pd.testing.assert_frame_equal(pd.read_csv(output / "summary.csv"), overall)
    pd.testing.assert_frame_equal(pd.read_csv(output / "per_trend.csv"), per_trend)
    pd.testing.assert_frame_equal(pd.read_csv(output / "per_case.csv"), per_case)


class FixedModel(torch.nn.Module):
    """A deterministic tower pair with different candidate-winning heads."""

    def __init__(self, multi_vector=True):
        super().__init__()
        self.register_buffer("items", torch.tensor([
            [10.0, 10.0],  # attractive padding vector must never be retrieved
            [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0],
            [0.6, 0.8], [-0.8, 0.6],
        ]))
        queries = torch.tensor([
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[-1.0, 0.0], [0.0, -1.0]],
        ])
        self.register_buffer("queries", queries if multi_vector else queries[:, 0])

    def encode_queries(self, history, history_len, condition):
        return self.queries[condition]

    def encode_items(self, rows):
        assert (rows > 0).all()
        return self.items[rows]


def _cases_and_sequences():
    customer = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
    split = np.array([0, 1, 2, 2, 0, 2], dtype=np.int8)
    starts, ends = compute_history_ends(customer, np.array([1, 30, 50, 50, 1, 50]), split)
    sequences = Sequences(
        rows=np.array([1, 2, 4, 5, 2, 6], dtype=np.int32),
        condition=np.array([1, 1, 1, 1, 2, 2], dtype=np.int32),
        split=split, customer=customer, customer_start=starts, history_end=ends,
    )
    cases = Cases(
        split="test", customer=np.array([0, 1]), condition=np.array([1, 2]),
        history_index=np.array([2, 5]), answer_start=np.array([0, 2, 3]),
        answers=np.array([1, 3, 6]),
    )
    return cases, sequences


def test_multi_vector_ranks_and_top_lists():
    model = FixedModel().eval()
    cases, sequences = _cases_and_sequences()
    ranks, top = rank_model(
        model, cases, sequences, 7, torch.device("cpu"),
        batch_size=1, catalog_chunk_size=2,
    )
    # Articles 1 and 2 tie for first; articles 3 and 4 tie for fifth.
    assert ranks.tolist() == [0.5, 4.5, 2.0]
    scores = (model.queries[cases.condition] @ model.items[1:].T).amax(dim=1)
    expected_top = scores.topk(6, dim=1).indices + 1
    np.testing.assert_array_equal(top, expected_top.numpy())


def test_single_vector_ranks_and_top_lists():
    model = FixedModel(multi_vector=False).eval()
    cases, sequences = _cases_and_sequences()
    ranks, top = rank_model(model, cases, sequences, 7, torch.device("cpu"))
    assert ranks.tolist() == [0.0, 5.0, 1.0]
    scores = model.queries[cases.condition] @ model.items[1:].T
    expected_top = scores.topk(6, dim=1).indices + 1
    np.testing.assert_array_equal(top, expected_top.numpy())


@pytest.mark.parametrize("chunk_size", [1, 4, 100])
@pytest.mark.parametrize("trend_filter", [False, True])
@pytest.mark.parametrize("multi_vector", [False, True])
def test_models_use_original_evaluator_at_tied_cutoff(
    monkeypatch, chunk_size, trend_filter, multi_vector
):
    # All items tie before filtering. A top-2 cutoff exposes tie selection,
    # including the user-only + trend-filter baseline.
    monkeypatch.setattr("src.evaluate.ADHERENCE_KS", (2,))
    model = FixedModel(multi_vector=multi_vector).eval()
    model.items[1:] = torch.tensor([1.0, 0.0])
    cases, sequences = _cases_and_sequences()
    carries = np.zeros((7, 3), dtype=bool)
    carries[[3, 4], 1] = True
    carries[5, 2] = True

    # Reference: the original dense baseline evaluator, including reading
    # answer scores directly from the same catalog score matrix.
    scores = model.queries[cases.condition] @ model.items[1:].T
    if multi_vector:
        scores = scores.amax(dim=1)
    if trend_filter:
        scores = scores + 10.0 * torch.from_numpy(carries[1:, cases.condition].T).float()
    answer_case = torch.tensor([0, 0, 1])
    answer_col = torch.from_numpy(cases.answers - 1)
    diff = scores[answer_case] - scores[answer_case, answer_col].unsqueeze(1)
    expected_ranks = (
        (diff > TIE_TOLERANCE).sum(dim=1).double()
        + ((diff.abs() <= TIE_TOLERANCE).sum(dim=1).double() - 1) / 2
    )
    expected_top = scores.topk(2, dim=1).indices + 1

    ranks, top = rank_model(
        model, cases, sequences, 7, torch.device("cpu"),
        trend_first=carries if trend_filter else None,
        catalog_chunk_size=chunk_size,
    )
    np.testing.assert_array_equal(ranks, expected_ranks.numpy())
    np.testing.assert_array_equal(top, expected_top.numpy())


@pytest.mark.parametrize("multi_vector", [False, True])
def test_validation_uses_original_topk_with_ties(multi_vector):
    model = FixedModel(multi_vector=multi_vector).train()
    model.items[1:] = torch.tensor([1.0, 0.0])
    cfg = TrainConfig(val_k=2)
    scores = model.queries[1:2] @ model.items[1:].T
    if multi_vector:
        scores = scores.amax(dim=1)
    original_top = (scores.topk(cfg.val_k, dim=-1).indices + 1)[0].tolist()

    # Check each possible purchased item separately so selecting a different
    # member of the tied group cannot hide behind the same aggregate hit rate.
    for target in range(1, 7):
        dataset = [(
            torch.zeros(3, dtype=torch.long), torch.tensor(0),
            torch.tensor(target), torch.tensor(1),
        )]
        hit = validate(
            model, DataLoader(dataset), 7, cfg, torch.device("cpu")
        )
        assert hit == float(target in original_top)
        assert model.training


def test_trend_filter_moves_matching_articles_first():
    model = FixedModel().eval()
    cases, sequences = _cases_and_sequences()
    carries = np.zeros((7, 3), dtype=bool)
    carries[[3, 4], 1] = True
    carries[5, 2] = True
    ranks, top = rank_model(
        model, cases, sequences, 7, torch.device("cpu"),
        trend_first=carries, catalog_chunk_size=2,
    )
    assert ranks.tolist() == [2.5, 0.5, 3.0]
    scores = (model.queries[cases.condition] @ model.items[1:].T).amax(dim=1)
    scores = scores + 10.0 * torch.from_numpy(carries[1:, cases.condition].T).float()
    expected_top = scores.topk(6, dim=1).indices + 1
    np.testing.assert_array_equal(top, expected_top.numpy())


def test_top_lists_do_not_depend_on_known_answers():
    model = FixedModel().eval()
    cases, sequences = _cases_and_sequences()
    _, original = rank_model(model, cases, sequences, 7, torch.device("cpu"))
    cases.answers = np.array([2, 5, 4])
    _, updated = rank_model(model, cases, sequences, 7, torch.device("cpu"))
    np.testing.assert_array_equal(original, updated)


@pytest.mark.parametrize("multi_vector", [False, True])
def test_near_ties_retain_expected_rank_across_catalog_chunks(multi_vector):
    model = FixedModel(multi_vector=multi_vector).eval()
    model.items[2] = torch.tensor([1.0 - TIE_TOLERANCE / 2, 0.0])
    cases, sequences = _cases_and_sequences()
    for chunk_size in (1, 4, 100):
        ranks, _ = rank_model(
            model, cases, sequences, 7, torch.device("cpu"), catalog_chunk_size=chunk_size
        )
        assert ranks[0] == 0.5


def test_validation_uses_all_heads_and_restores_model_mode():
    model = FixedModel().train()
    dataset = [
        {
            "history_ids": torch.zeros(3, dtype=torch.long),
            "history_len": torch.tensor(0),
            "target_article_id": torch.tensor(target),
            "trend_id": torch.tensor(condition),
        }
        for target, condition in [(2, 1), (6, 2)]
    ]
    loader = DataLoader(dataset, batch_size=2)
    cfg = TrainConfig(val_k=2)
    # Article 2 needs head 1; article 6 lies outside the top 2.
    assert validate(model, loader, 7, cfg, torch.device("cpu")) == 0.5
    assert model.training

    model.eval()
    cfg.val_k = 1000  # small catalogs return every real article once
    assert validate(model, loader, 7, cfg, torch.device("cpu")) == 1.0
    assert not model.training
