"""
Tests for the DCMDataset adapter in src/data.py.
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import MAX_HISTORY_LEN, PAD_IDX, DCMDataset, Sequences, compute_history_ends
from src.retrieval.dcm_encoder import DCMEncoder

TRAIN, VAL, TEST = 0, 1, 2


def _sequences():
    """Small shared sequences with empty and nonempty histories in every split."""
    customer = np.array([0, 0, 0, 0, 1, 2, 3], dtype=np.int32)
    day = np.array([1, 2, 30, 50, 1, 30, 50], dtype=np.int32)
    split = np.array([TRAIN, TRAIN, VAL, TEST, TRAIN, VAL, TEST], dtype=np.int8)
    customer_start, history_end = compute_history_ends(customer, day, split)
    return Sequences(
        rows=np.array([7, 8, 9, 6, 5, 4, 3], dtype=np.int32),
        # Code 2 represents NO_TREND in this example's shared vocabulary.
        condition=np.array([2, 1, 2, 1, 2, 2, 2], dtype=np.int32),
        split=split,
        customer=customer,
        customer_start=customer_start,
        history_end=history_end,
    )


@pytest.mark.parametrize(
    "split, targets, trends",
    [
        ("train", [7, 8, 5], [2, 1, 2]),
        ("val", [9, 4], [2, 2]),
        ("test", [6, 3], [1, 2]),
    ],
)
def test_dataset_preserves_shared_ids_and_splits(split, targets, trends):
    dataset = DCMDataset(_sequences(), split)
    assert len(dataset) == len(targets)
    assert [dataset[i]["target_article_id"].item() for i in range(len(dataset))] == targets
    assert [dataset[i]["trend_id"].item() for i in range(len(dataset))] == trends


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_dataloader_batch_format_and_dcm_compatibility(split):
    dataset = DCMDataset(_sequences(), split)
    batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
    assert set(batch) == {"history_ids", "history_len", "trend_id", "target_article_id"}
    assert all(value.dtype == torch.int64 for value in batch.values())
    assert batch["history_ids"].shape == (len(dataset), MAX_HISTORY_LEN)
    for key in ("history_len", "trend_id", "target_article_id"):
        assert batch[key].shape == (len(dataset),)

    histories = {"train": [[], [7], []], "val": [[7, 8], []], "test": [[7, 8, 9], []]}[split]
    assert batch["history_ids"].tolist() == [
        [PAD_IDX] * (MAX_HISTORY_LEN - len(history)) + history for history in histories
    ]
    assert batch["history_len"].tolist() == [len(history) for history in histories]

    encoder = DCMEncoder(
        torch.nn.Embedding(10, 8, padding_idx=PAD_IDX), num_interests=3, output_dim=6
    )
    with torch.no_grad():
        output = encoder(batch["history_ids"], batch["history_len"])
    assert output.shape == (len(dataset), 3, 6)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[batch["history_len"] == 0]) == 0


def test_dataset_rejects_unknown_split():
    with pytest.raises(ValueError, match="split must be one of"):
        DCMDataset(_sequences(), "validation")


def test_dataset_supports_empty_split():
    seq = _sequences()
    seq.split[:] = TRAIN
    dataset = DCMDataset(seq, "val")
    assert len(dataset) == 0
    assert list(DataLoader(dataset, batch_size=2)) == []
