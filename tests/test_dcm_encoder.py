"""Numerical and edge-case checks for paper DCM, independently of cloud data."""

import math

import pytest
import torch
from torch import nn

from src.retrieval.dcm_encoder import DCMEncoder


def _encoder(num_interests=4, output_dim=2, num_iterations=3):
    torch.manual_seed(9)
    return DCMEncoder(
        nn.Embedding(100, 8, padding_idx=0),
        num_interests=num_interests, output_dim=output_dim,
        num_iterations=num_iterations,
    ).eval()


def test_feature_summarization_is_two_layer_gelu():
    model = _encoder(output_dim=5)
    assert isinstance(model.item_mlp[0], nn.Linear)
    assert isinstance(model.item_mlp[1], nn.GELU)
    assert isinstance(model.item_mlp[2], nn.Linear)
    assert model.item_mlp[0].in_features == 8
    assert model.item_mlp[2].out_features == 5
    assert not hasattr(model, "latent_clusters")


def test_farthest_point_seeds_are_history_specific_and_valid():
    model = _encoder(num_interests=3)
    vectors = torch.tensor([
        [[999., -999.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]],
        [[-999., 999.], [0., 2.], [2., 0.], [0., -2.], [-2., 0.]],
    ], requires_grad=True)
    valid = torch.tensor([[False, True, True, True, True]]).expand(2, -1)
    centroids, positions = model.initialize_centroids(vectors, valid)
    # Opposite point is farthest; the next exact tie takes the lower position.
    torch.testing.assert_close(positions, torch.tensor([[1, 3, 2], [1, 3, 2]]))
    torch.testing.assert_close(centroids, vectors[:, [1, 3, 2]])
    assert not torch.equal(centroids[0], centroids[1])
    centroids.sum().backward()
    assert vectors.grad[:, 0].count_nonzero() == 0
    assert vectors.grad[:, [1, 3, 2]].abs().sum() > 0


def test_invalid_or_already_selected_positions_cannot_win_initialization():
    model = _encoder(num_interests=4)
    vectors = torch.tensor([[[0., 0.], [1., 0.], [.8, .6]]])
    centroids, positions = model.initialize_centroids(
        vectors, torch.tensor([[False, True, True]]),
    )
    assert positions.tolist() == [[1, 2, -1, -1]]
    assert centroids[:, 2:].count_nonzero() == 0


def test_training_random_first_seed_is_reproducible_and_valid():
    model = _encoder(num_interests=2).train()
    vectors = torch.eye(4).unsqueeze(0)
    valid = torch.tensor([[False, True, True, True]])
    first_positions = set()
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        _, indices = model.initialize_centroids(vectors, valid, generator=generator)
        first_positions.add(indices[0, 0].item())
        generator = torch.Generator().manual_seed(seed)
        _, repeated = model.initialize_centroids(vectors, valid, generator=generator)
        torch.testing.assert_close(indices, repeated)
        assert indices[0, 0] > 0
    assert len(first_positions) > 1


def test_single_assignment_retains_winning_softmax_probability():
    vectors = torch.tensor([[[1., 0.], [0., 1.], [1., 1.], [999., 999.]]])
    centroids = torch.tensor([[[1., 0.], [0., 1.], [999., 999.]]])
    valid = torch.tensor([[True, True, True, False]])
    active = torch.tensor([[True, True, False]])
    weights = DCMEncoder.single_assignment_weights(vectors, centroids, valid, active)
    probability = math.exp(1) / (math.exp(1) + 1)
    expected = torch.tensor([[
        [probability, 0., 0.], [0., probability, 0.],
        [.5, 0., 0.], [0., 0., 0.],
    ]])
    torch.testing.assert_close(weights, expected)
    assert ((weights != 0).sum(dim=-1) <= 1).all()
    assert weights[0, 0].sum() < 1  # No renormalization after masking.


def test_routing_uses_raw_dot_products_without_cosine_or_temperature():
    weights = DCMEncoder.single_assignment_weights(
        torch.tensor([[[2., 0.]]]),
        torch.tensor([[[1., 0.], [0., 1.]]]),
        torch.tensor([[True]]), torch.tensor([[True, True]]),
    )
    torch.testing.assert_close(weights, torch.tensor([[[1 / (1 + math.exp(-2)), 0.]]]))


def test_squash_matches_equation_and_has_finite_zero_gradient():
    vectors = torch.tensor([[3., 4.], [0., 0.]], requires_grad=True)
    output = DCMEncoder.squash(vectors)
    torch.testing.assert_close(output, torch.tensor([[15 / 26, 20 / 26], [0., 0.]]))
    output.sum().backward()
    assert torch.isfinite(vectors.grad).all()
    assert vectors.grad[1].count_nonzero() == 0


@pytest.mark.parametrize("iterations", [1, 3, 5])
def test_repeated_routing_matches_scalar_reference(iterations):
    model = _encoder(num_interests=2, num_iterations=iterations)
    vectors = torch.tensor([[[1., 0.], [0., 2.]]])
    output = model.cluster(vectors, torch.tensor([[True, True]]))
    # Orthogonal purchases give two independent scalar recurrences. This
    # checks replacement (not accumulated logits), retained probabilities,
    # and the squash update over multiple routing rounds.
    a, b = 1., 2.
    for _ in range(iterations):
        p_a = 1 / (1 + math.exp(-a))
        p_b = 1 / (1 + math.exp(-2 * b))
        a = p_a**2 / (1 + p_a**2)
        b = (2 * p_b)**2 / (1 + (2 * p_b)**2)
    torch.testing.assert_close(output, torch.tensor([[[a, 0.], [0., b]]]))


def test_shape_squashed_magnitudes_and_empty_history():
    model = _encoder(output_dim=32)
    history = torch.tensor([[0, 1, 2, 3], [0, 0, 0, 4], [0, 0, 0, 0]])
    output = model(history, torch.tensor([3, 1, 0]))
    assert output.shape == (3, 4, 32)
    assert torch.isfinite(output).all()
    assert (output.norm(dim=-1) < 1).all()
    assert output[1, 1:].count_nonzero() == 0
    assert output[2].count_nonzero() == 0


def test_padding_and_explicit_invalid_items_are_ignored():
    model = _encoder()
    history = torch.tensor([[0, 0, 10, 20, 30]])
    lengths = torch.tensor([3])
    valid = torch.tensor([[True, True, True, False, True]])
    expected = model(history, lengths, valid_mask=valid)
    changed = torch.tensor([[99, 98, 10, 97, 30]])
    torch.testing.assert_close(expected, model(changed, lengths, valid_mask=valid))


def test_backward_reaches_item_features_and_summary_mlp_but_not_padding():
    model = _encoder(output_dim=8)
    output = model(torch.tensor([[0, 0, 10, 20, 30]]), torch.tensor([3]))
    output.square().sum().backward()
    for parameter in (
        model.item_embeddings.weight, model.item_mlp[0].weight,
        model.item_mlp[2].weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert model.item_embeddings.weight.grad[0].count_nonzero() == 0


def test_all_invalid_history_remains_zero_with_finite_backward():
    model = _encoder()
    output = model(
        torch.tensor([[1, 2, 3]]), torch.tensor([3]),
        valid_mask=torch.zeros(1, 3, dtype=torch.bool),
    )
    assert output.count_nonzero() == 0
    output.sum().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("shape", [(2, 0), (0, 3)])
def test_empty_sequence_or_batch(shape):
    model = _encoder()
    output = model(torch.zeros(shape, dtype=torch.long), torch.zeros(shape[0], dtype=torch.long))
    assert output.shape == (shape[0], 4, 2)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("name", ["num_interests", "output_dim", "num_iterations", "summary_hidden_dim"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_configuration_is_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        DCMEncoder(nn.Embedding(10, 4), **{name: value})


@pytest.mark.parametrize("length", [-1, 4])
def test_invalid_lengths_are_rejected(length):
    with pytest.raises(ValueError, match="history_len"):
        _encoder()(torch.tensor([[1, 2, 3]]), torch.tensor([length]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dcm_on_cuda():
    model = _encoder(output_dim=8).cuda()
    output = model(torch.tensor([[0, 1, 2]], device="cuda"), torch.tensor([2], device="cuda"))
    output.square().sum().backward()
    assert output.is_cuda and torch.isfinite(output).all()
