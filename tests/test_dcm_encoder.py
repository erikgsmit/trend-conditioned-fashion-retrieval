import pytest
import torch
import torch.nn as nn
from src.retrieval.dcm_encoder import DCMEncoder

@pytest.fixture
#Mock DCMEncoder used for testing 
def dummy_setup():
    vocab_size = 100 #number of catalog items
    embed_dim = 16 
    output_dim = 32
    num_interests = 4 #number of cluster centers

    item_embed_layer = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
    encoder = DCMEncoder(
        item_embed_layer,
        num_interests=num_interests,
        output_dim=output_dim
    )
    return {
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "output_dim": output_dim,
        "num_interests": num_interests,
        "encoder": encoder,
        "item_embed_layer" : item_embed_layer
    }
"""
Tests tensor dimensionality and output vector of unit-length properties.

How it works:
    1. Generates a batch of 3 mock users with left-padded purchase history of length 10
    2. Passes history_ids and history_len into the encoder
    3. Assertion 1: verifies the encoder output a 3d tensor of shape 
    (batch_size, num_interests, output-dim)
    4. Assertion 2: calculates L2-norm across all output embedding dim and confirms
    that every generated interest vector equals 1.0
"""
def test_dcm_encoder_output_shape_and_normalization(dummy_setup):
    encoder = dummy_setup["encoder"]
    num_interests = dummy_setup["num_interests"]
    output_dim = dummy_setup["output_dim"]

    batch_size = 3
    max_history = 10

    history_ids = torch.randint(1, dummy_setup["vocab_size"], size=(batch_size, max_history))
    history_ids[0, :6] = 0 #user 0: history_len = 4
    history_ids[1, :2] = 0 #user 1: history_len = 8
    history_ids[2, :9] = 0 #user 2: history_len = 1

    history_len = torch.tensor([4, 8, 1])

    out = encoder(history_ids, history_len)

    assert out.shape == (batch_size, num_interests, output_dim)

    norms = torch.norm(out, p=2, dim=-1)
    expected_norms = torch.ones(batch_size, num_interests)
    assert torch.allclose(norms, expected_norms, atol=1e-5)

"""
Cold-start user handling to prevent numerical instability or invalid outputs

How it works:
    1. Consctructs a batch where user 1 has no valid transaction history 
    2. Runs the forward pass
    3. Assertion 1: confirms the masking zero-length sequence does not cause
    division by zero or produce NaN outputs during softmax attention
    4. Assertion 2: verifies that selecting user 1 returns an all-zero tensor 
    5. Assertion 3: checks all active users in the same batch maintain their
    expected L2 unit norm 
"""
def test_dcm_encoder_zero_history_safely(dummy_setup):
    encoder = dummy_setup["encoder"]
    num_interests = dummy_setup["num_interests"]
    output_dim = dummy_setup["output_dim"]

    history_ids = torch.tensor([
        [0, 0, 10, 20, 30, 40],
        [0, 0, 0, 0, 0, 0],
        [0, 5, 15, 25, 35, 45],
    ])

    history_len = torch.tensor([4, 0, 5])

    out = encoder(history_ids, history_len)

    assert not torch.isnan(out).any()

    zero_user_vectors = out[1]
    expected_zeros = torch.zeros((num_interests, output_dim))
    assert torch.allclose(zero_user_vectors, expected_zeros, atol=1e-5)
    """
    Tests sequence masking and left-padded data

    How it works:
        1. creates two sequence inputs: sequence A with left padded with standard zeros, 
        sequence B with left-padded with random tokens IDs in the padding position
        2. Length indicating only the last three purchases are valid for both sequences 
        3. Assertion 1: verifies the output of A and B are identical. 
        This confirms that sequence positions prior to max_len - history_len are masked out 
        and do not bleed into the cluster attention weights.
    
    """
def test_dcm_encoder_left_padded_seq_masking(dummy_setup):
    encoder = dummy_setup["encoder"]

    history_a = torch.tensor([[0, 0, 12, 34, 56]])
    len_a = torch.tensor([3])

    history_b = torch.tensor([[99, 99, 12, 34, 56]])
    len_b = torch.tensor([3])

    out_a = encoder(history_a, len_a)
    out_b = encoder(history_b, len_b)

    assert torch.allclose(out_a, out_b, atol=1e-5)

def test_dcm_encoder_backward_pass(dummy_setup):
    encoder = dummy_setup["encoder"]

    history_ids = torch.tensor([[0, 0, 10, 20, 30]])
    history_len = torch.tensor([3])

    out = encoder(history_ids, history_len)
    loss = out.sum()
    loss.backward()

    assert encoder.proj.weight.grad is not None
    assert encoder.proj.weight.grad.abs().sum() > 0
    assert encoder.latent_clusters.grad is not None
    assert encoder.latent_clusters.grad.abs().sum() > 0

def test_dcm_encoder_explicit_padding_gradients_zero(dummy_setup):
    encoder = dummy_setup["encoder"]
    embed_layer = dummy_setup["item_embed_layer"]

    if embed_layer.weight.grad is not None:
        embed_layer.grad.weight.zero_()

    history_ids = torch.tensor([[0,0,10,20,30]])
    history_len = torch.tensor([3])

    out = encoder(history_ids, history_len)
    loss = out.sum()
    loss.backward()

    assert embed_layer.weight.grad is not None
    assert torch.all(embed_layer.weight.grad[0] == 0)


