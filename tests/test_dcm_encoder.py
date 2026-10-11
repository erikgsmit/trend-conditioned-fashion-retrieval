import pytest
import torch
import torch.nn as nn
from src.retrieval.dcm_encoder import DCMEncoder

@pytest.fixture
def dummy_setup():
    vocab_size = 100
    embed_dim = 16
    output_dim = 32
    num_interests = 4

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
        "encoder": encoder
    }

def test_dcm_encoder_output_shape_and_normalization(dummy_setup):
    encoder = dummy_setup["encoder"]
    num_interests = dummy_setup["num_interests"]
    output_dim = dummy_setup["output_dim"]

    batch_size = 3
    max_history = 10

    history_ids = torch.randint(1, dummy_setup["vocab_size"], size=(batch_size, max_history))
    history_ids[0, :6] = 0 #user 0: history_len = 4
    history_ids[0, :2] = 0 #user 1: history_len = 8
    history_ids[2, :9] = 0 #user 2: history_len = 1

    history_len = torch.tensor([4, 8, 1])

    out = encoder(history_ids, history_len)

    assert out.shape == (batch_size, num_interests, output_dim)

    norms = torch.norm(out, p=2, dim=-1)
    expected_norms = torch.ones(batch_size, num_interests)
    assert torch.allclose(norms, expected_norms, atol=1e-5)

