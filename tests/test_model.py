import torch

from vxlm.config import ModelConfig
from vxlm.model import VXLM
from vxlm.tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "VXLM — VEXNOVA 🚀"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_model_output_shape_and_loss():
    config = ModelConfig(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = VXLM(config)
    tokens = torch.randint(0, 256, (2, 16))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 16, 256)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_rejects_long_context():
    config = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1)
    model = VXLM(config)
    tokens = torch.randint(0, 256, (1, 9))
    try:
        model(tokens)
    except ValueError as error:
        assert "exceeds block size" in str(error)
    else:
        raise AssertionError("Expected a ValueError for an oversized context")
