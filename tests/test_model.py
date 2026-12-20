import pytest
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


def test_generate_preserves_training_mode_and_supports_top_k():
    config = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.1)
    model = VXLM(config).train()
    prompt = torch.tensor([[ord("R"), ord("O")]], dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=3, temperature=0.8, top_k=40)
    assert generated.shape == (1, 5)
    assert model.training


def test_generate_rejects_invalid_sampling_arguments():
    config = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1)
    model = VXLM(config)
    prompt = torch.tensor([[ord("R")]], dtype=torch.long)
    for kwargs in (
        {"max_new_tokens": -1},
        {"max_new_tokens": 1, "temperature": 0.0},
        {"max_new_tokens": 1, "temperature": float("nan")},
        {"max_new_tokens": 1, "top_k": 0},
    ):
        with pytest.raises(ValueError):
            model.generate(prompt, **kwargs)


def test_residual_projection_weights_use_depth_scaled_initialization():
    config = ModelConfig(block_size=16, n_embd=64, n_head=4, n_layer=4, dropout=0.0)
    model = VXLM(config)
    expected_std = 0.02 / (2 * config.n_layer) ** 0.5

    for block in model.blocks:
        assert block.attn.proj.weight.std().item() == pytest.approx(expected_std, rel=0.15)
        assert block.ff.net[2].weight.std().item() == pytest.approx(expected_std, rel=0.15)

    assert model.blocks[0].attn.qkv.weight.std().item() == pytest.approx(0.02, rel=0.15)
