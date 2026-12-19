import pytest
from vxlm.config import ModelConfig

@pytest.mark.parametrize("kwargs", [
    {"vocab_size":1},{"block_size":0},{"n_embd":0},{"n_head":0},
    {"n_layer":0},{"n_embd":30,"n_head":4},{"dropout":-0.1},{"dropout":1.0},
])
def test_model_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)

def test_model_config_accepts_valid_values():
    config = ModelConfig(vocab_size=256, block_size=16, n_embd=32, n_head=4, n_layer=2)
    assert config.vocab_size == 256
