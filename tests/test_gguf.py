import gguf
import numpy as np
import pytest
import torch

from vxlm.config import ModelConfig
from vxlm.gguf_check import check_vocab, reference_logits
from vxlm.gguf_export import byte_to_unicode, byte_vocab, export_model
from vxlm.model import VXLM

IDS = list(range(0, 250, 9))[:30]


def _small_model(seed: int = 0) -> VXLM:
    """A tiny model whose logits are O(1), so tolerances below are meaningful."""
    torch.manual_seed(seed)
    config = ModelConfig(block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0)
    model = VXLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0.0, 0.3)
            else:
                parameter.add_(0.1 * torch.randn_like(parameter))
    return model.eval()


def _torch_logits(model: VXLM, ids: list[int] = IDS) -> np.ndarray:
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
    return logits[0].numpy()


def _relative_error(path, model: VXLM, ids: list[int] = IDS) -> float:
    expected = _torch_logits(model, ids)
    return float(np.max(np.abs(reference_logits(path, ids) - expected)) / expected.std())


def test_byte_vocab_is_a_reversible_256_entry_alphabet():
    vocab = byte_vocab()
    assert len(vocab) == 256
    assert len(set(vocab)) == 256
    assert byte_to_unicode()[ord(" ")] == "Ġ"
    assert byte_to_unicode()[ord("\n")] == "Ċ"


def test_initial_loss_is_close_to_uniform_guessing():
    torch.manual_seed(0)
    model = VXLM(ModelConfig(block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0))
    tokens = torch.randint(0, 256, (8, 33))
    _, loss = model(tokens[:, :-1], tokens[:, 1:])
    assert abs(loss.item() - np.log(256)) < 0.5


def test_test_model_has_order_one_logits():
    assert _torch_logits(_small_model()).std() > 0.5


def test_f32_export_matches_pytorch(tmp_path):
    model = _small_model()
    path = export_model(model, tmp_path / "m.gguf", "f32")
    assert reference_logits(path, IDS).shape == (len(IDS), 256)
    assert _relative_error(path, model) < 1e-5


def test_f16_export_is_close_to_pytorch(tmp_path):
    model = _small_model()
    path = export_model(model, tmp_path / "m16.gguf", "f16")
    assert _relative_error(path, model) < 1e-2


def test_q8_0_export_is_close_to_pytorch_and_smaller(tmp_path):
    model = _small_model()
    full = export_model(model, tmp_path / "full.gguf", "f32")
    small = export_model(model, tmp_path / "q8.gguf", "q8_0")
    assert small.stat().st_size < full.stat().st_size
    # 8-bit rounding (about 0.5% per tensor) is amplified by this random,
    # unstructured test network, so judge the mean error and the top-1 prediction
    # rather than the single worst logit.
    expected = _torch_logits(model)
    got = reference_logits(small, IDS)
    assert np.mean(np.abs(got - expected)) / expected.std() < 5e-2
    assert np.mean(got.argmax(-1) == expected.argmax(-1)) > 0.85


def test_check_detects_a_different_model(tmp_path):
    """Negative control: the comparison must fail for the wrong weights."""
    path = export_model(_small_model(seed=0), tmp_path / "m.gguf", "f32")
    assert _relative_error(path, _small_model(seed=1)) > 0.1


def test_check_detects_swapped_query_and_key(tmp_path):
    """Negative control: a plausible mapping mistake must be caught."""
    model = _small_model()
    path = export_model(model, tmp_path / "m.gguf", "f32")
    with torch.no_grad():
        weight = model.blocks[0].attn.qkv.weight
        q, k, v = weight.chunk(3)
        weight.copy_(torch.cat([k, q, v]))
    assert _relative_error(path, model) > 1e-3


def test_metadata_and_tensor_names(tmp_path):
    model = _small_model()
    path = export_model(model, tmp_path / "m.gguf", "f32")
    reader = gguf.GGUFReader(str(path))
    assert reader.get_field("general.architecture").contents() == "gpt2"
    assert reader.get_field("gpt2.block_count").contents() == 2
    assert reader.get_field("gpt2.embedding_length").contents() == 64
    assert reader.get_field("gpt2.attention.head_count").contents() == 4
    assert reader.get_field("gpt2.context_length").contents() == 32
    names = {t.name for t in reader.tensors}
    assert {"token_embd.weight", "position_embd.weight", "output_norm.weight"} <= names
    assert "output.weight" not in names  # tied to token_embd
    assert {"blk.1.attn_qkv.weight", "blk.1.ffn_down.bias"} <= names
    check_vocab(path)


def test_exporter_rejects_unknown_dtype(tmp_path):
    with pytest.raises(ValueError):
        export_model(_small_model(), tmp_path / "x.gguf", "int4")


def test_default_export_name_is_model_family_not_tiny(tmp_path):
    path = export_model(_small_model(), tmp_path / "default-name.gguf")
    reader = gguf.GGUFReader(str(path))
    assert reader.get_field("general.name").contents() == "VXLM"
