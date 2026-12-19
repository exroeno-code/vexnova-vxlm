import pytest
import torch
from vxlm.data import get_batch, load_tokens

def test_get_batch_accepts_exactly_one_complete_sequence():
    x, y = get_batch(torch.arange(9), 3, 8, torch.device("cpu"))
    assert x.shape == (3, 8) and y.shape == (3, 8)
    assert torch.equal(y, x + 1)

def test_get_batch_rejects_too_short_data():
    with pytest.raises(ValueError, match="at least block_size"):
        get_batch(torch.arange(8), 1, 8, torch.device("cpu"))

def test_get_batch_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="one-dimensional"):
        get_batch(torch.zeros((2, 8), dtype=torch.long), 1, 4, torch.device("cpu"))
    with pytest.raises(ValueError, match="batch_size"):
        get_batch(torch.arange(10), 0, 4, torch.device("cpu"))

def test_load_tokens_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Training data file not found"):
        load_tokens(tmp_path / "missing.txt")

def test_load_tokens_preserves_utf8_bytes(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("VXLM 🚀", encoding="utf-8")
    tokens = load_tokens(path)
    assert tokens.dtype == torch.uint8
    assert tokens.tolist() == list("VXLM 🚀".encode("utf-8"))


def test_load_tokens_preserves_crlf_bytes_without_newline_normalization(tmp_path):
    path = tmp_path / "corpus.txt"
    raw = b"first line\\r\\nsecond line\\r\\n"
    path.write_bytes(raw)

    tokens = load_tokens(path)

    assert tokens.dtype == torch.uint8
    assert bytes(tokens.tolist()) == raw


def test_get_batch_converts_compact_byte_tokens_to_long():
    tokens = torch.arange(10, dtype=torch.uint8)

    x, y = get_batch(tokens, 2, 4, torch.device("cpu"))

    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(y, x + 1)
