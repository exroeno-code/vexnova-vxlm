import pytest
from PIL import Image

from vxlm.image import image_tokens_for_model, load_image_tokens, tokens_to_ascii


def _write_image(path, size=(32, 32), color=0):
    Image.new("L", size, color).save(path)
    return path


def test_load_image_tokens_returns_grayscale_bytes(tmp_path):
    path = _write_image(tmp_path / "white.png", color=255)
    tokens = load_image_tokens(path, columns=4, rows=2)
    assert len(tokens) == 8
    assert all(token == 255 for token in tokens)


def test_load_image_tokens_respects_max_tokens(tmp_path):
    path = _write_image(tmp_path / "black.png", color=0)
    tokens = load_image_tokens(path, columns=4, rows=4, max_tokens=5)
    assert len(tokens) == 5


def test_image_tokens_for_model_fills_128_token_context(tmp_path):
    path = _write_image(tmp_path / "gray.png", color=128)
    tokens = image_tokens_for_model(path, block_size=128)
    assert len(tokens) == 128


def test_image_tokens_for_model_rejects_bad_block_size(tmp_path):
    path = _write_image(tmp_path / "tiny.png")
    with pytest.raises(ValueError):
        image_tokens_for_model(path, block_size=0)


def test_tokens_to_ascii_renders_rows():
    ascii_art = tokens_to_ascii([0, 255, 0, 255], columns=2)
    assert ascii_art == " @\n @"
