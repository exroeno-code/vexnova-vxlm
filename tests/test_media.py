import numpy as np
import pytest
import torch
from PIL import Image

from vxlm.config import ModelConfig
from vxlm.media import (
    PALETTES,
    default_frame_shape,
    frame_to_image,
    generate_image,
    generate_tokens,
    generate_video,
    palette_to_lut,
    tokens_to_rgb,
)
from vxlm.model import VXLM


def _tiny_model(block_size: int = 16) -> VXLM:
    torch.manual_seed(3)
    model = VXLM(ModelConfig(block_size=block_size, n_embd=16, n_head=2, n_layer=1, dropout=0.0))
    return model


def test_default_frame_shape_uses_full_128_token_context():
    assert default_frame_shape(128) == (8, 16)
    assert default_frame_shape(32) == (4, 8)


def test_default_frame_shape_rejects_bad_block_size():
    with pytest.raises(ValueError):
        default_frame_shape(0)


def test_palette_lut_endpoints_and_errors():
    gray = palette_to_lut("gray")
    assert gray.shape == (256, 3)
    assert tuple(gray[0]) == (0, 0, 0)
    assert tuple(gray[255]) == (255, 255, 255)
    assert set(PALETTES) >= {"gray", "plasma", "viridis", "magma", "coolwarm"}
    with pytest.raises(ValueError):
        palette_to_lut("does-not-exist")
    with pytest.raises(ValueError):
        palette_to_lut([(0, 0, 0)])


def test_tokens_to_rgb_shapes_and_bounds():
    rgb = tokens_to_rgb([0, 255, 128, 64], rows=2, cols=2, palette="plasma")
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    with pytest.raises(ValueError):
        tokens_to_rgb([0, 1], rows=2, cols=2)


def test_frame_to_image_scales():
    image = frame_to_image(list(range(8)), rows=2, cols=4, scale=4)
    assert image.mode == "RGB"
    assert image.size == (16, 8)


def test_generate_tokens_rolls_context_beyond_block_size():
    model = _tiny_model(block_size=8)
    torch.manual_seed(5)
    first = generate_tokens(model, [86, 69, 88], num_tokens=20, temperature=1.0, top_k=None)
    torch.manual_seed(5)
    second = generate_tokens(model, [86, 69, 88], num_tokens=20, temperature=1.0, top_k=None)
    assert len(first) == 20
    assert all(0 <= token <= 255 for token in first)
    assert first == second


def test_generate_image_writes_deterministic_png(tmp_path):
    model = _tiny_model()
    first = generate_image(
        model, "VEXNOVA", tmp_path / "a.png", seed=7, rows=2, cols=8, scale=4, palette="viridis"
    )
    second = generate_image(
        model, "VEXNOVA", tmp_path / "b.png", seed=7, rows=2, cols=8, scale=4, palette="viridis"
    )
    assert first.is_file() and second.is_file()
    assert first.read_bytes() == second.read_bytes()
    with Image.open(first) as image:
        assert image.mode == "RGB"
        assert image.size == (32, 8)


def test_generate_video_writes_animated_gif(tmp_path):
    model = _tiny_model()
    path = generate_video(
        model,
        "VEXNOVA",
        tmp_path / "clip.gif",
        frames=3,
        fps=5,
        seed=11,
        rows=2,
        cols=4,
        scale=4,
        palette="plasma",
    )
    assert path.is_file()
    with Image.open(path) as image:
        assert image.n_frames == 3
        assert image.size == (16, 8)


def test_generate_video_writes_mp4_when_available(tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    model = _tiny_model()
    path = generate_video(
        model,
        "VEXNOVA",
        tmp_path / "clip.mp4",
        frames=2,
        fps=4,
        seed=11,
        rows=2,
        cols=4,
        scale=8,
        palette="gray",
    )
    assert path.is_file()
    reader = imageio.get_reader(str(path))
    try:
        assert reader.count_frames() == 2
        frame = reader.get_data(0)
        assert frame.shape[:2] == (16, 32)
    finally:
        reader.close()


def test_generate_video_rejects_unknown_extension(tmp_path):
    model = _tiny_model()
    with pytest.raises(ValueError):
        generate_video(model, "VEXNOVA", tmp_path / "clip.xyz", frames=1, rows=2, cols=4, scale=2)


def test_generate_video_rejects_bad_frame_count(tmp_path):
    model = _tiny_model()
    with pytest.raises(ValueError):
        generate_video(model, "VEXNOVA", tmp_path / "clip.gif", frames=0, rows=2, cols=4, scale=2)
