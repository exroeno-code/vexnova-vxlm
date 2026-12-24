"""Image-to-byte-token encoding for VXLM's 256-token byte vocabulary.

VXLM's vocabulary has exactly 256 tokens where token ID ``i`` is byte ``i``.
An image can therefore be offered to the model as a fixed-size sequence of
grayscale pixels: each pixel value (0-255) is one byte token. VXLM Tiny's
128-byte context fits an 8x16 pixel thumbnail exactly.

This is a deliberately simple research bridge, not a vision encoder: the
model consumes image bytes as ordinary context. Whether it produces useful
image-conditioned predictions depends on training data and is not claimed.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

# VXLM Tiny's block_size is 128, so an 8x16 grayscale thumbnail is one full
# context. Wider contexts can use larger thumbnails.
DEFAULT_COLUMNS = 8
DEFAULT_ROWS = 16


def load_image_tokens(
    path: str | Path,
    columns: int = DEFAULT_COLUMNS,
    rows: int = DEFAULT_ROWS,
    max_tokens: int | None = None,
) -> list[int]:
    """Load an image as a row-major list of grayscale byte token IDs.

    The image is converted to grayscale and resized to ``columns`` x ``rows``
    pixels. Each pixel becomes one token ID (0-255).
    """
    if columns <= 0 or rows <= 0:
        raise ValueError("columns and rows must be positive integers")
    with Image.open(path) as image:
        gray = image.convert("L").resize((columns, rows), Image.Resampling.BILINEAR)
        tokens = list(gray.tobytes())
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    return tokens


def image_tokens_for_model(
    path: str | Path,
    block_size: int,
    columns: int | None = None,
    rows: int | None = None,
) -> list[int]:
    """Return image tokens that fit ``block_size`` for a VXLM model.

    For the default 128-byte context this is an 8x16 thumbnail (128 tokens).
    For other context sizes, the closest matching thumbnail is used and
    truncated to ``block_size``.
    """
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if columns is None or rows is None:
        # Default to a portrait thumbnail close to 1:2 aspect ratio:
        # 128-byte context -> 16 rows x 8 columns = 128 tokens.
        rows = max(1, round((block_size * 2) ** 0.5))
        columns = max(1, block_size // rows)
    tokens = load_image_tokens(path, columns=columns, rows=rows or 1)
    return tokens[:block_size]


def tokens_to_ascii(tokens: list[int], columns: int = DEFAULT_COLUMNS) -> str:
    """Render grayscale byte tokens as ASCII art for inspection."""
    ramp = " .:-=+*#%@"
    lines = []
    for start in range(0, len(tokens), columns):
        line = "".join(ramp[min(9, token * 10 // 256)] for token in tokens[start : start + columns])
        lines.append(line)
    return "\n".join(lines)
