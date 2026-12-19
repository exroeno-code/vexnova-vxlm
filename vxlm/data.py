"""Loading and batching utilities for byte-level VXLM experiments."""
from pathlib import Path

import torch
from torch import Tensor


def load_tokens(path: str | Path) -> Tensor:
    """Read a UTF-8 corpus as byte IDs without normalizing newline bytes."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Training data file not found: {source}")
    raw = source.read_bytes()
    # Keep the input contract (valid UTF-8 text) while preserving the exact
    # byte sequence, including CRLF versus LF line endings.
    raw.decode("utf-8")
    if len(raw) < 2:
        raise ValueError("Training text must contain at least two UTF-8 bytes")
    # The byte tokenizer's IDs are exactly the byte values 0..255. A writable
    # buffer lets torch keep a one-byte-per-token view rather than int64 IDs.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

def get_batch(tokens: Tensor, batch_size: int, block_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Sample next-byte prediction batches from a one-dimensional token tensor."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if len(tokens) < block_size + 1:
        raise ValueError(f"Dataset has {len(tokens)} tokens; need at least block_size + 1 ({block_size + 1})")
    # A corpus of exactly block_size + 1 tokens has one valid start: zero.
    starts = torch.randint(len(tokens) - block_size, (batch_size,))
    x = torch.stack([tokens[i:i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1:i + block_size + 1] for i in starts])
    # Embeddings and cross_entropy expect integer indices/targets (long).
    return x.to(device=device, dtype=torch.long), y.to(device=device, dtype=torch.long)
