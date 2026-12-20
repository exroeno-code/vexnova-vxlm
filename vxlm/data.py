"""Loading and batching utilities for byte-level VXLM experiments."""
from pathlib import Path
import torch
from torch import Tensor

def load_tokens(path: str | Path) -> Tensor:
    """Read a UTF-8 corpus and return its byte-token IDs."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Training data file not found: {source}")
    raw = source.read_bytes()
    raw.decode("utf-8", errors="strict")
    if len(raw) < 2:
        raise ValueError("Training text must contain at least two UTF-8 bytes")
    # Byte IDs are their literal byte values; keep the corpus at 1 byte/token.
    # The bytearray gives frombuffer writable storage owned by the tensor.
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
    # Embedding and cross-entropy kernels expect int64 indices; cast only the
    # sampled minibatches so the full corpus stays compact in host memory.
    return x.to(device=device, dtype=torch.long), y.to(device=device, dtype=torch.long)
