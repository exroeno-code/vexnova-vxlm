"""Loading and batching utilities for byte-level VXLM experiments."""
from pathlib import Path
import torch
from torch import Tensor
from .tokenizer import ByteTokenizer

def load_tokens(path: str | Path) -> Tensor:
    """Read a UTF-8 corpus and return its byte-token IDs."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Training data file not found: {source}")
    # Decode bytes directly rather than using text-mode newline translation;
    # re-encoding this string must preserve the exact corpus byte stream.
    encoded = ByteTokenizer().encode(source.read_bytes().decode("utf-8", errors="strict"))
    if len(encoded) < 2:
        raise ValueError("Training text must contain at least two UTF-8 bytes")
    return torch.tensor(encoded, dtype=torch.long)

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
    return x.to(device), y.to(device)
