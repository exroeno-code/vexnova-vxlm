from pathlib import Path

import torch
from torch import Tensor

from .tokenizer import ByteTokenizer


def load_tokens(path: str | Path) -> Tensor:
    text = Path(path).read_text(encoding="utf-8")
    if len(text.strip()) < 2:
        raise ValueError("Training text must contain at least two characters")
    encoded = ByteTokenizer().encode(text)
    if len(encoded) < 2:
        raise ValueError("Training text must contain at least two bytes")
    return torch.tensor(encoded, dtype=torch.long)


def get_batch(
    tokens: Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    if len(tokens) <= block_size + 1:
        raise ValueError(
            f"Dataset has {len(tokens)} tokens; need more than block_size + 1 ({block_size + 1})"
        )
    starts = torch.randint(len(tokens) - block_size, (batch_size,))
    x = torch.stack([tokens[i : i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
