"""Check an exported GGUF file without any GGUF runtime.

``reference_logits`` reads the file back with the ``gguf`` package and runs a
small numpy implementation of the ``gpt2`` architecture (the same layout GGUF
runtimes use). Comparing its output with the PyTorch model proves that the
tensors were mapped, shaped and written correctly.

This is NOT a test against llama.cpp itself. Run the file in llama.cpp as well
before relying on it there.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np

from .gguf_export import byte_to_unicode


def _tensor(reader: gguf.GGUFReader, name: str) -> np.ndarray:
    for tensor in reader.tensors:
        if tensor.name == name:
            data = np.array(tensor.data)
            if tensor.tensor_type in (
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType.F16,
            ):
                return data.astype(np.float32)
            dequantized = gguf.quants.dequantize(data, tensor.tensor_type)
            return dequantized.reshape(tuple(int(d) for d in tensor.shape[::-1]))
    raise KeyError(f"tensor {name!r} not found in GGUF file")


def _meta(reader: gguf.GGUFReader, key: str):
    field = reader.get_field(key)
    if field is None:
        raise KeyError(f"metadata key {key!r} not found in GGUF file")
    return field.contents()


def _layer_norm(x, weight, bias, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def check_vocab(path: str | Path) -> None:
    """Assert token ID i is byte i in the file's vocabulary, with no gaps."""
    reader = gguf.GGUFReader(str(path))
    tokens = _meta(reader, "tokenizer.ggml.tokens")
    mapping = byte_to_unicode()
    if len(tokens) != 256:
        raise AssertionError(f"expected 256 tokens, found {len(tokens)}")
    for byte in range(256):
        if tokens[byte] != mapping[byte]:
            raise AssertionError(f"token {byte} is {tokens[byte]!r}, expected {mapping[byte]!r}")


def reference_logits(path: str | Path, token_ids: list[int]) -> np.ndarray:
    """Run the GGUF file's weights through a numpy GPT-2 forward pass."""
    reader = gguf.GGUFReader(str(path))
    arch = _meta(reader, "general.architecture")
    if arch != "gpt2":
        raise AssertionError(f"expected architecture 'gpt2', found {arch!r}")
    n_layer = int(_meta(reader, "gpt2.block_count"))
    n_head = int(_meta(reader, "gpt2.attention.head_count"))
    n_embd = int(_meta(reader, "gpt2.embedding_length"))
    n_ctx = int(_meta(reader, "gpt2.context_length"))
    eps = float(_meta(reader, "gpt2.attention.layer_norm_epsilon"))
    if len(token_ids) > n_ctx:
        raise ValueError(f"{len(token_ids)} tokens exceed the context length {n_ctx}")

    tok = _tensor(reader, "token_embd.weight")
    pos = _tensor(reader, "position_embd.weight")
    length = len(token_ids)
    head_dim = n_embd // n_head
    x = tok[np.array(token_ids)] + pos[:length]
    causal = np.triu(np.full((length, length), -np.inf, dtype=np.float32), k=1)

    for i in range(n_layer):
        g = f"blk.{i}"
        h = _layer_norm(
            x, _tensor(reader, f"{g}.attn_norm.weight"), _tensor(reader, f"{g}.attn_norm.bias"), eps
        )
        qkv = h @ _tensor(reader, f"{g}.attn_qkv.weight").T + _tensor(reader, f"{g}.attn_qkv.bias")
        q, k, v = np.split(qkv, 3, axis=-1)

        def heads(a):
            return a.reshape(length, n_head, head_dim).transpose(1, 0, 2)

        scores = heads(q) @ heads(k).transpose(0, 2, 1) / np.sqrt(head_dim) + causal
        attended = (_softmax(scores) @ heads(v)).transpose(1, 0, 2).reshape(length, n_embd)
        x = x + attended @ _tensor(reader, f"{g}.attn_output.weight").T + _tensor(
            reader, f"{g}.attn_output.bias"
        )
        h = _layer_norm(
            x, _tensor(reader, f"{g}.ffn_norm.weight"), _tensor(reader, f"{g}.ffn_norm.bias"), eps
        )
        up = _gelu_tanh(h @ _tensor(reader, f"{g}.ffn_up.weight").T + _tensor(reader, f"{g}.ffn_up.bias"))
        x = x + up @ _tensor(reader, f"{g}.ffn_down.weight").T + _tensor(reader, f"{g}.ffn_down.bias")

    x = _layer_norm(
        x, _tensor(reader, "output_norm.weight"), _tensor(reader, "output_norm.bias"), eps
    )
    return x @ tok.T  # tied output layer: logits use the token embedding matrix
