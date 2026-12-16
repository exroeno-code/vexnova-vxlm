"""Export a VXLM model to GGUF using llama.cpp's ``gpt2`` architecture.

VXLM is a GPT-2 style decoder (learned absolute positions, LayerNorm, tanh GELU,
tied input/output embeddings), so it maps onto the ``gpt2`` architecture
without a custom runtime. The tokenizer is a byte-level BPE vocabulary with
exactly 256 entries and no real merges: token ID ``i`` is byte ``i``, written
with GPT-2's byte-to-unicode alphabet so GGUF tokenizers can round-trip it.

Only the standard library, numpy, torch and the ``gguf`` package are needed.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch

from .config import ModelConfig
from .model import VXLM

LAYER_NORM_EPS = 1e-5  # PyTorch's nn.LayerNorm default
DTYPES = ("f32", "f16", "q8_0")

_FILE_TYPES = {
    "f32": gguf.LlamaFileType.ALL_F32,
    "f16": gguf.LlamaFileType.MOSTLY_F16,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
}
_QTYPES = {
    "f32": gguf.GGMLQuantizationType.F32,
    "f16": gguf.GGMLQuantizationType.F16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
}


def byte_to_unicode() -> dict[int, str]:
    """GPT-2's reversible mapping from every byte to a printable character."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return {byte: chr(cp) for byte, cp in zip(printable, codepoints)}


def byte_vocab() -> list[str]:
    """The 256 vocabulary strings, indexed by token ID (= byte value)."""
    mapping = byte_to_unicode()
    return [mapping[i] for i in range(256)]


def _tensor_plan(dtype: str, array: np.ndarray, *, keep_f32: bool):
    """Return (data, raw_dtype) for one tensor, honouring the requested dtype."""
    if keep_f32 or array.ndim < 2 or dtype == "f32":
        return array.astype(np.float32), None
    if dtype == "f16":
        return array.astype(np.float16), None
    # q8_0 stores 32-value blocks along the last axis.
    if array.shape[-1] % 32 != 0:
        return array.astype(np.float16), None
    quantized = gguf.quants.quantize(array.astype(np.float32), _QTYPES["q8_0"])
    return quantized, _QTYPES["q8_0"]


def export_model(
    model: VXLM, output_path: str | Path, dtype: str = "f32", name: str = "VXLM Tiny"
) -> Path:
    """Write ``model`` to ``output_path`` as a GGUF file and return the path."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    config: ModelConfig = model.config
    if config.vocab_size != 256:
        raise ValueError("The GGUF exporter only supports the 256-entry byte vocabulary")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}

    writer = gguf.GGUFWriter(str(output_path), "gpt2")
    writer.add_name(name)
    writer.add_description(
        "VXLM: a small byte-level GPT-style language model trained from scratch by VEXNOVA."
    )
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.n_embd)
    writer.add_block_count(config.n_layer)
    writer.add_feed_forward_length(4 * config.n_embd)
    writer.add_head_count(config.n_head)
    writer.add_layer_norm_eps(LAYER_NORM_EPS)
    writer.add_file_type(_FILE_TYPES[dtype])

    vocab = byte_vocab()
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(vocab)
    writer.add_token_types([int(gguf.TokenType.NORMAL)] * len(vocab))
    # Byte-level BPE loaders expect a merges entry. This single merge (two NUL
    # bytes) produces a string that is not in the vocabulary, so it never changes
    # the tokenization: every byte stays its own token.
    writer.add_token_merges([f"{vocab[0]} {vocab[0]}"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    def put(gguf_name: str, array: np.ndarray, keep_f32: bool = False) -> None:
        data, raw_dtype = _tensor_plan(dtype, array, keep_f32=keep_f32)
        if raw_dtype is None:
            writer.add_tensor(gguf_name, data)
        else:
            writer.add_tensor(gguf_name, data, raw_dtype=raw_dtype)

    put("token_embd.weight", state["token_embedding.weight"])
    put("position_embd.weight", state["position_embedding.weight"], keep_f32=True)
    put("output_norm.weight", state["final_norm.weight"], keep_f32=True)
    put("output_norm.bias", state["final_norm.bias"], keep_f32=True)
    # lm_head shares token_embedding, so no separate output.weight is written.
    for i in range(config.n_layer):
        p = f"blocks.{i}"
        g = f"blk.{i}"
        put(f"{g}.attn_norm.weight", state[f"{p}.ln1.weight"], keep_f32=True)
        put(f"{g}.attn_norm.bias", state[f"{p}.ln1.bias"], keep_f32=True)
        put(f"{g}.attn_qkv.weight", state[f"{p}.attn.qkv.weight"])
        put(f"{g}.attn_qkv.bias", state[f"{p}.attn.qkv.bias"], keep_f32=True)
        put(f"{g}.attn_output.weight", state[f"{p}.attn.proj.weight"])
        put(f"{g}.attn_output.bias", state[f"{p}.attn.proj.bias"], keep_f32=True)
        put(f"{g}.ffn_norm.weight", state[f"{p}.ln2.weight"], keep_f32=True)
        put(f"{g}.ffn_norm.bias", state[f"{p}.ln2.bias"], keep_f32=True)
        put(f"{g}.ffn_up.weight", state[f"{p}.ff.net.0.weight"])
        put(f"{g}.ffn_up.bias", state[f"{p}.ff.net.0.bias"], keep_f32=True)
        put(f"{g}.ffn_down.weight", state[f"{p}.ff.net.2.weight"])
        put(f"{g}.ffn_down.bias", state[f"{p}.ff.net.2.bias"], keep_f32=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return output_path


def load_checkpoint_model(checkpoint_path: str | Path) -> VXLM:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    model = VXLM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    dtype: str = "f32",
    name: str = "VXLM Tiny",
) -> Path:
    """Convert a ``scripts/train.py`` checkpoint into a GGUF file."""
    return export_model(load_checkpoint_model(checkpoint_path), output_path, dtype, name)
