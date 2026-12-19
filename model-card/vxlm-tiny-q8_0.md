# VXLM Tiny — GGUF Q8_0 Artifact Profile

**Artifact:** `vxlm-tiny-q8_0.gguf`  
**Model:** VXLM Tiny  
**Format / quantization:** GGUF / Q8_0  
**Profile edition:** 2026-12-19

## Model and file profile

| Field | Value |
|---|---:|
| Model | `vxlm-tiny-q8_0.gguf` |
| File path | `vxlm-tiny-q8_0.gguf` |
| Context size | 128 tokens |
| Training context | 128 tokens |
| Model size | 941 KB |
| Parameters | 842.50K |
| Embedding size | 128 |
| Vocabulary size | 256 tokens |
| Vocabulary type | 2 |

## Runtime profile

The following values were supplied from the llama.cpp runtime/model information display. They describe the reported runtime environment, not trainable model weights:

| Field | Value |
|---|---|
| Parallel slots | 4 |
| Build info | `b1785561611-c588c4f47` |

## Interpretation and boundaries

- The filename identifies the Q8_0 GGUF artifact.
- The 128-token context matches the Tiny preset's documented 128-byte context. VXLM uses a byte-level vocabulary, so token positions correspond to bytes in this tokenizer.
- The model contains approximately 842.50K parameters. The repository documents the corresponding implementation as 842,496 parameters.
- Vocabulary type is reproduced as reported by the supplied runtime information. It is not independently re-derived here from a llama.cpp metadata decoder.
- Parallel slots and build info are runtime settings/build identification, not GGUF model-weight properties.
- The 941 KB file size and the runtime-only values above are owner-supplied metadata. The binary artifact was not available in this repository checkout for an independent file-size or metadata re-read in this documentation change.

## Export command

From a trained Tiny checkpoint, export a Q8_0 artifact with:

```bash
python -m scripts.export_gguf \
  --checkpoint checkpoints/vxlm-tiny.pt \
  --output checkpoints/vxlm-tiny-q8_0.gguf \
  --dtype q8_0 \
  --name "VXLM Tiny"
```

The exporter also supports `f32` and `f16`. Their output sizes and runtime compatibility must be verified separately for each artifact.

## Repository verification notes

The VXLM README documents that the Q8_0 export of the 1,000-step research checkpoint loaded and generated text in the llama.cpp web server on 19 December 2026. It also states that the output is incoherent, as expected for this small research model and training run.

The independent NumPy comparison described in the README validates tensor mapping and numerical behavior against the PyTorch implementation. It is not a substitute for testing a specific exported file in the target llama.cpp build.

**Capability status:** research artifact only; not a capable general-purpose or company Q&A model. Use an authorized retrieval system and a capable instruction model for grounded VEXNOVA company answers until a VXLM version demonstrates those capabilities through evaluation.
