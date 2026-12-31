
<p align="center">
  <img src="assets/banner.png" alt="VXLM Tiny — Independent byte-level language model R&D prototype" width="100%" />
</p>

<h1 align="center">VXLM Tiny</h1>

<p align="center">
  <strong>Independent GPT-style byte-level language model R&amp;D prototype by Vexnova Labs.</strong><br />
  PyTorch · Causal Transformer · Reversible UTF-8 Byte Tokenizer · GGUF Export
</p>

<p align="center">
  <a href="docs/">Docs</a> ·
  <a href="model-card/">Model Card</a> ·
  <a href="notebooks/">Colab Notebooks</a> ·
  <a href="samples/">Samples</a>
</p>

---

## Overview

**VXLM** (Vexnova Language Model) is an independent language-model research prototype built by Vexnova Labs. It is separate from **VEXNOVA Intelligence** (the broader platform covering memory, planning, orchestration, agents, permissions, and tools).

**Status:** Early research prototype. `VXLM Tiny` is designed to be small, transparent, reproducible, and trainable end-to-end on CPU—with direct export to GGUF for inference testing in `llama.cpp`.

## Architecture (`VXLM Tiny`)

- **Parameters:** `842,496` (~0.84M)
- **Model Family:** GPT-style decoder-only Transformer
- **Tokenizer:** Reversible UTF-8 byte tokenizer (`256` token IDs)
- **Blocks:** Causal self-attention, tanh GELU activation, GPT-style weight initialization, tied input/output embeddings
- **Configs:**
  - `configs/tiny.json` — ~0.84M params, context `128`, constant learning rate
  - `configs/small.json` — ~4.8M params, context `256`, cosine learning rate *(results not yet recorded)*

### GGUF Export Footprint

| Quantization | Approximate Size |
|---|---|
| `f32` | ~3.3 MiB |
| `f16` | ~1.7 MiB |
| `q8_0` | ~0.9 MiB (941 KB) |

## Verified CPU Training Results

| Run | Setup | Result | Notes |
|---|---|---|---|
| **Tiny Shakespeare** *(Dec 16, 2026)* | 1,000 steps, seed `42`, 2 CPU threads, ~4 min | Val loss `2.207` (down from `5.2` start; `2.565` prior to init fix) | Uniform guessing over 256 bytes = `5.55` nats/byte. |
| **Vexnova Labs Corpus** | 300 steps, ~16.2 MB text, batch `16`, ctx `128`, lr `3e-4`, ~10.5 min | Val loss `3.2456` (step 50) → `2.7125` (step 300) | Exported `checkpoints/vxlm-vexnova-full-{q8_0,f16,f32}.gguf`. |
| **GGUF Verification** *(Dec 19, 2026)* | Checked vs. NumPy ref (`vxlm/gguf_check.py`) | `q8_0` loaded & generated in `llama.cpp` web server | Output incoherent, as expected for model scale and step count. |

## Quick Start

Install dependencies from `requirements.txt` (includes optional `imageio` and `imageio-ffmpeg` for MP4 sample export), then run:

```bash
# Train (supports --resume)
python -m scripts.train --config configs/tiny.json

# Generate text
python -m scripts.generate

# Export to GGUF
python -m scripts.export_gguf

# Verify GGUF export
python verify_gguf.py
```

### Experimental Media Modules

- **Byte-level image input:** `vxlm/image.py` via `python -m scripts.read_image`
- **Abstract image/video output:** `vxlm/media.py` via `python -m scripts.generate_image` and `python -m scripts.generate_video`
- **Generated samples:** `samples/vxlm-sample-image.png`, `samples/vxlm-sample-video.gif`, `samples/vxlm-sample-video.mp4`

### Notebooks

Google Colab notebooks in `notebooks/` cover:
- **Tiny:** 500-step smoke test
- **Small:** 10,000-step GPU run

## Roadmap

1. Research & foundations
2. Tokenizer & data pipeline
3. Model implementation
4. Training experiments
5. Evaluation & refinement
6. Release & integration

## Repository Structure

```text
vxlm/            Core model, tokenizer, GGUF check, image & media modules
configs/         Model hyperparameters (tiny.json, small.json)
scripts/         Training, generation, export, and media scripts
checkpoints/     Saved model checkpoints and exported GGUF files
notebooks/       Colab training notebooks
samples/         Sample image, GIF, and MP4 outputs
model-card/      Model documentation
tests/           Test suite
docs/            Research notes and guides
```

---

## AI Agent Workflow

All AI agents and delegated workers must read and follow [`AGENTS.md`](./AGENTS.md) before substantive work, including adapters in `CHATGPT.md` and `MANUS.md` and the local `skills/vexnova-skills-first` guide.

---

<p align="center">
  <strong>Vexnova Labs</strong> · <a href="https://vexnovalabs.vercel.app">vexnovalabs.vercel.app</a><br />
  <em>Engineering intelligence for a world beyond limits.</em>
</p>
