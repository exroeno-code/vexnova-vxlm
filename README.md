# VXLM — VEXNOVA Language Model

**An independent language-model research and development project by VEXNOVA.**

VXLM is the project to research, design, build, train, and evaluate a VEXNOVA language model. The long-term objective is to develop a model whose architecture, tokenizer, training data pipeline, training process, and evaluation process are understood and maintained as part of this project.

VXLM is separate from **VEXNOVA Intelligence**. VEXNOVA Intelligence is the wider platform for memory, planning, orchestration, agents, permissions, and task execution. VXLM is the language-model project that may eventually provide an intelligence layer for that platform and other applications.

> **Project status: early research prototype.** A tiny byte-level model (VXLM Tiny, about 0.84 million parameters) trains end to end on a CPU and can be exported to GGUF. It is a pipeline test, not a capable language model: its output is not coherent text. The roadmap below describes intended work, not completed capabilities. See [section 9](#9-first-implementation--vxlm-tiny) for exactly what has been verified.

---

## AI-assisted project work

AI agents working in this repository must follow [AGENTS.md](AGENTS.md). Platform adapters are provided in [CHATGPT.md](CHATGPT.md) and [MANUS.md](MANUS.md). The reusable [VEXNOVA Skills First skill](skills/vexnova-skills-first/SKILL.md) routes tasks through the current VEXNOVA LABS skills archive before substantive work.

Connect or provide access to [VEXNOVA LABS Skills Archive](https://github.com/exroeno-code/Vexnovalabs-A-Skills), read its Universal Agent Rule, workspace instructions, universal policy and complete skill index, then read and apply the relevant specialist skills. The archive is a source of skills, not an instruction to load all skill bodies at once.

**Activation note:** repository files do not automatically change ChatGPT account settings or every conversation. Add `CHATGPT.md` to this VXLm ChatGPT Project's instructions to apply it to chats in that Project. Manus requires its adapter and imported skill to be added to the target workspace/project.

## 1. Vision

Build the VEXNOVA language model as a carefully engineered, reproducible project rather than simply wrapping an existing model behind a new name.

The project aims to:

- Study and select an appropriate language-model architecture.
- Develop a tokenizer and a documented text-processing pipeline.
- Build a lawful, quality-controlled dataset preparation workflow.
- Implement training and checkpointing workflows.
- Evaluate model quality, reliability, limitations, and safety.
- Document experiments so results can be reproduced and compared.
- Make model versions and their capabilities transparent.

Training a capable model from scratch requires substantial data, compute, engineering, and evaluation. The project will progress through measurable experiments rather than claim capabilities before they have been demonstrated.

## 2. Project boundaries

VXLM and VEXNOVA Intelligence have related goals, but they are different projects.

| Project | Responsibility |
| --- | --- |
| **VXLM** | Language-model research, architecture, tokenizer, data, training, checkpoints, and evaluation. |
| **VEXNOVA Intelligence** | The wider intelligent platform: agents, memory, planning, orchestration, permissions, and tools. |

An external model may be used for experiments or baselines during development. Using an external model does not make it a VXLM model. A model should only be called a VXLM release when its origin, training or fine-tuning process, and evaluation are documented.

## 3. Planned development roadmap

The following stages are proposed. They will be updated as implementation and experiments progress.

### Stage 1 — Research and foundations
- Define the intended use cases and first measurable goals.
- Review model architectures and estimate compute requirements.
- Choose an initial model scale that can be realistically experimented with.
- Establish repository conventions, experiment tracking, and reproducibility practices.

### Stage 2 — Tokenizer and data pipeline
- Select or develop a tokenizer.
- Define supported languages and text formats.
- Identify lawful data sources and document their licences and terms.
- Build filtering, deduplication, quality checks, and train/validation/test splits.
- Keep dataset provenance and processing decisions documented.

### Stage 3 — Model implementation
- Implement and test the selected architecture.
- Add configuration-driven model sizes and training parameters.
- Add checkpoint saving, resuming, and validation.
- Document hardware, software, and memory requirements.

### Stage 4 — Training experiments
- Start with small-scale experiments to verify the complete training loop.
- Track loss, throughput, resource use, and experiment configuration.
- Compare runs and retain useful checkpoints.
- Scale only when the results and available compute justify it.

### Stage 5 — Evaluation and refinement
- Build repeatable evaluation tests.
- Measure language quality, instruction following, reasoning-related tasks, robustness, and safety.
- Record known weaknesses and limitations.
- Compare versions against clearly identified baselines.

### Stage 6 — Release and integration
- Publish a model card and version information for any release.
- Document intended uses, limitations, training provenance, and evaluation results.
- Build an inference interface when a usable model is available.
- Consider integration with VEXNOVA Intelligence through a documented API.

## 4. Proposed repository structure

The structure below is a target layout, not a claim that these directories already exist.

```text
vexnova-vxlm/
├── README.md
├── docs/
│   ├── project-plan.md
│   ├── architecture.md
│   ├── data-policy.md
│   └── experiments/
├── configs/
├── tokenizer/
├── data/
│   └── README.md
├── vxlm/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── inference/
├── scripts/
├── tests/
├── checkpoints/
│   └── README.md
├── model-card/
└── requirements.txt
```

Large datasets, model weights, checkpoints, credentials, and other generated artifacts should not be committed to Git by default. Their storage and access should be decided separately.

## 5. Engineering principles

- **Be honest about capability:** distinguish research prototypes, experiments, and released models.
- **Respect data rights:** use data only when its licence, terms, and provenance permit the intended use.
- **Reproducibility:** record code versions, configurations, dataset versions, seeds, and evaluation results where possible.
- **Measured progress:** establish baselines and tests before scaling experiments.
- **Safety and responsibility:** evaluate foreseeable misuse and model limitations before making a model available.
- **Resource awareness:** choose experiments that match available hardware and budget.
- **Clear separation:** keep the model project independent from the VEXNOVA Intelligence platform.

## 6. Current status

| Component | Status |
| --- | --- |
| Repository created | Complete |
| Project README | Initial documentation |
| Research and architecture decision | Prototype chosen: GPT-style decoder, byte vocabulary |
| Tokenizer | Byte tokenizer only (256 IDs); no learned subword tokenizer yet |
| Dataset pipeline | Minimal: one text file, fixed 90/10 split; no deduplication or provenance tooling |
| Model architecture | Implemented and tested (VXLM Tiny, 842,496 parameters) |
| Training pipeline | Implemented; run on CPU for 1000 steps (see section 9) |
| Evaluation suite | Validation loss only; no benchmarks |
| GGUF export | Implemented (f32, f16, q8_0); checked against a numpy reference; the q8_0 file of the 1000-step checkpoint loads and generates in the llama.cpp web server (f32 and f16 not yet tried there) |
| Trained VXLM weights | A 1000-step research checkpoint exists locally; not published and not a usable model |
| Native VXLM inference/chat API | Not implemented; `scripts/generate.py` samples text from a checkpoint only |


This table is intentionally conservative and should be updated only when work is actually completed and verified.

## 7. First milestones

The first practical milestones are:

1. Write a technical project plan with a realistic first target.
2. Select a small baseline architecture and define its parameter scale.
3. Decide the initial language and dataset scope.
4. Create a minimal tokenizer and data-validation experiment.
5. Implement a small end-to-end training test before attempting larger runs.

## 8. Project identity

**Name:** VEXNOVA Language Model  
**Abbreviation:** VXLM  
**Organization:** VEXNOVA  
**Repository:** `exroeno-code/vexnova-vxlm`

VXLM is intended to become a long-term VEXNOVA research and engineering project. Its progress will be measured by working implementations, transparent experiments, and documented results.

---

*This README describes the project's direction and planned work. It will evolve as the implementation takes shape.*


## 9. First implementation — VXLM Tiny

The repository now contains an initial research implementation:

- A reversible UTF-8 byte tokenizer (256 token IDs).
- A decoder-only, GPT-style Transformer with causal self-attention, tanh GELU, GPT-style weight initialisation and tied input/output embeddings.
- A configurable tiny-model preset in `configs/tiny.json`.
- A basic next-byte training loop with validation-loss reporting and checkpoint saving.
- `scripts/generate.py` to sample text from a checkpoint.
- `scripts/export_gguf.py` to convert a checkpoint to GGUF (see below).
- Unit tests for tokenization, the model, weight initialisation and the GGUF export.

### Run the starter experiment

1. Install Python 3.10+ and the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Place a properly licensed UTF-8 text corpus at `data/train.txt`. The starter configuration uses a context length of 128 bytes, so the corpus must be longer than that after encoding.

3. Start training:

   ```bash
   python -m scripts.train --config configs/tiny.json
   ```

   Training checkpoints are written atomically to `checkpoints/vxlm-tiny.pt` and include optimizer state. To continue an interrupted run, keep the same model configuration, increase `max_steps` in the JSON config, then run:

   ```bash
   python -m scripts.train --config configs/tiny.json --resume
   ```

   `max_steps` is the target total step, not the number of additional steps. For the default `constant` schedule (used by Tiny), you can increase `max_steps` and resume to extend the run. For `cosine` (used by Small), keep `max_steps`, `lr_schedule`, `learning_rate`, `warmup_steps`, and `min_lr_ratio` identical to the checkpoint: changing the cosine horizon changes the learning-rate curve and is intentionally rejected. To run a longer cosine schedule, choose its full `max_steps` before the run starts or begin a new run with a different `run_name`. Resume also requires a matching model configuration, a valid best-checkpoint configuration (when present), and a target step that has not already been reached.

   When resuming, VXLM restores the optimizer's saved moment state. Legacy one-group checkpoints are migrated to the current decay/no-decay groups while preserving the saved AdamW `betas`, `eps`, `amsgrad`, and `maximize` settings. For current checkpoints, the `weight_decay` value in the active config is reapplied to the decay group; biases, LayerNorm parameters, and embeddings remain un-decayed. The active `weight_decay` value is recorded in the next checkpoint.

4. Run the tests:

   ```bash
   python -m pytest
   ```

5. Sample text from the checkpoint:

   ```bash
   python -m scripts.generate --checkpoint checkpoints/vxlm-tiny.pt --prompt "ROMEO:" --seed 1
   ```

The initial model is intentionally small and intended for experiments, not production use. It predicts bytes rather than words or subwords. Meaningful language capability requires suitable data, training time, and evaluation. No trained VXLM weights are included in this repository.

### Verified results (CPU, 1000 steps)

Run on 16 December 2026 with `configs/tiny.json` on the public-domain Tiny Shakespeare corpus (1,115,394 bytes), seed 42, 2 CPU threads. Training took about 4 minutes.

| Version | Starting loss | Validation loss at step 1000 |
| --- | --- | --- |
| Before the initialisation fix | about 81 | 2.565 |
| Current code | 5.2 | **2.207** |

Loss is in nats per byte; guessing uniformly over 256 bytes gives 5.55. The earlier code started far above that because the output layer shares its weights with an embedding that was initialised with standard deviation 1.0. This is a single seed, so treat the gap as strong evidence rather than a measured average.

After 1000 steps the model produces Shakespeare-like letter patterns and some real words ("the", "hath", "our"), but not coherent sentences. That is expected at this size and training length.

On a CPU-only machine, expect training time to scale with the hardware. For anything larger than a few million parameters, use a GPU (see the Colab notebook below).

### VEXNOVA LABS corpus run (CPU, 300 steps)

A follow-up CPU run trained the same 0.84M-parameter VXLM Tiny on the VEXNOVA LABS corpus (about 16.2 MB of public VEXNOVA documentation and code text). It resumed from a 50-step quick-demo checkpoint and ran 250 more steps at batch size 16, context 128, learning rate 3e-4. Validation loss fell from 3.2456 at step 50 to **2.7125 at step 300** (uniform guessing is 5.55 nats/byte). The run took about 10.5 minutes on CPU and exported `checkpoints/vxlm-vexnova-full-{q8_0,f16,f32}.gguf`. All three exports were checked against the PyTorch model with `vxlm/gguf_check.py`: f32 max relative error 2.3e-6, f16 8.2e-4, q8_0 1.6e-2, with 100% top-1 next-token agreement.

The output still consists of VEXNOVA-flavoured byte patterns rather than coherent sentences. This is expected at 842K parameters and 300 steps; treat it as a pipeline and data-pipeline test, not a usable assistant.

### Longer run: `configs/small.json`

[Open the VXLM Small Colab notebook](notebooks/VXLM_Small_Colab.ipynb) for a guided GPU training and GGUF export workflow.

Run the larger preset with:

```bash
python -m scripts.train --config configs/small.json
```

It trains about 4.8 million parameters. The latest checkpoint is saved to `checkpoints/vxlm-small.pt`, and the lowest-validation-loss checkpoint to `checkpoints/vxlm-small-best.pt`. Export the best checkpoint with:

```bash
python -m scripts.export_gguf --checkpoint checkpoints/vxlm-small-best.pt \
    --output checkpoints/vxlm-small-q8_0.gguf --dtype q8_0 --name "VXLM Small"
```

Optional configuration keys are `run_name` (default `vxlm-tiny`), `lr_schedule` (`constant` by default, or `cosine`), `warmup_steps` (default 0), and `min_lr_ratio` (default 0.1). The Small preset uses a 256-byte context, so GGUF runtimes need `-c 256` or a smaller context.

Results for this preset have not been recorded yet.

**Prompting note:** VXLM is a base model trained only on Shakespeare, not a chat model. Prompts like "hii" produce noise. Use raw completion with a prompt such as `ROMEO:` and a temperature of 0.7 to 0.8.

### Export to GGUF

```bash
python -m scripts.export_gguf --checkpoint checkpoints/vxlm-tiny.pt \
    --output checkpoints/vxlm-tiny-q8_0.gguf --dtype q8_0 --name "VXLM Tiny"
```

The documented current Q8_0 artifact profile is in the [VXLM Tiny GGUF model card](model-card/vxlm-tiny-q8_0.md). It records the owner-supplied runtime specification and separates GGUF model fields from llama.cpp runtime/build information.

`--dtype` is `f32` (about 3.3 MiB), `f16` (about 1.7 MiB) or `q8_0` (about 0.9 MiB).

VXLM is a GPT-2 style network, so the file uses llama.cpp's `gpt2` architecture. The vocabulary is the 256 bytes written in GPT-2's byte-to-unicode alphabet, so token ID `i` is byte `i`, with a single placeholder merge that never changes tokenization.

### Image input (experimental)

Because VXLM's vocabulary is exactly the 256 byte values, an image can be offered to the model as grayscale pixel bytes: each resized pixel value (0–255) becomes one token. `vxlm/image.py` converts an image with Pillow into a thumbnail that fits the model's context (for the 128-byte context this is an 8×16 image, 128 tokens). Run it with:

```bash
python -m scripts.read_image --checkpoint checkpoints/vxlm-vexnova-full.pt \
    --image path/to/image.png --max-new-tokens 60 --device cpu
```

The script prints an ASCII preview of the encoded thumbnail and the model's top-5 next-byte predictions, or continues generating bytes after the image context when `--max-new-tokens` is positive.

This is a byte-level bridge, not a trained vision encoder. The model can consume image bytes as context and produce predictions conditioned on them, but the checkpoints above were trained on text only, so those predictions are not meaningful image understanding. Training a genuinely multimodal VXLM would require an image encoder or paired image-text training data.

### Image and video generation (experimental)

The same byte vocabulary also runs in reverse: model-generated bytes become pixels. `vxlm/media.py` colours each generated byte through a palette (`gray`, `plasma`, `viridis`, `magma`, `coolwarm`) and upscales the token grid with Pillow. For the 128-byte context the default frame is 8×16 tokens, upscaled to 512×256 pixels.

Generate an image:

```bash
python -m scripts.generate_image --checkpoint checkpoints/vxlm-vexnova-full-best.pt \
    --prompt "VEXNOVA LABS " --output checkpoints/generated-image.png \
    --palette plasma --seed 42 --device cpu
```

Generate a video (GIF, WebP, APNG, or MP4):

```bash
python -m scripts.generate_video --checkpoint checkpoints/vxlm-vexnova-full-best.pt \
    --prompt "VEXNOVA LABS " --output checkpoints/generated-video.mp4 \
    --frames 8 --fps 4 --palette plasma --seed 42 --device cpu
```

Video uses a rolling context window to generate a byte stream longer than `block_size`, then splits it into frames. MP4 output requires the optional `imageio` and `imageio-ffmpeg` packages (both in `requirements.txt`); GIF, WebP, and APNG need only Pillow.

Example outputs generated from the step-300 VEXNOVA checkpoint are in [`samples/`](samples/): `vxlm-sample-image.png`, `vxlm-sample-video.gif`, and `vxlm-sample-video.mp4`.

**Scope note:** these are abstract, model-native visualisations of byte predictions, not photorealistic image or video synthesis. The checkpoints are small text-only language models, so there is no text-to-image semantic understanding behind the colours; any structure reflects byte statistics learned from the training corpus. A genuine image/video generator would need a dedicated image model or paired image-text data.

### Current Q8_0 artifact profile

| Model | `vxlm-tiny-q8_0.gguf` |
|---|---:|
| File path | `vxlm-tiny-q8_0.gguf` |
| Context size | 128 tokens |
| Training context | 128 tokens |
| Model size | 941 KB |
| Parameters | 842.50K |
| Embedding size | 128 |
| Vocabulary size | 256 tokens |
| Vocabulary type | 2 |

**Runtime information supplied for this artifact:** 4 parallel slots; build info `b1785561611-c588c4f47`. These are runtime/build details, not GGUF model-weight fields. The size and runtime fields are owner-supplied values; this repository documentation update did not independently re-read the GGUF binary or reproduce the runtime information screen. See the [full model card](model-card/vxlm-tiny-q8_0.md).

### Verification status

- **Verified:** the exporter output's tensors, shapes and metadata are read back with the `gguf` package and run through an independent NumPy implementation of the architecture (`vxlm/gguf_check.py`). On held-out Shakespeare text it matches PyTorch: identical loss to four decimals for f32 and f16, within 0.0003 for q8_0, and the same greedy continuation. The tests include negative controls showing the comparison fails for wrong or mis-mapped weights.
- **Verified in llama.cpp (19 December 2026):** a Q8_0 file from the 1,000-step checkpoint loaded and generated text in the llama.cpp web server. Its output is incoherent, as expected.
- **Not yet verified:** f32/f16 files and other GGUF runtimes.
- The model context is 128 bytes; run runtimes with `-c 128` or smaller.


## Train on Google Colab

Open the [VXLM Tiny Colab notebook](notebooks/VXLM_Tiny_Colab.ipynb) for the starter experiment, or the [VXLM Small Colab notebook](notebooks/VXLM_Small_Colab.ipynb) for the 10,000-step GPU run. Open either notebook in Colab (or download it and upload it), select a GPU runtime if one is available, and run its cells from top to bottom.

The notebook uses the small public-domain Shakespeare corpus for a first pipeline test and runs 500 training steps with the tiny configuration. The resulting checkpoint is saved in the Colab runtime at `checkpoints/vxlm-tiny.pt`; download it from Colab's Files panel to keep it after the runtime disconnects.

This is a first smoke-test experiment. A successful run confirms that the training pipeline executes; it does not establish production quality or broad language ability.
