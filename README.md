# VXLM — VEXNOVA Language Model

**An independent language-model research and development project by VEXNOVA.**

VXLM is the project to research, design, build, train, and evaluate a VEXNOVA language model. The long-term objective is to develop a model whose architecture, tokenizer, training data pipeline, training process, and evaluation process are understood and maintained as part of this project.

VXLM is separate from **VEXNOVA Intelligence**. VEXNOVA Intelligence is the wider platform for memory, planning, orchestration, agents, permissions, and task execution. VXLM is the language-model project that may eventually provide an intelligence layer for that platform and other applications.

> **Project status: Initial setup.** This repository is currently a clean starting point. The model architecture, tokenizer, datasets, training pipeline, weights, and evaluation suite have not yet been implemented or published here. The roadmap below describes intended work, not completed capabilities.

---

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
| Research and architecture decision | Pending |
| Tokenizer | Not implemented |
| Dataset pipeline | Not implemented |
| Model architecture | Not implemented |
| Training pipeline | Not implemented |
| Evaluation suite | Not implemented |
| Trained VXLM weights | Not available |
| Inference API | Not implemented |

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
- A decoder-only, GPT-style Transformer with causal self-attention.
- A configurable tiny-model preset in `configs/tiny.json`.
- A basic next-byte training loop with validation-loss reporting and checkpoint saving.
- Initial unit tests for tokenization, model output, and context-length validation.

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

4. Run the tests (install `pytest` first if needed):

   ```bash
   python -m pytest
   ```

The initial model is intentionally small and intended for experiments, not production use. It predicts bytes rather than words or subwords. Its output may initially look incoherent; meaningful language capability requires suitable data, training time, and evaluation. No trained VXLM weights are included in this repository yet.

This implementation has been committed as source code. It has not been executed in a verified training environment as part of this repository update.


## Train on Google Colab

Open the [VXLM Tiny Colab notebook](notebooks/VXLM_Tiny_Colab.ipynb) in GitHub, then choose **Open in Colab** (or download the notebook and upload it to Colab). Select a GPU runtime if one is available and run the cells from top to bottom.

The notebook uses the small public-domain Shakespeare corpus for a first pipeline test and runs 500 training steps with the tiny configuration. The resulting checkpoint is saved in the Colab runtime at `checkpoints/vxlm-tiny.pt`; download it from Colab's Files panel to keep it after the runtime disconnects.

This is a first smoke-test experiment. A successful run confirms that the training pipeline executes; it does not establish production quality or broad language ability.
