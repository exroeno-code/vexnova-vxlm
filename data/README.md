# VXLM training data

Place a UTF-8 plain-text training corpus at `data/train.txt` to use the starter
training configuration. Before training, copy `data/manifest.example.json` to
`data/manifest.json` and fill in the corpus's verified provenance and integrity
fields. The local manifest and corpus are ignored by Git; do not commit them by
default.

The manifest is a JSON object with `schema_version`, `corpus_name`, `source`,
`license`, `permitted_use`, `retrieved_at_utc`, `languages`,
`processing_steps`, `known_limitations`, `content_bytes`, and
`content_sha256`. `retrieved_at_utc` must be an ISO-8601 timestamp with an
explicit UTC timezone (`Z` or `+00:00`). The last two fields must describe the exact bytes of
`data/train.txt`; obtain them with `wc -c data/train.txt` and
`sha256sum data/train.txt`. Do not copy a guessed or stale hash. Validate before
training with:

```bash
python -m scripts.validate_corpus --corpus data/train.txt --manifest data/manifest.json
```

Training also validates the manifest and stores its digest, the raw corpus
digest and byte count, configuration digest, source-code fingerprint, Git
revision/dirty state, runtime versions, and split counts in each checkpoint.
The validator checks that the corpus is readable UTF-8 text, has no disallowed
control characters, and exactly matches the manifest's byte count and SHA-256.
It does **not** verify that a stated source, license, or permitted use is true;
that review remains a human responsibility.

Do not commit datasets by default. Before using any corpus, record its source,
licence, permitted uses, collection date, language, filtering steps, and known
limitations. Use only material whose terms permit the intended training use.
Remove personal or sensitive information where appropriate, and do not scrape
private accounts or restricted sources.

## TinyStories starter experiment

The repository includes a deterministic sampler for the official TinyStories
training split. The dataset card describes the corpus as GPT-3.5/GPT-4-generated
English stories and lists CDLA-Sharing-1.0. Review the dataset license and
applicable terms before distributing any corpus or model artifact. The sample
is a narrow story-generation experiment, not general-purpose language training.

Download the training file at the immutable revision recorded in the sampler,
then create the local 10,000-story sample and manifest:

```bash
curl -fL \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/5485261731eaac25dd8e5ebbc3839d0a9870b185/TinyStories-train.txt \
  -o /tmp/TinyStories-train.txt
python -m scripts.prepare_tinystories --input /tmp/TinyStories-train.txt \
  --sample-stories 10000 --seed 42
python -m scripts.validate_corpus --corpus data/train.txt --manifest data/manifest.json
```

The sampler streams the source, removes exact duplicate stories, reservoir-samples
complete records, and writes the selected corpus plus its exact byte count and
SHA-256. The raw source and generated corpus/manifest are local ignored files.
The experiment config is `configs/tinystories-tiny.json`; it retains the existing
tiny architecture and 1,000-step budget.

The first training script makes a deterministic contiguous 90/10 byte-stream
train/validation split. This is a research baseline, not a production-grade
data pipeline: it does not perform document-level deduplication, retain
document boundaries, or create a separate held-out test set. Avoid treating
this split as an independent generalization benchmark. Before scaling training,
the pipeline should be upgraded to document-level ingestion, deduplication,
and train/validation/test splits with recorded provenance.
