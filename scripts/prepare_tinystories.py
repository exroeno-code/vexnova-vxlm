"""Create a reproducible, deduplicated TinyStories sample and provenance manifest."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

MARKER = b"<|endoftext|>"
DEFAULT_SOURCE = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    "5485261731eaac25dd8e5ebbc3839d0a9870b185/TinyStories-train.txt"
)
DATASET_CARD = "https://huggingface.co/datasets/roneneldan/TinyStories"


def iter_stories(path: str | Path):
    """Yield non-empty, UTF-8 story records separated by the official marker."""
    pending: list[bytes] = []
    with Path(path).open("rb") as stream:
        for line in stream:
            if line.rstrip(b"\r\n") == MARKER:
                story = b"".join(pending).strip()
                pending.clear()
                if story:
                    story.decode("utf-8", errors="strict")
                    yield story
            else:
                pending.append(line)
    story = b"".join(pending).strip()
    if story:
        story.decode("utf-8", errors="strict")
        yield story


def sample_unique_stories(
    input_path: str | Path, sample_count: int, seed: int
) -> tuple[list[bytes], dict[str, int]]:
    """Uniformly reservoir-sample unique records in one streaming pass."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    seen: set[bytes] = set()
    reservoir: list[bytes] = []
    records = duplicates = 0
    for story in iter_stories(input_path):
        records += 1
        digest = hashlib.sha256(story).digest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        unique_index = len(seen) - 1
        if unique_index < sample_count:
            reservoir.append(story)
        else:
            replacement = rng.randrange(unique_index + 1)
            if replacement < sample_count:
                reservoir[replacement] = story

    rng.shuffle(reservoir)
    return reservoir, {
        "source_records": records,
        "unique_records": len(seen),
        "exact_duplicates_removed": duplicates,
        "selected_records": len(reservoir),
    }


def build_corpus_bytes(stories: list[bytes]) -> bytes:
    """Join complete records with the dataset's visible end-of-text marker."""
    if not stories:
        raise ValueError("No valid stories were selected")
    separator = b"\n" + MARKER + b"\n"
    return separator.join(stories) + separator


def create_sample(
    input_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    sample_count: int = 10_000,
    seed: int = 42,
    source: str = DEFAULT_SOURCE,
) -> dict:
    """Write a sampled corpus and manifest, returning selection/integrity data."""
    output = Path(output_path)
    manifest = Path(manifest_path)
    if Path(input_path).resolve() in (output.resolve(), manifest.resolve()):
        raise ValueError("Input source must differ from output and manifest paths")

    stories, stats = sample_unique_stories(input_path, sample_count, seed)
    corpus = build_corpus_bytes(stories)
    corpus.decode("utf-8", errors="strict")
    digest = hashlib.sha256(corpus).hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.name + ".tmp")
    temporary_manifest = manifest.with_name(manifest.name + ".tmp")
    try:
        temporary_output.write_bytes(corpus)
        temporary_output.replace(output)
        manifest_data = {
            "schema_version": 1,
            "corpus_name": f"TinyStories train sample ({len(stories)} stories)",
            "source": source,
            "license": "CDLA-Sharing-1.0 (as stated on the dataset card)",
            "permitted_use": (
                "Computational use for model training; review the dataset license and "
                "applicable terms before distributing corpus or model artifacts."
            ),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "languages": ["English"],
            "processing_steps": [
                "Used the official TinyStories-train.txt at the immutable source revision in source.",
                "Parsed complete records separated by the literal <|endoftext|> marker.",
                "Removed exact duplicate records by SHA-256 of stripped UTF-8 story bytes.",
                f"Uniform reservoir sample of up to {sample_count} unique stories; seed={seed}.",
                "Shuffled the selected complete records with the same seeded PRNG.",
                "Joined records with the literal <|endoftext|> marker and UTF-8 encoded the result.",
            ],
            "known_limitations": [
                "The dataset card describes synthetically generated English short stories using GPT-3.5 and GPT-4.",
                "This is a seeded subset, not the full dataset; it is limited to simple children's stories.",
                "Only exact duplicate story bytes are removed; near-duplicates are not detected.",
                "The trainer applies a contiguous byte-stream 90/10 split, not document-level train/validation/test splits.",
                "The manifest records stated provenance and does not independently verify legal rights or license compliance.",
            ],
            "content_bytes": len(corpus),
            "content_sha256": digest,
        }
        temporary_manifest.write_text(
            json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_manifest.replace(manifest)
    finally:
        for temporary in (temporary_output, temporary_manifest):
            if temporary.exists():
                temporary.unlink()

    return {**stats, "content_bytes": len(corpus), "content_sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Downloaded official training split")
    parser.add_argument("--output", default="data/train.txt")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--sample-stories", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    args = parser.parse_args()

    result = create_sample(
        args.input,
        args.output,
        args.manifest,
        sample_count=args.sample_stories,
        seed=args.seed,
        source=args.source,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
