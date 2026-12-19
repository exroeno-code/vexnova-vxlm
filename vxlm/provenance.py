"""Corpus provenance and reproducibility metadata for VXLM experiments."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
_REQUIRED_MANIFEST_FIELDS = (
    "corpus_name",
    "source",
    "license",
    "permitted_use",
    "retrieved_at_utc",
    "languages",
    "processing_steps",
    "known_limitations",
    "content_bytes",
    "content_sha256",
)
_RESUME_KEYS = (
    "seed",
    "batch_size",
    "block_size",
    "eval_interval",
    "eval_batches",
    "learning_rate",
    "lr_schedule",
    "warmup_steps",
    "min_lr_ratio",
    "weight_decay",
    "n_embd",
    "n_head",
    "n_layer",
    "dropout",
)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_corpus(corpus_path: str | Path, manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Validate UTF-8 corpus bytes against a required provenance manifest.

    The manifest documents provenance; it does not establish that a source's
    license or permitted-use statement is legally accurate.
    """
    corpus = Path(corpus_path)
    manifest_file = Path(manifest_path) if manifest_path else corpus.with_name("manifest.json")
    if not corpus.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus}")
    if not manifest_file.is_file():
        raise FileNotFoundError(
            f"Corpus manifest not found: {manifest_file}. Copy data/manifest.example.json, "
            "fill it with verified source/licensing details, and set the exact corpus byte count and SHA-256."
        )

    raw = corpus.read_bytes()
    if not raw:
        raise ValueError("Corpus must not be empty")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corpus is not valid UTF-8: {exc}") from exc
    if not text.strip():
        raise ValueError("Corpus must contain non-whitespace text")
    forbidden = sorted({
        f"U+{ord(ch):04X}"
        for ch in text
        if unicodedata.category(ch) == "Cc" and ch not in "\n\r\t"
    })
    if forbidden:
        raise ValueError(f"Corpus contains disallowed control characters: {', '.join(forbidden)}")

    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON manifest at {manifest_file}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Corpus manifest must be a JSON object")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"manifest schema_version must be {MANIFEST_SCHEMA_VERSION}")
    missing = [key for key in _REQUIRED_MANIFEST_FIELDS if key not in manifest]
    if missing:
        raise ValueError(f"Corpus manifest is missing required fields: {', '.join(missing)}")
    for key in _REQUIRED_MANIFEST_FIELDS[:5]:
        if not isinstance(manifest[key], str) or not manifest[key].strip():
            raise ValueError(f"manifest field {key!r} must be a non-empty string")
    timestamp = manifest["retrieved_at_utc"]
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("manifest field 'retrieved_at_utc' must be an ISO-8601 UTC timestamp") from exc
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() != timedelta(0):
        raise ValueError("manifest field 'retrieved_at_utc' must include the UTC timezone")
    for key in ("languages", "processing_steps", "known_limitations"):
        value = manifest[key]
        if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(f"manifest field {key!r} must be a non-empty list of non-empty strings")
    expected_bytes = manifest["content_bytes"]
    if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
        raise ValueError("manifest field 'content_bytes' must be a positive integer")
    expected_sha = manifest["content_sha256"]
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("manifest field 'content_sha256' must be a lowercase SHA-256 hex digest")

    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_bytes != len(raw):
        raise ValueError(f"Corpus byte count mismatch: manifest={expected_bytes}, actual={len(raw)}")
    if expected_sha != actual_sha:
        raise ValueError(f"Corpus SHA-256 mismatch: manifest={expected_sha}, actual={actual_sha}")

    return {
        "manifest": manifest,
        "manifest_path": manifest_file,
        "manifest_sha256": sha256_file(manifest_file),
        "corpus_path": corpus,
        "corpus_bytes": len(raw),
        "corpus_sha256": actual_sha,
        "decoded_characters": len(text),
    }


def _git_provenance(repo_root: Path) -> dict[str, Any]:
    """Return commit and dirty-state evidence where Git metadata is available."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _source_code_sha256(repo_root: Path) -> str:
    """Hash tracked and untracked Python source under the model and script dirs."""
    digest = hashlib.sha256()
    source_files = sorted(
        path
        for root in (repo_root / "vxlm", repo_root / "scripts")
        if root.is_dir()
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    for path in source_files:
        digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_run_metadata(
    *,
    settings: dict[str, Any],
    config_path: str | Path,
    corpus_info: dict[str, Any],
    token_count: int,
    split_index: int,
    torch_version: str,
    repo_root: str | Path,
    device: str,
) -> dict[str, Any]:
    """Build a portable, JSON-serializable record for a training checkpoint."""
    manifest = corpus_info["manifest"]
    return {
        "settings": dict(settings),
        "config_file": Path(config_path).name,
        "config_sha256": sha256_file(config_path),
        "source": {
            **_git_provenance(Path(repo_root)),
            "python_source_sha256": _source_code_sha256(Path(repo_root)),
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch_version,
            "device": device,
        },
        "data": {
            "corpus_file": Path(corpus_info["corpus_path"]).name,
            "corpus_bytes": corpus_info["corpus_bytes"],
            "corpus_sha256": corpus_info["corpus_sha256"],
            "decoded_characters": corpus_info["decoded_characters"],
            "manifest_file": Path(corpus_info["manifest_path"]).name,
            "manifest_sha256": corpus_info["manifest_sha256"],
            "manifest": manifest,
            "token_count": token_count,
            "split": {
                "method": "contiguous_byte_stream_90_10",
                "train_tokens": split_index,
                "validation_tokens": token_count - split_index,
            },
        },
    }


def validate_resume_metadata(previous: dict[str, Any] | None, current: dict[str, Any]) -> None:
    """Reject resumes when data provenance or training behavior changed."""
    if not isinstance(previous, dict):
        raise ValueError(
            "Checkpoint has no reproducibility metadata; legacy checkpoints cannot be "
            "resumed safely. Start a new run or use a checkpoint with run_metadata."
        )
    old_data = previous.get("data", {})
    new_data = current.get("data", {})
    for field in ("corpus_sha256", "manifest_sha256"):
        if old_data.get(field) != new_data.get(field):
            raise ValueError(f"Cannot resume: corpus provenance changed ({field})")
    if previous.get("source", {}).get("python_source_sha256") != current.get("source", {}).get("python_source_sha256"):
        raise ValueError("Cannot resume: Python source code changed since the checkpoint was saved")
    old_settings = previous.get("settings", {})
    new_settings = current.get("settings", {})
    defaults = {"lr_schedule": "constant", "warmup_steps": 0, "min_lr_ratio": 0.1}
    changed = []
    for key in _RESUME_KEYS:
        old_value = old_settings.get(key, defaults.get(key))
        new_value = new_settings.get(key, defaults.get(key))
        if old_value != new_value:
            changed.append(key)
    if changed:
        raise ValueError(
            "Cannot resume: training settings changed: " + ", ".join(changed)
        )
