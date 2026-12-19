import json
import hashlib
import subprocess
import sys

import pytest
import torch

from scripts.train import _validate_settings


def _config(tmp_path, max_steps):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("VXLM research corpus. " * 200), encoding="utf-8")
    corpus_bytes = corpus.read_bytes()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "corpus_name": "Synthetic VXLM test fixture",
        "source": "Generated in test_training.py",
        "license": "Test fixture; not for distribution",
        "permitted_use": "Automated test only",
        "retrieved_at_utc": "2026-01-01T00:00:00+00:00",
        "languages": ["English-like synthetic text"],
        "processing_steps": ["Repeated fixed test string"],
        "known_limitations": ["Synthetic fixture, not a real training corpus"],
        "content_bytes": len(corpus_bytes),
        "content_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
    }), encoding="utf-8")
    output = tmp_path / "checkpoints"
    config = {
        "seed": 7,
        "device": "cpu",
        "data_path": str(corpus),
        "manifest_path": str(manifest),
        "output_dir": str(output),
        "batch_size": 2,
        "block_size": 8,
        "max_steps": max_steps,
        "eval_interval": 1,
        "eval_batches": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "n_embd": 16,
        "n_head": 2,
        "n_layer": 1,
        "dropout": 0.0,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, output / "vxlm-tiny.pt"


def _run(config_path, *extra):
    return subprocess.run(
        [sys.executable, "-m", "scripts.train", "--config", str(config_path), *extra],
        check=True,
        capture_output=True,
        text=True,
    )


def test_training_checkpoint_can_resume(tmp_path):
    config_path, checkpoint_path = _config(tmp_path, max_steps=2)
    _run(config_path)
    first = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert first["step"] == 2
    assert "optimizer_state_dict" in first
    assert first["format_version"] == 3
    assert first["run_metadata"]["data"]["corpus_sha256"] == hashlib.sha256(
        (tmp_path / "corpus.txt").read_bytes()
    ).hexdigest()
    assert first["run_metadata"]["source"]["python_source_sha256"]

    config_path, _ = _config(tmp_path, max_steps=3)
    _run(config_path, "--resume")
    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert resumed["step"] == 3


def test_resume_requires_an_existing_checkpoint(tmp_path):
    config_path, _ = _config(tmp_path, max_steps=2)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.train", "--config", str(config_path), "--resume"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Cannot resume: checkpoint not found" in result.stderr


def _valid_settings():
    return {
        "seed": 7,
        "device": "cpu",
        "data_path": "data/train.txt",
        "output_dir": "checkpoints",
        "batch_size": 2,
        "block_size": 8,
        "max_steps": 100,
        "eval_interval": 10,
        "eval_batches": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "n_embd": 16,
        "n_head": 2,
        "n_layer": 1,
        "dropout": 0.0,
    }


def test_optional_training_settings_have_safe_defaults():
    _validate_settings(_valid_settings())


def test_optional_training_settings_reject_invalid_values():
    cases = [
        ({"lr_schedule": "linear"}, "lr_schedule"),
        ({"warmup_steps": -1}, "warmup_steps"),
        ({"warmup_steps": 100}, "warmup_steps"),
        ({"min_lr_ratio": -0.01}, "min_lr_ratio"),
        ({"min_lr_ratio": 1.01}, "min_lr_ratio"),
        ({"min_lr_ratio": float("nan")}, "min_lr_ratio"),
        ({"run_name": "../escape"}, "run_name"),
        ({"run_name": ""}, "run_name"),
        ({"learning_rate": float("inf")}, "learning_rate"),
        ({"weight_decay": float("nan")}, "weight_decay"),
    ]
    for change, message in cases:
        settings = _valid_settings()
        settings.update(change)
        with pytest.raises(ValueError, match=message):
            _validate_settings(settings)


def test_cosine_resume_schedule_settings_are_recorded(tmp_path):
    config_path, checkpoint_path = _config(tmp_path, max_steps=2)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update({"lr_schedule": "cosine", "warmup_steps": 0, "min_lr_ratio": 0.1})
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _run(config_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert saved["training_config"]["lr_schedule"] == "cosine"
    assert saved["training_config"]["max_steps"] == 2

    config["max_steps"] = 3
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.train", "--config", str(config_path), "--resume"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Learning-rate schedule settings differ" in result.stderr
