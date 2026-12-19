import json
import subprocess
import sys

import torch


def _config(tmp_path, max_steps):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("VXLM research corpus. " * 200), encoding="utf-8")
    output = tmp_path / "checkpoints"
    config = {
        "seed": 7,
        "device": "cpu",
        "data_path": str(corpus),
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
