import json
import subprocess
import sys

import pytest
import torch

from scripts.train import _restore_optimizer_state, _validate_settings, configure_optimizer
from vxlm.config import ModelConfig
from vxlm.model import VXLM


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
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["weight_decay"] = 0.05
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _run(config_path)

    first = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert first["step"] == 2
    assert "optimizer_state_dict" in first
    assert first["training_config"]["weight_decay"] == 0.05

    config["max_steps"] = 3
    config["weight_decay"] = 0.2
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _run(config_path, "--resume")

    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert resumed["step"] == 3
    assert resumed["training_config"]["weight_decay"] == 0.2
    assert [
        group["weight_decay"]
        for group in resumed["optimizer_state_dict"]["param_groups"]
    ] == [0.2, 0.0]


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


def test_cosine_resume_allows_weight_decay_config_change(tmp_path):
    config_path, checkpoint_path = _config(tmp_path, max_steps=2)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update({"lr_schedule": "cosine", "weight_decay": 0.05})
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _run(config_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["training_config"]["weight_decay"] == 0.05
    checkpoint["step"] = 1  # Simulate an interruption before the final step.
    torch.save(checkpoint, checkpoint_path)

    config["weight_decay"] = 0.2
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _run(config_path, "--resume")

    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert resumed["step"] == 2
    assert resumed["training_config"]["weight_decay"] == 0.2
    assert [
        group["weight_decay"]
        for group in resumed["optimizer_state_dict"]["param_groups"]
    ] == [0.2, 0.0]


def test_optimizer_decays_only_linear_weights_and_uses_gpt_betas():
    model = VXLM(ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1))
    optimizer = configure_optimizer(model, learning_rate=0.001, weight_decay=0.1)

    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    expected_decay_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and id(module.weight) not in embedding_ids
    }
    decay_group = next(group for group in optimizer.param_groups if group["weight_decay"] == 0.1)
    no_decay_group = next(group for group in optimizer.param_groups if group["weight_decay"] == 0.0)
    actual_decay_ids = {id(parameter) for parameter in decay_group["params"]}
    actual_no_decay_ids = {id(parameter) for parameter in no_decay_group["params"]}
    all_parameter_ids = {id(parameter) for parameter in model.parameters()}

    assert actual_decay_ids == expected_decay_ids
    assert actual_decay_ids.isdisjoint(actual_no_decay_ids)
    assert actual_decay_ids | actual_no_decay_ids == all_parameter_ids
    assert optimizer.defaults["betas"] == (0.9, 0.95)


def test_legacy_single_group_optimizer_state_migrates_on_resume():
    model = VXLM(ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0))
    legacy = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.1,
        betas=(0.9, 0.999),
        eps=1e-7,
        amsgrad=True,
        maximize=True,
    )
    tokens = torch.randint(0, 256, (2, 8))
    _, loss = model(tokens, tokens)
    loss.backward()
    legacy.step()

    optimizer = configure_optimizer(model, learning_rate=0.001, weight_decay=0.1)
    assert all(group["betas"] == (0.9, 0.95) for group in optimizer.param_groups)
    _restore_optimizer_state(optimizer, legacy.state_dict(), model)

    assert len(optimizer.state) == len(list(model.parameters()))
    assert all(group["betas"] == (0.9, 0.999) for group in optimizer.param_groups)
    assert all(group["eps"] == 1e-7 for group in optimizer.param_groups)
    assert all(group["amsgrad"] is True for group in optimizer.param_groups)
    assert all(group["maximize"] is True for group in optimizer.param_groups)


def test_resume_rejects_best_checkpoint_with_different_model_config(tmp_path):
    config_path, checkpoint_path = _config(tmp_path, max_steps=2)
    _run(config_path)
    best_path = checkpoint_path.with_name("vxlm-tiny-best.pt")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    best_checkpoint["model_config"]["n_embd"] = 32
    torch.save(best_checkpoint, best_path)

    config_path, _ = _config(tmp_path, max_steps=3)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.train", "--config", str(config_path), "--resume"],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Best checkpoint model configuration does not match" in result.stderr
