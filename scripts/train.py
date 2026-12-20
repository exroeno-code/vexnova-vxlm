"""Train VXLM on a UTF-8 corpus, with safe checkpoint resumption."""
import argparse
import json
import math
from pathlib import Path
import torch
from vxlm.config import ModelConfig
from vxlm.data import get_batch, load_tokens
from vxlm.device import resolve_device
from vxlm.model import VXLM
from vxlm.schedule import get_lr

def _validate_settings(settings: dict) -> None:
    required = ("seed","device","data_path","output_dir","batch_size","block_size","max_steps","eval_interval","eval_batches","learning_rate","weight_decay","n_embd","n_head","n_layer","dropout")
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"Missing training configuration keys: {', '.join(missing)}")
    for key in ("batch_size","block_size","max_steps","eval_interval","eval_batches"):
        value = settings[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key, minimum in (("learning_rate", 0.0), ("weight_decay", 0.0)):
        value = settings[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if value < minimum or (key == "learning_rate" and value == 0):
            raise ValueError(f"{key} must be {'greater than zero' if key == 'learning_rate' else 'non-negative'}")
    if not isinstance(settings["seed"], int) or isinstance(settings["seed"], bool):
        raise ValueError("seed must be an integer")
    if not isinstance(settings["device"], str) or not settings["device"].strip():
        raise ValueError("device must be a non-empty device name")

    run_name = settings.get("run_name", "vxlm-tiny")
    if (not isinstance(run_name, str) or not run_name.strip() or run_name in (".", "..")
            or "/" in run_name or "\\" in run_name):
        raise ValueError("run_name must be a non-empty filename component without path separators")
    lr_schedule = settings.get("lr_schedule", "constant")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    warmup_steps = settings.get("warmup_steps", 0)
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")
    if warmup_steps >= settings["max_steps"]:
        raise ValueError("warmup_steps must be smaller than max_steps")
    min_lr_ratio = settings.get("min_lr_ratio", 0.1)
    if (not isinstance(min_lr_ratio, (int, float)) or isinstance(min_lr_ratio, bool)
            or not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1):
        raise ValueError("min_lr_ratio must be a finite number between 0 and 1")

    ModelConfig(block_size=settings["block_size"], n_embd=settings["n_embd"], n_head=settings["n_head"], n_layer=settings["n_layer"], dropout=settings["dropout"])

def configure_optimizer(model: VXLM, learning_rate: float, weight_decay: float) -> torch.optim.AdamW:
    """Build GPT-style AdamW groups: decay Linear weights, not biases/norms/embeddings."""
    embedding_parameter_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
        for parameter in module.parameters(recurse=False)
    }
    decay_parameter_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
        and module.weight is not None
        and id(module.weight) not in embedding_parameter_ids
    }
    decay_parameters = []
    no_decay_parameters = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in decay_parameter_ids:
            decay_parameters.append(parameter)
        else:
            no_decay_parameters.append(parameter)

    return torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )


def _restore_optimizer_state(
    optimizer: torch.optim.AdamW, saved_state: dict, model: VXLM
) -> None:
    """Restore current optimizer state, migrating legacy single-group checkpoints."""
    saved_groups = saved_state.get("param_groups", [])
    if len(saved_groups) == len(optimizer.param_groups):
        configured_weight_decays = [
            group["weight_decay"] for group in optimizer.param_groups
        ]
        optimizer.load_state_dict(saved_state)
        # The current config is authoritative for weight decay. Loading an
        # optimizer state restores saved param-group values, so reapply the
        # current decay policy after restoring the moment state.
        for group, weight_decay in zip(
            optimizer.param_groups, configured_weight_decays
        ):
            group["weight_decay"] = weight_decay
        return

    # Older VXLM checkpoints used one AdamW group for every parameter. Transfer
    # the moment state by model parameter order while retaining the new groups'
    # weight-decay policy. Preserve state-dependent AdamW settings so the saved
    # moments continue with the same beta, epsilon, and AMSGrad semantics.
    if len(saved_groups) == 1 and len(optimizer.param_groups) == 2:
        legacy_group = saved_groups[0]
        for setting in ("betas", "eps", "amsgrad", "maximize"):
            if setting in legacy_group:
                optimizer.defaults[setting] = legacy_group[setting]
                for group in optimizer.param_groups:
                    group[setting] = legacy_group[setting]

        saved_parameter_ids = legacy_group.get("params", [])
        parameters = list(model.parameters())
        if len(saved_parameter_ids) != len(parameters):
            raise ValueError(
                "Legacy optimizer checkpoint parameter count does not match the model"
            )
        saved_slots = saved_state.get("state", {})
        for parameter, saved_id in zip(parameters, saved_parameter_ids):
            slot = saved_slots.get(saved_id)
            if slot is None:
                continue
            optimizer.state[parameter] = {
                key: value.to(parameter.device)
                if torch.is_tensor(value) and value.ndim > 0
                else value
                for key, value in slot.items()
            }
        return

    raise ValueError(
        "Checkpoint optimizer parameter groups are incompatible with this VXLM version"
    )


def evaluate(model, train_tokens, val_tokens, config, device):
    """Return mean train/validation loss over sampled batches."""
    was_training = model.training
    model.eval()
    results = {}
    with torch.no_grad():
        for name, tokens in (("train", train_tokens), ("val", val_tokens)):
            losses = []
            for _ in range(config["eval_batches"]):
                x, y = get_batch(tokens, config["batch_size"], config["block_size"], device)
                _, loss = model(x, y)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {name} loss during evaluation")
                losses.append(loss.item())
            results[name] = sum(losses) / len(losses)
    model.train(was_training)
    return results

def save_checkpoint(path: Path, model, optimizer, step: int, model_config, metrics, seed: int, training_config: dict | None = None):
    """Write atomically so interruption cannot leave a partial checkpoint."""
    payload = {"format_version":2,"step":step,"model_state_dict":model.state_dict(),"model_config":model_config.__dict__,"optimizer_state_dict":optimizer.state_dict(),"metrics":metrics,"seed":seed,"torch_rng_state":torch.get_rng_state()}
    if training_config is not None:
        payload["training_config"] = training_config
    if torch.cuda.is_available():
        payload["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tiny.json")
    parser.add_argument("--resume", action="store_true", help="resume from <output_dir>/<run_name>.pt")
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    _validate_settings(settings)
    run_name = settings.get("run_name", "vxlm-tiny")
    lr_schedule = settings.get("lr_schedule", "constant")
    warmup_steps = settings.get("warmup_steps", 0)
    min_lr_ratio = settings.get("min_lr_ratio", 0.1)
    seed = settings["seed"]
    torch.manual_seed(seed)
    device = resolve_device(settings["device"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    tokens = load_tokens(settings["data_path"])
    split = int(0.9 * len(tokens))
    minimum = settings["block_size"] + 1
    if split < minimum or len(tokens) - split < minimum:
        raise ValueError(f"Training file is too short: both splits need at least {minimum} bytes")
    train_tokens, val_tokens = tokens[:split], tokens[split:]
    model_config = ModelConfig(block_size=settings["block_size"], n_embd=settings["n_embd"], n_head=settings["n_head"], n_layer=settings["n_layer"], dropout=settings["dropout"])
    model = VXLM(model_config).to(device)
    optimizer = configure_optimizer(model, settings["learning_rate"], settings["weight_decay"])
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{run_name}.pt"
    best_path = output_dir / f"{run_name}-best.pt"
    start_step = 0
    best_val = float("inf")
    best_step = 0
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_config") != model_config.__dict__:
            raise ValueError("Checkpoint model configuration does not match the current config")
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain optimizer state and cannot be resumed")
        saved_training_config = checkpoint.get("training_config")
        if saved_training_config is not None:
            current_training_config = {
                "lr_schedule": lr_schedule,
                "learning_rate": settings["learning_rate"],
                "max_steps": settings["max_steps"],
                "warmup_steps": warmup_steps,
                "min_lr_ratio": min_lr_ratio,
            }
            schedule_settings_changed = any(
                saved_training_config.get(key) != value
                for key, value in current_training_config.items()
            )
            if (
                saved_training_config.get("lr_schedule") == "cosine"
                or lr_schedule == "cosine"
            ) and schedule_settings_changed:
                raise ValueError(
                    "Learning-rate schedule settings differ from the checkpoint; "
                    "resume with the original schedule and max_steps"
                )
        _restore_optimizer_state(optimizer, checkpoint["optimizer_state_dict"], model)
        start_step = int(checkpoint["step"])
        if start_step < 0:
            raise ValueError("Checkpoint contains an invalid training step")
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_states" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        if start_step >= settings["max_steps"]:
            raise ValueError(f"Checkpoint is already at step {start_step}; max_steps is {settings['max_steps']}")
        if best_path.is_file():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
            if best_checkpoint.get("model_config") != model_config.__dict__:
                raise ValueError(
                    "Best checkpoint model configuration does not match the current config"
                )
            best_metrics = best_checkpoint.get("metrics", {})
            if "val" in best_metrics:
                best_val = best_metrics["val"]
                best_step = int(best_checkpoint["step"])
    training_config = {
        "lr_schedule": lr_schedule,
        "learning_rate": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "max_steps": settings["max_steps"],
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
    }
    print(f"Training VXLM on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}; starting step: {start_step}")
    for step in range(start_step + 1, settings["max_steps"] + 1):
        model.train()
        if lr_schedule == "cosine":
            lr = get_lr(step, settings["max_steps"], settings["learning_rate"], warmup_steps, min_lr_ratio)
        else:
            lr = settings["learning_rate"]
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_tokens, settings["batch_size"], settings["block_size"], device)
        _, loss = model(x, y)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == start_step + 1 or step % settings["eval_interval"] == 0 or step == settings["max_steps"]:
            metrics = evaluate(model, train_tokens, val_tokens, settings, device)
            print(f"step {step}: lr={lr:.2e}, train_loss={metrics['train']:.4f}, val_loss={metrics['val']:.4f}")
            save_checkpoint(checkpoint_path, model, optimizer, step, model_config, metrics, seed, training_config)
            if metrics["val"] < best_val:
                best_val, best_step = metrics["val"], step
                save_checkpoint(best_path, model, optimizer, step, model_config, metrics, seed, training_config)

    print(f"Best validation loss: {best_val:.4f} at step {best_step} (checkpoint: {best_path})")

if __name__ == "__main__":
    main()
