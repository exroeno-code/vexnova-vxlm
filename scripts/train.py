"""Train VXLM on a UTF-8 corpus, with provenance-checked checkpoint resumption."""
import argparse
import json
import math
from pathlib import Path
import torch
from vxlm.config import ModelConfig
from vxlm.data import get_batch, load_tokens
from vxlm.model import VXLM
from vxlm.provenance import build_run_metadata, validate_corpus, validate_resume_metadata
from vxlm.schedule import get_lr

ADAMW_BETAS = (0.9, 0.95)


def _validate_settings(settings: dict) -> None:
    if not isinstance(settings, dict):
        raise ValueError("Training configuration must be a JSON object")
    required = ("seed", "device", "data_path", "output_dir", "batch_size", "block_size", "max_steps", "eval_interval", "eval_batches", "learning_rate", "weight_decay", "n_embd", "n_head", "n_layer", "dropout")
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"Missing training configuration keys: {', '.join(missing)}")
    for key in ("batch_size", "block_size", "max_steps", "eval_interval", "eval_batches"):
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
    if "manifest_path" in settings and (not isinstance(settings["manifest_path"], str) or not settings["manifest_path"]):
        raise ValueError("manifest_path must be a non-empty path when provided")
    ModelConfig(block_size=settings["block_size"], n_embd=settings["n_embd"], n_head=settings["n_head"], n_layer=settings["n_layer"], dropout=settings["dropout"])


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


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


def build_optimizer(model: torch.nn.Module, settings: dict) -> torch.optim.AdamW:
    """Build AdamW with GPT-style betas and no decay on biases/norms/embeddings."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        lowered_name = name.lower()
        if (
            parameter.ndim < 2
            or "embedding" in lowered_name
            or "norm" in lowered_name
            or ".ln" in lowered_name
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": settings["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=settings["learning_rate"],
        betas=ADAMW_BETAS,
    )


def save_checkpoint(path: Path, model, optimizer, step: int, model_config, metrics, seed: int, training_config: dict, run_metadata: dict):
    """Write atomically so interruption cannot leave a partial checkpoint."""
    payload = {
        "format_version": 3,
        "step": step,
        "model_state_dict": model.state_dict(),
        "model_config": model_config.__dict__,
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "seed": seed,
        "training_config": training_config,
        "run_metadata": run_metadata,
        "torch_rng_state": torch.get_rng_state(),
    }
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
    config_path = Path(args.config)
    settings = json.loads(config_path.read_text(encoding="utf-8"))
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

    corpus_info = validate_corpus(settings["data_path"], settings.get("manifest_path"))
    tokens = load_tokens(settings["data_path"])
    split = int(0.9 * len(tokens))
    minimum = settings["block_size"] + 1
    if split < minimum or len(tokens) - split < minimum:
        raise ValueError(f"Training file is too short: both splits need at least {minimum} bytes")
    train_tokens, val_tokens = tokens[:split], tokens[split:]
    run_metadata = build_run_metadata(
        settings=settings,
        config_path=config_path,
        corpus_info=corpus_info,
        token_count=len(tokens),
        split_index=split,
        torch_version=str(torch.__version__),
        repo_root=Path(__file__).resolve().parents[1],
        device=str(device),
    )

    model_config = ModelConfig(block_size=settings["block_size"], n_embd=settings["n_embd"], n_head=settings["n_head"], n_layer=settings["n_layer"], dropout=settings["dropout"])
    model = VXLM(model_config).to(device)
    optimizer = build_optimizer(model, settings)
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
        validate_resume_metadata(checkpoint.get("run_metadata"), run_metadata)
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
            if (saved_training_config.get("lr_schedule") == "cosine" or lr_schedule == "cosine") and saved_training_config != current_training_config:
                raise ValueError(
                    "Learning-rate schedule settings differ from the checkpoint; "
                    "resume with the original schedule and max_steps"
                )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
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
                raise ValueError("Best checkpoint model configuration does not match the current config")
            validate_resume_metadata(best_checkpoint.get("run_metadata"), run_metadata)
            best_metrics = best_checkpoint.get("metrics", {})
            if "val" in best_metrics:
                best_val = best_metrics["val"]
                best_step = int(best_checkpoint["step"])
    training_config = {
        "lr_schedule": lr_schedule,
        "learning_rate": settings["learning_rate"],
        "max_steps": settings["max_steps"],
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
        "weight_decay": settings["weight_decay"],
        "optimizer_betas": list(ADAMW_BETAS),
    }
    print(f"Training VXLM on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}; starting step: {start_step}")
    print(f"Corpus: {corpus_info['corpus_bytes']} bytes; SHA-256: {corpus_info['corpus_sha256']}")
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
            save_checkpoint(checkpoint_path, model, optimizer, step, model_config, metrics, seed, training_config, run_metadata)
            if metrics["val"] < best_val:
                best_val, best_step = metrics["val"], step
                save_checkpoint(best_path, model, optimizer, step, model_config, metrics, seed, training_config, run_metadata)

    print(f"Best validation loss: {best_val:.4f} at step {best_step} (checkpoint: {best_path})")


if __name__ == "__main__":
    main()
