"""Quick VXLM training demonstration on CPU, then export to GGUF."""
import torch
import math
import time
from pathlib import Path
from vxlm.config import ModelConfig
from vxlm.data import load_tokens, get_batch
from vxlm.model import VXLM
from vxlm.schedule import get_lr
from vxlm.gguf_export import export_model, byte_vocab, LAYER_NORM_EPS

# ===== Training =====
torch.manual_seed(42)
device = 'cpu'

settings = {
    'seed': 42,
    'device': device,
    'data_path': 'data/train.txt',
    'output_dir': 'checkpoints',
    'batch_size': 16,
    'block_size': 128,
    'max_steps': 50,  # Quick demo
    'eval_interval': 10,
    'eval_batches': 4,
    'learning_rate': 0.0003,
    'weight_decay': 0.1,
    'n_embd': 128,
    'n_head': 4,
    'n_layer': 4,
    'dropout': 0.1,
    'run_name': 'quick-demo',
    'lr_schedule': 'constant',
    'warmup_steps': 0,
    'min_lr_ratio': 0.1,
}

# Validate required keys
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
if (not isinstance(run_name, str) or not run_name.strip() or run_name in (".", "..") or "/" in run_name or "\\" in run_name):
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

# Load data
tokens = load_tokens(settings['data_path'])
split = int(0.9 * len(tokens))
minimum = settings['block_size'] + 1
if split < minimum or len(tokens) - split < minimum:
    raise ValueError(f"Training file is too short: both splits need at least {minimum} bytes")
train_tokens, val_tokens = tokens[:split], tokens[split:]

model_config = ModelConfig(block_size=settings['block_size'], n_embd=settings['n_embd'], n_head=settings['n_head'], n_layer=settings['n_layer'], dropout=settings['dropout'])
model = VXLM(model_config).to(device)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=settings['learning_rate'],
    betas=(0.9, 0.95),
)

output_dir = Path(settings['output_dir'])
output_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = output_dir / f'{run_name}.pt'
best_path = output_dir / f'{run_name}-best.pt'

start_step = 0
best_val = float('inf')
best_step = 0

print(f"Training VXLM on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}; starting step: {start_step}")
print(f"Training data: {len(train_tokens)} tokens train, {len(val_tokens)} tokens val")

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
        # Evaluation
        model.eval()
        train_losses, val_losses = [], []
        with torch.no_grad():
            for _ in range(settings["eval_batches"]):
                x_t, y_t = get_batch(train_tokens, settings["batch_size"], settings["block_size"], device)
                _, l_t = model(x_t, y_t)
                train_losses.append(l_t.item())
                x_v, y_v = get_batch(val_tokens, settings["batch_size"], settings["block_size"], device)
                _, l_v = model(x_v, y_v)
                val_losses.append(l_v.item())
        metrics = {'train': sum(train_losses)/len(train_losses), 'val': sum(val_losses)/len(val_losses)}
        print(f"step {step}: lr={lr:.2e}, train_loss={metrics['train']:.4f}, val_loss={metrics['val']:.4f}")
        
        # Save checkpoint (atomic)
        payload = {
            "format_version": 2,
            "step": step,
            "model_state_dict": model.state_dict(),
            "model_config": model_config.__dict__,
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "seed": settings["seed"],
            "torch_rng_state": torch.get_rng_state(),
        }
        temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        try:
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        
        if metrics["val"] < best_val:
            best_val, best_step = metrics["val"], step
            # Save best checkpoint
            best_payload = payload.copy()
            best_temporary = best_path.with_name(best_path.name + ".tmp")
            try:
                torch.save(best_payload, best_temporary)
                best_temporary.replace(best_path)
            finally:
                if best_temporary.exists():
                    best_temporary.unlink()

print(f"\nBest validation loss: {best_val:.4f} at step {best_step}")

# ===== Export to GGUF =====
print("\n=== Exporting to GGUF ===")

# Load checkpoint back for export
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model = VXLM(ModelConfig(**checkpoint["model_config"]))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Export GGUF variants: q8_0, f16, f32
vocab = byte_vocab()

for dtype in ["q8_0", "f16", "f32"]:
    output_path = output_dir / f"{run_name}-{dtype}.gguf"
    export_model(model, str(output_path), dtype=dtype, name="VXLM Tiny")
    size_kb = output_path.stat().st_size / 1024
    print(f"✓ {dtype}: {output_path.name} ({size_kb:,.0f} KiB)")

print("\n=== Done! ===")
print(f"\nGenerated files in {output_dir}:")
for p in sorted(output_dir.glob("quick-demo*.gguf")):
    print(f"  {p.name}")
for p in sorted(output_dir.glob("quick-demo*.pt")):
    print(f"  {p.name}")
