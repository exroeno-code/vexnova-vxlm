"""Continue VXLM training from quick-demo checkpoint and test."""
import torch
import math
import time
from pathlib import Path
from vxlm.config import ModelConfig
from vxlm.data import load_tokens, get_batch
from vxlm.model import VXLM
from vxlm.schedule import get_lr
from vxlm.gguf_export import export_model, byte_vocab

# ===== Configuration =====
# Resume from quick-demo and continue to a higher step count
RUN_NAME = "vxlm-vexnova-full"
TOTAL_STEPS = 300       # Train to 300 total steps (50 already done in quick-demo)
BATCH_SIZE = 16
BLOCK_SIZE = 128
LR = 0.0003
WEIGHT_DECAY = 0.1
EVAL_INTERVAL = 50
EVAL_BATCHES = 4
DATA_PATH = "data/train.txt"
OUTPUT_DIR = Path("checkpoints")

device = "cpu"
torch.manual_seed(42)

# Load data
tokens = load_tokens(DATA_PATH)
split = int(0.9 * len(tokens))
train_tokens, val_tokens = tokens[:split], tokens[split:]
print(f"Data: {len(train_tokens):,} train tokens, {len(val_tokens):,} val tokens")

# Load previous checkpoint
prev_path = OUTPUT_DIR / "quick-demo.pt"
if prev_path.exists():
    prev = torch.load(prev_path, map_location="cpu", weights_only=True)
    model_config = ModelConfig(**prev["model_config"])
    model = VXLM(model_config)
    model.load_state_dict(prev["model_state_dict"])
    start_step = int(prev["step"])
    best_val = prev.get("metrics", {}).get("val", float("inf"))
    print(f"Resuming from {prev_path} at step {start_step} (val={best_val:.4f})")
else:
    model_config = ModelConfig(block_size=BLOCK_SIZE, n_embd=128, n_head=4, n_layer=4, dropout=0.1)
    model = VXLM(model_config)
    start_step = 0
    best_val = float("inf")
    print("Starting fresh (no previous checkpoint)")

model = model.to(device)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
    betas=(0.9, 0.95),
    weight_decay=WEIGHT_DECAY,
)

checkpoint_path = OUTPUT_DIR / f"{RUN_NAME}.pt"
best_path = OUTPUT_DIR / f"{RUN_NAME}-best.pt"
best_step = start_step

print(f"Continuing training on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Training from step {start_step} to {TOTAL_STEPS}")

def evaluate():
    model.eval()
    train_losses, val_losses = [], []
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x_t, y_t = get_batch(train_tokens, BATCH_SIZE, BLOCK_SIZE, device)
            _, l_t = model(x_t, y_t)
            train_losses.append(l_t.item())
            x_v, y_v = get_batch(val_tokens, BATCH_SIZE, BLOCK_SIZE, device)
            _, l_v = model(x_v, y_v)
            val_losses.append(l_v.item())
    return sum(train_losses)/len(train_losses), sum(val_losses)/len(val_losses)

t0 = time.time()
for step in range(start_step + 1, TOTAL_STEPS + 1):
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = LR
    x, y = get_batch(train_tokens, BATCH_SIZE, BLOCK_SIZE, device)
    _, loss = model(x, y)
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss at step {step}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 10 == 0 or step == TOTAL_STEPS:
        elapsed = time.time() - t0
        print(f"  step {step}/{TOTAL_STEPS}: loss={loss.item():.4f} ({elapsed:.1f}s)")

    if step % EVAL_INTERVAL == 0 or step == TOTAL_STEPS:
        train_loss, val_loss = evaluate()
        print(f"step {step}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        payload = {
            "format_version": 2,
            "step": step,
            "model_state_dict": model.state_dict(),
            "model_config": model_config.__dict__,
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": {"train": train_loss, "val": val_loss},
            "seed": 42,
            "torch_rng_state": torch.get_rng_state(),
        }
        tmp = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        try:
            torch.save(payload, tmp)
            tmp.replace(checkpoint_path)
        finally:
            if tmp.exists():
                tmp.unlink()
        if val_loss < best_val:
            best_val, best_step = val_loss, step
            tmp = best_path.with_name(best_path.name + ".tmp")
            try:
                torch.save(payload, tmp)
                tmp.replace(best_path)
            finally:
                if tmp.exists():
                    tmp.unlink()

print(f"\nBest validation loss: {best_val:.4f} at step {best_step}")

# ===== Export to GGUF =====
print("\n=== Exporting to GGUF ===")
for dtype in ["q8_0", "f16", "f32"]:
    output_path = OUTPUT_DIR / f"{RUN_NAME}-{dtype}.gguf"
    export_model(model, str(output_path), dtype=dtype, name="VXLM Tiny")
    size_kb = output_path.stat().st_size / 1024
    print(f"✓ {dtype}: {output_path.name} ({size_kb:,.0f} KiB)")

# ===== Generate sample text =====
print("\n=== Generating sample text ===")
from vxlm.tokenizer import ByteTokenizer
tokenizer = ByteTokenizer()
model.eval()
prompt = "VEXNOVA LABS "
prompt_ids = tokenizer.encode(prompt)
idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
with torch.no_grad():
    out = model.generate(idx, max_new_tokens=120, temperature=0.8, top_k=40)
text = tokenizer.decode(out[0].tolist())
print(repr(text))

print("\n=== Done! ===")
