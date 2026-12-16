"""Train the first small VXLM model on a UTF-8 text file."""

import argparse
import json
import random
from pathlib import Path

import torch

from vxlm.config import ModelConfig
from vxlm.data import get_batch, load_tokens
from vxlm.model import VXLM


def evaluate(model, train_tokens, val_tokens, config, device):
    model.eval()
    results = {}
    with torch.no_grad():
        for name, tokens in (("train", train_tokens), ("val", val_tokens)):
            losses = []
            for _ in range(config["eval_batches"]):
                x, y = get_batch(tokens, config["batch_size"], config["block_size"], device)
                _, loss = model(x, y)
                losses.append(loss.item())
            results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tiny.json")
    args = parser.parse_args()

    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = settings["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    device_name = settings["device"]
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    tokens = load_tokens(settings["data_path"])
    split = int(0.9 * len(tokens))
    if split <= settings["block_size"] or len(tokens) - split <= settings["block_size"]:
        raise ValueError("Training file is too short for the configured block_size")

    train_tokens, val_tokens = tokens[:split], tokens[split:]
    model_config = ModelConfig(
        block_size=settings["block_size"],
        n_embd=settings["n_embd"],
        n_head=settings["n_head"],
        n_layer=settings["n_layer"],
        dropout=settings["dropout"],
    )
    model = VXLM(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training VXLM on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    for step in range(1, settings["max_steps"] + 1):
        x, y = get_batch(train_tokens, settings["batch_size"], settings["block_size"], device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % settings["eval_interval"] == 0 or step == settings["max_steps"]:
            metrics = evaluate(model, train_tokens, val_tokens, settings, device)
            print(f"step {step}: train_loss={metrics['train']:.4f}, val_loss={metrics['val']:.4f}")
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.__dict__,
                    "metrics": metrics,
                    "seed": seed,
                },
                output_dir / "vxlm-tiny.pt",
            )


if __name__ == "__main__":
    main()
