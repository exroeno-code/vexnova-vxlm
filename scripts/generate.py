"""Generate text from a trained VXLM checkpoint."""

import argparse

import torch

from vxlm.gguf_export import load_checkpoint_model
from vxlm.tokenizer import ByteTokenizer


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vxlm-tiny.pt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None, help="sample only from the top-k next-byte candidates")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", help="inference device (auto, cpu, cuda, etc.)")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device).eval()
    tokenizer = ByteTokenizer()
    prompt = tokenizer.encode(args.prompt)
    if not prompt:
        raise SystemExit("The prompt must not be empty.")
    if len(prompt) > model.config.block_size:
        print(
            f"Warning: prompt is {len(prompt)} bytes; only the last "
            f"{model.config.block_size} bytes are used as context."
        )
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
