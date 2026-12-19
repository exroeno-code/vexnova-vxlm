"""Generate text from a trained VXLM checkpoint."""

import argparse

import torch

from vxlm.device import resolve_device
from vxlm.gguf_export import load_checkpoint_model
from vxlm.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vxlm-tiny.pt")
    parser.add_argument("--prompt", default="\\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None, help="sample only from the top-k next-byte candidates")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device)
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
