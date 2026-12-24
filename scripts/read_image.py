"""Read an image with VXLM: encode it as byte tokens and run the model.

VXLM's byte vocabulary lets an image be offered to the model as grayscale
pixel tokens (one pixel = one byte token). This script prints the encoded
image as ASCII art and either reports next-byte predictions or continues
generation from the image context.
"""

import argparse

import torch

from vxlm.device import resolve_device
from vxlm.gguf_export import load_checkpoint_model
from vxlm.image import image_tokens_for_model, tokens_to_ascii
from vxlm.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vxlm-tiny.pt")
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="generate this many bytes after the image")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device)

    tokens = image_tokens_for_model(args.image, model.config.block_size)
    print(f"Image tokens: {len(tokens)} (block size {model.config.block_size})")
    print("ASCII preview:")
    print(tokens_to_ascii(tokens))

    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    if args.max_new_tokens > 0:
        out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
        tokenizer = ByteTokenizer()
        print("\nGenerated continuation after the image context:")
        print(tokenizer.decode(out[0].tolist()[len(tokens):]))
    else:
        with torch.no_grad():
            logits, _ = model(idx)
        top = torch.topk(logits[0, -1], k=5)
        print("\nTop-5 next-byte predictions after the image:")
        for value, index in zip(top.values.tolist(), top.indices.tolist()):
            token = bytes([index]).decode("utf-8", errors="replace")
            print(f"  byte {index:3d} {token!r:8s} logit={value:.3f}")


if __name__ == "__main__":
    main()
