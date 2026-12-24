"""Generate an image from a VXLM checkpoint.

The model emits one byte per pixel; bytes are coloured through a palette and
upscaled. Outputs are abstract model visualisations, not photorealistic art.
"""

import argparse

from vxlm.device import resolve_device
from vxlm.gguf_export import load_checkpoint_model
from vxlm.media import PALETTES, generate_image, resolve_frame_shape


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vxlm-tiny.pt")
    parser.add_argument("--prompt", default="VEXNOVA LABS ")
    parser.add_argument("--output", default="checkpoints/generated-image.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--palette", choices=sorted(PALETTES), default="plasma")
    parser.add_argument("--scale", type=int, default=32, help="pixel size of each token cell")
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--cols", type=int, default=None)
    parser.add_argument("--blur", type=float, default=0.0, help="optional Gaussian blur radius")
    parser.add_argument("--no-smooth", action="store_true", help="use nearest-neighbour upscaling")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device)
    rows, cols = resolve_frame_shape(model.config.block_size, args.rows, args.cols)
    path = generate_image(
        model,
        args.prompt,
        args.output,
        seed=args.seed,
        palette=args.palette,
        scale=args.scale,
        temperature=args.temperature,
        top_k=args.top_k,
        rows=rows,
        cols=cols,
        smooth=not args.no_smooth,
        blur=args.blur,
    )
    print(
        f"Wrote {path} ({cols * args.scale}x{rows * args.scale} pixels, "
        f"{rows}x{cols} tokens, {args.palette} palette)"
    )


if __name__ == "__main__":
    main()
