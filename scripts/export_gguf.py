"""Convert a trained VXLM checkpoint to a GGUF file."""

import argparse
from pathlib import Path

from vxlm.gguf_export import DTYPES, export_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/vxlm-tiny.pt")
    parser.add_argument("--output", default="checkpoints/vxlm-tiny-f32.gguf")
    parser.add_argument("--dtype", choices=DTYPES, default="f32")
    parser.add_argument("--name", default="VXLM Tiny")
    args = parser.parse_args()

    path = export_checkpoint(args.checkpoint, args.output, args.dtype, args.name)
    size_kb = Path(path).stat().st_size / 1024
    print(f"Wrote {path} ({size_kb:,.0f} KiB, {args.dtype})")


if __name__ == "__main__":
    main()
