"""Validate a VXLM training corpus and its provenance manifest."""

import argparse

from vxlm.provenance import validate_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/train.txt")
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    result = validate_corpus(args.corpus, args.manifest)
    manifest = result["manifest"]
    print("Corpus validation: PASS")
    print(f"Corpus: {result['corpus_path'].name}")
    print(f"Bytes: {result['corpus_bytes']}")
    print(f"Decoded characters: {result['decoded_characters']}")
    print(f"SHA-256: {result['corpus_sha256']}")
    print(f"Corpus: {manifest['corpus_name']}")
    print(f"Source: {manifest['source']}")
    print(f"License: {manifest['license']}")
    print("Note: manifest statements are recorded, not independently verified for legal accuracy.")


if __name__ == "__main__":
    main()
