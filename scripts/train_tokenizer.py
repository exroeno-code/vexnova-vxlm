#!/usr/bin/env python3
"""
Train a BPE tokenizer for VXLM using tokenizers library (Rust, fast).
"""
import os
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

VOCAB_SIZE = 8192  # 8K tokens - good balance for small models
DATA_PATH = Path(__file__).parent.parent / "data" / "train_public_domain.txt"
OUTPUT_DIR = Path(__file__).parent.parent / "tokenizer"

def main():
    print(f"Training BPE tokenizer (vocab={VOCAB_SIZE})...")
    print(f"Data: {DATA_PATH}")
    
    if not DATA_PATH.exists():
        print("Run fetch_training_data.py first!")
        return
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize BPE tokenizer with byte-level pre-tokenization
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    
    # Trainer
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
        min_frequency=2,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
    )
    
    # Train
    tokenizer.train([str(DATA_PATH)], trainer)
    
    # Save
    tokenizer.save(str(OUTPUT_DIR / "tokenizer.json"))
    
    # Also save as vocab.txt + merges.txt for compatibility
    vocab = tokenizer.get_vocab()
    with open(OUTPUT_DIR / "vocab.txt", 'w', encoding='utf-8') as f:
        for token, idx in sorted(vocab.items(), key=lambda x: x[1]):
            f.write(f"{token} {idx}\n")
    
    # Test
    test_text = "VEXNOVA LABS builds AI systems."
    encoding = tokenizer.encode(test_text)
    print(f"\nTest: '{test_text}'")
    print(f"  Tokens: {encoding.tokens}")
    print(f"  IDs: {encoding.ids}")
    print(f"  Decoded: {tokenizer.decode(encoding.ids)}")
    print(f"\n✓ Tokenizer saved to {OUTPUT_DIR}/")
    print(f"  Vocab size: {tokenizer.get_vocab_size()}")

if __name__ == "__main__":
    main()