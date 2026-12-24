#!/usr/bin/env python3
"""
Fetch public domain training data for VXLM.
Sources: Project Gutenberg, Wikipedia, OpenWebText samples, Code (GitHub public domain).
"""
import os
import requests
import gzip
import json
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    # Project Gutenberg - top 100 English books
    "gutenberg_top100": "https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2",
    # Small sample for testing
    "shakespeare": "https://www.gutenberg.org/files/100/100-0.txt",  # Complete Shakespeare
    "bible_kjv": "https://www.gutenberg.org/files/10/10-0.txt",  # King James Bible
    "alice": "https://www.gutenberg.org/files/11/11-0.txt",  # Alice in Wonderland
    "sherlock": "https://www.gutenberg.org/files/1661/1661-0.txt",  # Sherlock Holmes
    "dracula": "https://www.gutenberg.org/files/345/345-0.txt",  # Dracula
    "frankenstein": "https://www.gutenberg.org/files/84/84-0.txt",  # Frankenstein
    "pride_prejudice": "https://www.gutenberg.org/files/1342/1342-0.txt",  # Pride & Prejudice
    "moby_dick": "https://www.gutenberg.org/files/2701/2701-0.txt",  # Moby Dick
    "war_peace": "https://www.gutenberg.org/files/2600/2600-0.txt",  # War and Peace
    "les_miserables": "https://www.gutenberg.org/files/135/135-0.txt",  # Les Misérables
}

def fetch_url(url: str, output_path: Path, desc: str = ""):
    """Download with progress bar."""
    if output_path.exists():
        print(f"✓ {output_path.name} already exists")
        return
    
    print(f"Downloading {desc}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total = int(response.headers.get('content-length', 0))
    with open(output_path, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

def clean_gutenberg(text: str) -> str:
    """Remove Project Gutenberg headers/footers."""
    lines = text.split('\n')
    start = 0
    end = len(lines)
    
    for i, line in enumerate(lines):
        if '*** START OF' in line.upper() or '***START OF' in line.upper():
            start = i + 1
            break
    
    for i in range(len(lines) - 1, -1, -1):
        if '*** END OF' in lines[i].upper() or '***END OF' in lines[i].upper():
            end = i
            break
    
    return '\n'.join(lines[start:end]).strip()

def main():
    print("Fetching public domain training data...")
    
    # Download core texts
    for name, url in SOURCES.items():
        if name == "gutenberg_top100":
            continue  # Too large for now
        output = DATA_DIR / f"{name}.txt"
        try:
            fetch_url(url, output, name)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    
    # Clean and combine
    print("\nCleaning and combining...")
    combined = []
    for name in SOURCES:
        if name == "gutenberg_top100":
            continue
        path = DATA_DIR / f"{name}.txt"
        if path.exists():
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            cleaned = clean_gutenberg(text)
            combined.append(f"=== {name.upper()} ===\n{cleaned}\n")
            print(f"  {name}: {len(cleaned):,} chars")
    
    output_path = DATA_DIR.parent / "train_public_domain.txt"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(combined))
    
    total = sum(len(c) for c in combined)
    print(f"\n✓ Combined: {total:,} chars → {output_path}")
    
    # Also create a smaller sample for quick testing
    sample = '\n'.join(combined)[:500_000]
    sample_path = DATA_DIR.parent / "train_sample_500k.txt"
    with open(sample_path, 'w', encoding='utf-8') as f:
        f.write(sample)
    print(f"✓ Sample (500k): {sample_path}")

if __name__ == "__main__":
    main()