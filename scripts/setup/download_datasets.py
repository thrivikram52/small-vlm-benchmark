#!/usr/bin/env python3
"""Download all benchmark datasets and create dev subsets for fast iteration.

Datasets:
  - ChartQA (ahmed-masry/chartqa) — chart understanding
  - DocVQA (nielsr/docvqa_1200_examples) — document understanding (subset)
  - TextVQA (facebook/textvqa) — text in natural images

Usage:
  python scripts/setup/download_datasets.py
  python scripts/setup/download_datasets.py --dev-only  # Only create dev subsets
"""

import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEV_DIR = PROJECT_ROOT / "data" / "dev_subsets"
DEV_SUBSET_SIZE = 50
SEED = 42


def download_chartqa():
    """Download ChartQA test split."""
    print("\n[1/3] Downloading ChartQA...")
    ds = load_dataset("ahmed-masry/chartqa", split="test")
    save_path = RAW_DIR / "chartqa"
    save_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(save_path))
    print(f"  Saved {len(ds)} samples to {save_path}")
    return ds


def download_docvqa():
    """Download DocVQA subset (1200 examples, no registration needed)."""
    print("\n[2/3] Downloading DocVQA (1200-example subset)...")
    ds = load_dataset("nielsr/docvqa_1200_examples", split="test")
    save_path = RAW_DIR / "docvqa"
    save_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(save_path))
    print(f"  Saved {len(ds)} samples to {save_path}")
    return ds


def download_textvqa():
    """Download TextVQA validation split."""
    print("\n[3/3] Downloading TextVQA...")
    # Use lmms-lab mirror (facebook/textvqa uses legacy dataset scripts
    # unsupported by datasets>=4.0)
    ds = load_dataset("lmms-lab/textvqa", split="validation")
    save_path = RAW_DIR / "textvqa"
    save_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(save_path))
    print(f"  Saved {len(ds)} samples to {save_path}")
    return ds


def create_dev_subset(ds, name: str, size: int = DEV_SUBSET_SIZE):
    """Create a small dev subset for fast iteration."""
    random.seed(SEED)
    indices = random.sample(range(len(ds)), min(size, len(ds)))
    subset = ds.select(indices)

    save_path = DEV_DIR / name
    save_path.mkdir(parents=True, exist_ok=True)
    subset.save_to_disk(str(save_path))
    print(f"  Dev subset: {len(subset)} samples saved to {save_path}")
    return subset


def log_dataset_stats(ds, name: str):
    """Log basic statistics about a dataset."""
    print(f"\n--- {name} Stats ---")
    print(f"  Total samples: {len(ds)}")
    print(f"  Columns: {ds.column_names}")

    # Check for image column and log resolution stats
    if "image" in ds.column_names:
        sample_size = min(100, len(ds))
        widths, heights = [], []
        for i in range(sample_size):
            img = ds[i]["image"]
            if img is not None:
                widths.append(img.width)
                heights.append(img.height)
        if widths:
            print(f"  Image resolution (sample of {sample_size}):")
            print(f"    Width:  min={min(widths)}, max={max(widths)}, mean={sum(widths)/len(widths):.0f}")
            print(f"    Height: min={min(heights)}, max={max(heights)}, mean={sum(heights)/len(heights):.0f}")

    # Log question/answer length stats
    q_col = next((c for c in ds.column_names if "question" in c.lower()), None)
    a_col = next((c for c in ds.column_names if "answer" in c.lower()), None)

    if q_col:
        q_lengths = [len(str(ds[i][q_col]).split()) for i in range(min(500, len(ds)))]
        print(f"  Question length (words): min={min(q_lengths)}, max={max(q_lengths)}, mean={sum(q_lengths)/len(q_lengths):.1f}")

    if a_col:
        sample = [str(ds[i][a_col]) for i in range(min(500, len(ds)))]
        a_lengths = [len(s.split()) for s in sample]
        print(f"  Answer length (words): min={min(a_lengths)}, max={max(a_lengths)}, mean={sum(a_lengths)/len(a_lengths):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Download benchmark datasets")
    parser.add_argument("--dev-only", action="store_true",
                        help="Only create dev subsets from already-downloaded data")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DEV_DIR.mkdir(parents=True, exist_ok=True)

    if args.dev_only:
        from datasets import load_from_disk
        print("Loading already-downloaded datasets...")
        datasets_map = {
            "chartqa": load_from_disk(str(RAW_DIR / "chartqa")),
            "docvqa": load_from_disk(str(RAW_DIR / "docvqa")),
            "textvqa": load_from_disk(str(RAW_DIR / "textvqa")),
        }
    else:
        datasets_map = {
            "chartqa": download_chartqa(),
            "docvqa": download_docvqa(),
            "textvqa": download_textvqa(),
        }

    print("\n" + "=" * 60)
    print("Creating dev subsets and logging stats...")
    print("=" * 60)

    for name, ds in datasets_map.items():
        log_dataset_stats(ds, name)
        create_dev_subset(ds, name)

    print("\n" + "=" * 60)
    print("All datasets downloaded and dev subsets created!")
    print(f"  Raw data:    {RAW_DIR}")
    print(f"  Dev subsets:  {DEV_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
