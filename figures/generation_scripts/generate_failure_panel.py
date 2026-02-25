#!/usr/bin/env python3
"""Generate a panel of curated failure cases with model predictions (Fig 3).

This script creates a 2x3 or 3x2 grid of failure examples showing:
  - The input image
  - The question
  - Gold answer vs model predictions

Requires manual curation: edit FAILURE_CASES below with sample indices.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEV_DIR = PROJECT_ROOT / "data" / "raw"
ERROR_DIR = PROJECT_ROOT / "results" / "error_analysis"
OUTPUT = PROJECT_ROOT / "figures" / "failure_cases.pdf"

# Curate these after running error analysis — pick interesting/illustrative failures
# Format: (benchmark, error_csv_row_index, model_predictions_dict)
FAILURE_CASES = [
    # Example entries — replace with real indices after evaluation:
    # {"benchmark": "chartqa", "index": 0, "note": "Arithmetic on stacked bar"},
    # {"benchmark": "chartqa", "index": 5, "note": "Tiny text in legend"},
    # {"benchmark": "docvqa", "index": 2, "note": "Handwritten form field"},
    # {"benchmark": "docvqa", "index": 8, "note": "Multi-column table"},
    # {"benchmark": "textvqa", "index": 1, "note": "Rotated text"},
    # {"benchmark": "textvqa", "index": 4, "note": "Partially occluded text"},
]


def main():
    if not FAILURE_CASES:
        print("No failure cases configured. Edit FAILURE_CASES in this script")
        print("after running error analysis. Example workflow:")
        print("  1. Run: python scripts/analysis/error_analysis.py")
        print("  2. Review CSVs in results/error_analysis/")
        print("  3. Pick 4-6 interesting failures and add their indices here")
        sys.exit(0)

    n_cases = len(FAILURE_CASES)
    cols = min(3, n_cases)
    rows = (n_cases + cols - 1) // cols

    fig = plt.figure(figsize=(5 * cols, 6 * rows))
    gs = gridspec.GridSpec(rows, cols, hspace=0.4, wspace=0.3)

    for idx, case in enumerate(FAILURE_CASES):
        bench = case["benchmark"]
        row, col = divmod(idx, cols)
        ax = fig.add_subplot(gs[row, col])

        # Load error data
        error_files = list(ERROR_DIR.glob(f"*_{bench}_errors.csv"))
        if not error_files:
            ax.text(0.5, 0.5, f"No error file for {bench}", ha="center", va="center")
            ax.set_title(case.get("note", ""))
            continue

        import pandas as pd
        errors = pd.read_csv(error_files[0])
        if case["index"] >= len(errors):
            ax.text(0.5, 0.5, f"Index {case['index']} out of range", ha="center", va="center")
            continue

        sample = errors.iloc[case["index"]]

        # Try to load and show the image
        try:
            ds = load_from_disk(str(DEV_DIR / bench))
            # Find the original sample by question match
            q_col = next(c for c in ds.column_names if "question" in c.lower())
            for i in range(len(ds)):
                if str(ds[i][q_col]) == sample["question"]:
                    img = ds[i]["image"]
                    ax.imshow(img)
                    break
            else:
                ax.text(0.5, 0.5, "[Image not found]", ha="center", va="center", fontsize=10)
        except Exception:
            ax.text(0.5, 0.5, "[Image not loaded]", ha="center", va="center", fontsize=10)

        ax.axis("off")
        title = f"{case.get('note', bench)}\n"
        title += f"Q: {sample['question'][:60]}...\n"
        title += f"Gold: {sample['gold_answer']}\n"
        title += f"Pred: {sample['prediction'][:40]}"
        ax.set_title(title, fontsize=8, ha="left", x=0)

    plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.savefig(OUTPUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
