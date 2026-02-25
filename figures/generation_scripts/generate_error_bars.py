#!/usr/bin/env python3
"""Generate grouped bar charts for error breakdown by category (Fig 2)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CATEGORY_FILE = PROJECT_ROOT / "results" / "error_analysis" / "category_breakdown.csv"
OUTPUT = PROJECT_ROOT / "figures" / "error_breakdown.pdf"


def main():
    if not CATEGORY_FILE.exists():
        print(f"No category breakdown at {CATEGORY_FILE}. Run error_analysis.py first.")
        sys.exit(1)

    cat_df = pd.read_csv(CATEGORY_FILE)
    benchmarks = cat_df["benchmark"].unique()

    fig, axes = plt.subplots(1, len(benchmarks), figsize=(5.5 * len(benchmarks), 4.5))
    if len(benchmarks) == 1:
        axes = [axes]

    palette = sns.color_palette("Set2", n_colors=cat_df["model"].nunique())

    for ax, bench in zip(axes, benchmarks):
        data = cat_df[cat_df["benchmark"] == bench]
        pivot = data.pivot(index="question_type", columns="model", values="accuracy")
        pivot.plot(kind="bar", ax=ax, width=0.7, color=palette[:pivot.shape[1]])

        ax.set_title(bench.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(title="", fontsize=8, loc="upper right")
        ax.tick_params(axis="x", rotation=30, labelsize=9)

        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt="%.0f", fontsize=6, padding=1)

    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.savefig(OUTPUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
