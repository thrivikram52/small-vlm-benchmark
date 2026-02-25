#!/usr/bin/env python3
"""Generate radar chart comparing model performance across benchmarks (Fig 1)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SUMMARY = PROJECT_ROOT / "results" / "aggregated" / "summary.csv"
OUTPUT = PROJECT_ROOT / "figures" / "radar_chart.pdf"


def main():
    if not SUMMARY.exists():
        print(f"No summary file at {SUMMARY}. Run compute_metrics.py first.")
        sys.exit(1)

    df = pd.read_csv(SUMMARY)
    bench_cols = [c for c in df.columns if c not in ["Model", "Average"]]
    models = df["Model"].tolist()

    # Radar chart setup
    N = len(bench_cols)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]
    for i, (_, row) in enumerate(df.iterrows()):
        values = row[bench_cols].values.tolist()
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=row["Model"],
                color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(bench_cols, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_yticklabels(["20", "40", "60", "80"], fontsize=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title("Model Performance Across Benchmarks", fontsize=12, pad=20)

    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.savefig(OUTPUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
