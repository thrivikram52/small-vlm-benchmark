#!/usr/bin/env python3
"""Export results tables as LaTeX for paper inclusion.

Generates:
  - paper/tables/main_results.tex — Table 1: main accuracy results
  - paper/tables/category_breakdown.tex — Table 2: per-category accuracy

Usage:
    python scripts/analysis/export_tables.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TABLES_DIR = PROJECT_ROOT / "paper" / "tables"


def export_main_results():
    summary = PROJECT_ROOT / "results" / "aggregated" / "summary.csv"
    if not summary.exists():
        print("No summary.csv found.")
        return

    df = pd.read_csv(summary)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Format as LaTeX table with bold best results
    bench_cols = [c for c in df.columns if c not in ["Model", "Average"]]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Main results: VQA accuracy (\%) on chart and document understanding benchmarks.}")
    lines.append(r"\label{tab:main_results}")
    col_spec = "l" + "c" * (len(bench_cols) + 1)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    header = "Model & " + " & ".join(bench_cols) + r" & Avg. \\"
    lines.append(header)
    lines.append(r"\midrule")

    for _, row in df.iterrows():
        vals = []
        for col in bench_cols:
            val = row[col]
            # Bold the best value per column
            if val == df[col].max():
                vals.append(f"\\textbf{{{val:.1f}}}")
            else:
                vals.append(f"{val:.1f}")
        avg = row["Average"]
        if avg == df["Average"].max():
            vals.append(f"\\textbf{{{avg:.1f}}}")
        else:
            vals.append(f"{avg:.1f}")
        lines.append(f"{row['Model']} & " + " & ".join(vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    output = TABLES_DIR / "main_results.tex"
    with open(output, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved main results table to {output}")


def export_category_breakdown():
    cat_file = PROJECT_ROOT / "results" / "error_analysis" / "category_breakdown.csv"
    if not cat_file.exists():
        print("No category_breakdown.csv found.")
        return

    df = pd.read_csv(cat_file)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    for bench in df["benchmark"].unique():
        bench_data = df[df["benchmark"] == bench]
        pivot = bench_data.pivot(index="question_type", columns="model", values="accuracy")
        pivot = pivot.round(1)

        output = TABLES_DIR / f"category_{bench}.tex"
        with open(output, "w") as f:
            f.write(pivot.to_latex(float_format="%.1f"))
        print(f"Saved {bench} category table to {output}")


def main():
    export_main_results()
    export_category_breakdown()


if __name__ == "__main__":
    main()
