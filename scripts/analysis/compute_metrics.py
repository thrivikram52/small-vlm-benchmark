#!/usr/bin/env python3
"""Aggregate raw evaluation results into a summary CSV.

Reads JSON results from results/raw/<model>/ and produces:
  - results/aggregated/summary.csv (rows=models, cols=benchmarks, cells=accuracy)
  - results/aggregated/summary_detailed.csv (includes per-benchmark metadata)

Usage:
    python scripts/analysis/compute_metrics.py
    python scripts/analysis/compute_metrics.py --results-dir results/raw/
"""

import argparse
import json
import re
import string
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "aggregated"

# Map lmms-eval task names to display names
TASK_DISPLAY = {
    "chartqa": "ChartQA",
    "docvqa_val": "DocVQA",
    "textvqa_val": "TextVQA",
}

MODEL_DISPLAY = {
    "qwen2_vl_2b": "Qwen2-VL-2B",
    "phi35_vision": "Phi-3.5-Vision",
    "internvl2_2b": "InternVL2-2B",
    "internvl2_4b": "InternVL2-4B",
    "smolvlm_2b": "SmolVLM-2B",
}


def normalize_answer(answer: str) -> str:
    """Standard VQA accuracy normalization."""
    answer = str(answer).lower().strip()
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    answer = " ".join(answer.split())
    return answer


def parse_lmms_eval_results(model_dir: Path) -> dict:
    """Parse lmms-eval JSON output files."""
    results = {}
    for json_file in model_dir.glob("*.json"):
        with open(json_file) as f:
            data = json.load(f)

        # lmms-eval produces a 'results' key with task-level metrics
        if "results" in data:
            for task_name, metrics in data["results"].items():
                task_display = TASK_DISPLAY.get(task_name, task_name)
                # Look for accuracy-like metrics
                acc = None
                for key in ["exact_match", "accuracy", "relaxed_accuracy", "anls", "vqa_accuracy"]:
                    if key in metrics:
                        acc = metrics[key]
                        break
                if acc is not None:
                    results[task_display] = round(acc * 100 if acc <= 1 else acc, 2)

    return results


def parse_custom_results(model_dir: Path) -> dict:
    """Parse custom evaluation JSON output files."""
    results = {}
    for json_file in model_dir.glob("*_custom.json"):
        with open(json_file) as f:
            data = json.load(f)
        bench_name = data.get("benchmark", json_file.stem.replace("_custom", ""))
        task_display = TASK_DISPLAY.get(bench_name, bench_name).replace("_val", "")
        # Direct mapping for benchmark names without _val suffix
        if task_display == bench_name:
            task_display = {"chartqa": "ChartQA", "docvqa": "DocVQA", "textvqa": "TextVQA"}.get(bench_name, bench_name)
        results[task_display] = round(data["accuracy"], 2)
    return results


def main():
    parser = argparse.ArgumentParser(description="Aggregate evaluation results")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_dir in sorted(args.results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model_key = model_dir.name
        model_name = MODEL_DISPLAY.get(model_key, model_key)

        # Try lmms-eval format first, then custom format
        results = parse_lmms_eval_results(model_dir)
        if not results:
            results = parse_custom_results(model_dir)

        if results:
            row = {"Model": model_name, **results}
            rows.append(row)
            print(f"{model_name}: {results}")
        else:
            print(f"{model_name}: No results found in {model_dir}")

    if not rows:
        print("No results found. Run evaluations first.")
        return

    df = pd.DataFrame(rows)

    # Compute average across benchmarks
    bench_cols = [c for c in df.columns if c != "Model"]
    df["Average"] = df[bench_cols].mean(axis=1).round(2)

    # Sort by average accuracy descending
    df = df.sort_values("Average", ascending=False).reset_index(drop=True)

    # Save
    summary_path = OUTPUT_DIR / "summary.csv"
    df.to_csv(summary_path, index=False)

    print(f"\n{'='*60}")
    print("Summary:")
    print(df.to_string(index=False))
    print(f"\nSaved to {summary_path}")

    # Also save as LaTeX table
    latex_path = OUTPUT_DIR / "summary_table.tex"
    with open(latex_path, "w") as f:
        f.write(df.to_latex(index=False, float_format="%.1f"))
    print(f"LaTeX table saved to {latex_path}")


if __name__ == "__main__":
    main()
