#!/usr/bin/env python3
"""Error analysis: categorize failures by question type, chart type, etc.

Reads per-sample prediction logs and produces:
  - results/error_analysis/<model>_<benchmark>_errors.csv
  - results/error_analysis/error_overlap.csv (do models fail on same samples?)
  - results/error_analysis/category_breakdown.csv

Usage:
    python scripts/analysis/error_analysis.py
    python scripts/analysis/error_analysis.py --model qwen2_vl_2b --benchmark chartqa
"""

import argparse
import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "error_analysis"


def normalize_answer(answer: str) -> str:
    answer = str(answer).lower().strip()
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    return " ".join(answer.split())


# --- Question type classifiers ---

def classify_chartqa_question(question: str) -> str:
    """Classify ChartQA questions into types."""
    q = question.lower()
    if any(w in q for w in ["how many", "what is the value", "what was the"]):
        return "extractive"
    if any(w in q for w in ["more than", "less than", "higher", "lower", "compare", "difference"]):
        return "comparative"
    if any(w in q for w in ["total", "sum", "average", "mean", "percentage", "ratio"]):
        return "arithmetic"
    if any(w in q for w in ["which", "what is the name", "what type"]):
        return "identification"
    return "other"


def classify_docvqa_question(question: str) -> str:
    """Classify DocVQA questions by expected answer type."""
    q = question.lower()
    if any(w in q for w in ["date", "when", "year", "month"]):
        return "date"
    if any(w in q for w in ["how many", "number", "total", "amount", "count"]):
        return "numeric"
    if any(w in q for w in ["who", "name", "person", "company", "organization"]):
        return "named_entity"
    if any(w in q for w in ["is ", "are ", "does ", "do ", "was ", "were "]) and q.endswith("?"):
        return "yes_no"
    return "other"


def classify_textvqa_question(question: str) -> str:
    """Classify TextVQA questions."""
    q = question.lower()
    if any(w in q for w in ["what does", "what is written", "what text", "read"]):
        return "text_reading"
    if any(w in q for w in ["how many", "number", "count"]):
        return "counting"
    if any(w in q for w in ["what brand", "what company", "logo"]):
        return "brand_recognition"
    if any(w in q for w in ["what color", "what time", "what date"]):
        return "attribute"
    return "other"


CLASSIFIERS = {
    "chartqa": classify_chartqa_question,
    "docvqa": classify_docvqa_question,
    "textvqa": classify_textvqa_question,
}


def classify_answer_type(answer: str) -> str:
    """Classify answer by its format."""
    a = str(answer).strip()
    if a.lower() in ("yes", "no"):
        return "yes/no"
    if re.match(r"^[\d,.\-+%$]+$", a):
        return "numeric"
    if re.match(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", a):
        return "date"
    if len(a.split()) <= 2:
        return "short_text"
    return "long_text"


def load_sample_predictions(model_key: str, benchmark: str) -> list:
    """Load per-sample predictions from results."""
    model_dir = RESULTS_DIR / model_key

    # Try custom format first
    custom_file = model_dir / f"{benchmark}_custom.json"
    if custom_file.exists():
        with open(custom_file) as f:
            data = json.load(f)
        return data.get("samples", [])

    # Try lmms-eval format (log_samples output)
    for json_file in model_dir.glob("**/*.jsonl"):
        if benchmark in str(json_file).lower():
            samples = []
            with open(json_file) as f:
                for line in f:
                    samples.append(json.loads(line))
            return samples

    # Try lmms-eval JSON with embedded samples
    for json_file in model_dir.glob("*.json"):
        with open(json_file) as f:
            data = json.load(f)
        if "samples" in data:
            return data["samples"]

    return []


def analyze_model_benchmark(model_key: str, benchmark: str) -> pd.DataFrame:
    """Analyze errors for a single model × benchmark combination."""
    samples = load_sample_predictions(model_key, benchmark)
    if not samples:
        print(f"  No samples found for {model_key} × {benchmark}")
        return pd.DataFrame()

    classifier = CLASSIFIERS.get(benchmark, lambda q: "unknown")

    rows = []
    for s in samples:
        question = s.get("question", s.get("doc", {}).get("question", ""))
        gold = s.get("gold_answer", s.get("target", ""))
        pred = s.get("prediction", s.get("filtered_resps", [""])[0] if isinstance(s.get("filtered_resps"), list) else "")
        correct = s.get("correct", None)

        if correct is None:
            correct = normalize_answer(str(pred)) == normalize_answer(str(gold))

        rows.append({
            "model": model_key,
            "benchmark": benchmark,
            "question": question,
            "gold_answer": str(gold),
            "prediction": str(pred),
            "correct": bool(correct),
            "question_type": classifier(question),
            "answer_type": classify_answer_type(str(gold)),
        })

    return pd.DataFrame(rows)


def compute_error_overlap(all_results: dict) -> pd.DataFrame:
    """Compute error overlap: how often do models fail on the same samples?"""
    models = list(all_results.keys())
    if len(models) < 2:
        return pd.DataFrame()

    overlap_rows = []
    benchmarks = set()
    for m in models:
        for bench_key in all_results[m]:
            benchmarks.add(bench_key)

    for bench in benchmarks:
        model_errors = {}
        for m in models:
            if bench in all_results[m]:
                df = all_results[m][bench]
                error_indices = set(df[~df["correct"]].index.tolist())
                model_errors[m] = error_indices

        for i, m1 in enumerate(models):
            for m2 in models[i+1:]:
                if m1 in model_errors and m2 in model_errors:
                    e1, e2 = model_errors[m1], model_errors[m2]
                    overlap = len(e1 & e2)
                    union = len(e1 | e2)
                    overlap_rows.append({
                        "benchmark": bench,
                        "model_1": m1,
                        "model_2": m2,
                        "errors_model_1": len(e1),
                        "errors_model_2": len(e2),
                        "overlap": overlap,
                        "jaccard": round(overlap / union, 3) if union > 0 else 0,
                    })

    return pd.DataFrame(overlap_rows)


def main():
    parser = argparse.ArgumentParser(description="Error analysis")
    parser.add_argument("--model", help="Specific model key (default: all)")
    parser.add_argument("--benchmark", help="Specific benchmark (default: all)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Discover models
    if args.model:
        model_keys = [args.model]
    else:
        model_keys = [d.name for d in RESULTS_DIR.iterdir() if d.is_dir()]

    benchmarks = [args.benchmark] if args.benchmark else ["chartqa", "docvqa", "textvqa"]

    all_results = defaultdict(dict)
    category_rows = []

    for model_key in model_keys:
        for bench in benchmarks:
            print(f"Analyzing {model_key} × {bench}...")
            df = analyze_model_benchmark(model_key, bench)
            if df.empty:
                continue

            all_results[model_key][bench] = df

            # Save per-model-benchmark errors
            errors = df[~df["correct"]]
            errors.to_csv(OUTPUT_DIR / f"{model_key}_{bench}_errors.csv", index=False)

            # Category breakdown
            for qtype, group in df.groupby("question_type"):
                acc = group["correct"].mean() * 100
                category_rows.append({
                    "model": model_key,
                    "benchmark": bench,
                    "question_type": qtype,
                    "accuracy": round(acc, 2),
                    "total": len(group),
                    "correct": group["correct"].sum(),
                })

            # Print summary
            total_acc = df["correct"].mean() * 100
            print(f"  Overall: {total_acc:.1f}% ({df['correct'].sum()}/{len(df)})")
            for qtype, group in df.groupby("question_type"):
                acc = group["correct"].mean() * 100
                print(f"    {qtype}: {acc:.1f}% ({group['correct'].sum()}/{len(group)})")

    # Save category breakdown
    if category_rows:
        cat_df = pd.DataFrame(category_rows)
        cat_df.to_csv(OUTPUT_DIR / "category_breakdown.csv", index=False)
        print(f"\nCategory breakdown saved to {OUTPUT_DIR / 'category_breakdown.csv'}")

    # Compute error overlap
    overlap_df = compute_error_overlap(all_results)
    if not overlap_df.empty:
        overlap_df.to_csv(OUTPUT_DIR / "error_overlap.csv", index=False)
        print(f"\nError overlap:")
        print(overlap_df.to_string(index=False))

    print(f"\nAll error analysis saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
