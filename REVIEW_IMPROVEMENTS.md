# Project Review & Improvements List

**Reviewed: 2026-02-25 06:00 IST**
**Status: Phase 1 complete (2 models x 3 benchmarks x 200 samples)**

---

## CRITICAL (Must fix before any submission)

### 1. Relaxed VQA Metric is Overly Permissive
**Files:** `scripts/eval/run_single_model.py:55-79`

The substring containment matching produces false positives:
- Prediction "1" matches gold "10" (number substring)
- Prediction "30" matches gold "Over 30 mins" (partial phrase)
- Prediction "0" matches gold "5 and 10" (single digit in longer string)

Confirmed in actual results: found problematic matches in Qwen ChartQA, Qwen TextVQA, and Phi TextVQA. Accuracy is likely **inflated by 2-5 percentage points**.

**Fix:** Use word-boundary matching for numbers, or switch to strict exact-match + report both strict and relaxed. At minimum, add a length-ratio guard (e.g., don't match if pred is <50% the length of gold).

### 2. No Statistical Rigor
**Files:** `paper/sections/results.tex`, `paper/sections/error_analysis.tex`

All reported accuracies lack confidence intervals or significance tests. With 200 samples:
- 95% CI for 52% accuracy ≈ ±7 percentage points
- The 10-point average gap between models could be within noise
- "100% accuracy on date questions" is based on n=22 — meaningless without CI

**Fix:** Add 95% Wilson confidence intervals to all accuracy numbers. Add McNemar's test or Fisher's exact test for pairwise model comparisons. Acknowledge uncertainty in paper text.

### 3. Sample Size Too Small (200/2500+)
**Files:** `scripts/eval/run_all.sh`, `paper/sections/experiments.tex`

Only 200 samples per benchmark:
- ChartQA: 200 of ~2500 (8%)
- DocVQA: 200 of ~1200 (17%)
- TextVQA: 200 of ~5734 (3.5%)

Paper doesn't justify this or discuss sampling variance. Results may not be representative.

**Fix:** Either run full benchmarks (feasible — total ~5 hours on M2 Max) or add power analysis justifying 200 samples is sufficient. At minimum, add a limitation statement.

### 4. DocVQA 91.5% is Suspiciously High
**Files:** `results/raw/qwen2_vl_2b/docvqa_custom.json`

91.5% is far above typical DocVQA scores for 2B models (~50-65% with ANLS on full test set). Likely caused by:
- Relaxed containment matching (not standard ANLS)
- Small/easy 200-sample subset from `nielsr/docvqa_1200_examples` (not official test set)
- Qwen's training data may include DocVQA examples

**Fix:** Implement ANLS metric (standard for DocVQA), run on official test split, and compare against published numbers. Flag the discrepancy in the paper.

### 5. Question Type Classifier Has Overlapping Categories
**Files:** `scripts/analysis/error_analysis.py:37-48`

Categories are checked sequentially with overlapping keywords:
- "Is the sum more than X?" → classified as "extractive" (matches "what is" before "sum")
- "How many items total?" → classified as "extractive" (matches "how many" before "total")

Error breakdown tables in the paper are unreliable.

**Fix:** Redesign classifier with mutually exclusive rules, priority ordering, or multi-label classification. Validate against manual annotations on ~50 samples.

### 6. Failure Case Figure Not Generated
**Files:** `figures/generation_scripts/generate_failure_panel.py`

`FAILURE_CASES` list is empty. The script exits without producing Figure 3. Paper references qualitative failure analysis but it's based on informal inspection, not the actual figure generation pipeline.

**Fix:** Curate 4-6 failure cases from error CSVs, populate the script, and generate the figure.

---

## IMPORTANT (Should fix for credibility)

### 7. DocVQA Should Use ANLS, Not VQA Accuracy
**Files:** `configs/benchmarks.yaml`, `scripts/eval/run_single_model.py`

Config specifies `anls` as DocVQA's metric but the custom script uses the same relaxed VQA accuracy for all benchmarks. ANLS (Average Normalized Levenshtein Similarity) is the standard DocVQA metric and gives partial credit for near-correct answers via edit distance.

**Fix:** Implement ANLS in the evaluation script. Report both VQA accuracy and ANLS for DocVQA.

### 8. Paper Overstates "Architecture > Scale" Claim
**Files:** `paper/sections/results.tex:18`, `paper/sections/abstract.tex`

Comparing Qwen2-VL-2B vs Phi-3.5-Vision confounds architecture AND size differences. A stronger argument would need:
- Same-size models with different architectures
- Or multiple sizes of the same architecture

The current comparison is interesting but doesn't isolate the causal factor.

**Fix:** Soften the claim to "architecture and training data appear to matter as much or more than scale in this size range" and acknowledge the confound explicitly.

### 9. No Prompt Sensitivity Analysis
**Files:** `scripts/eval/run_single_model.py:138,149`

Both models use "Answer the question with a short phrase or single word" — but no ablation on prompt choice. Different prompts could shift accuracy by 5-15%.

**Fix:** Run at least 2-3 prompt variants on a small subset (50 samples) and report sensitivity. Or add as a limitation.

### 10. Missing Reproducibility Details in Paper
**Files:** `paper/sections/experiments.tex`

Missing:
- Exact transformers version (5.2.0)
- Exact model revision/commit hashes
- HuggingFace dataset versions
- Seed for sample selection (samples are just first 200, not random)
- The DynamicCache monkey-patch (affects Phi results)

**Fix:** Add a reproducibility appendix or expand the experiments section.

### 11. Samples Are NOT Random — They're the First 200
**Files:** `scripts/eval/run_single_model.py:176`

```python
ds = ds.select(range(min(args.max_samples, len(ds))))
```

This takes the **first** 200 samples, not a random sample. Paper says "200 randomly sampled test instances" — this is incorrect.

**Fix:** Either use `ds.shuffle(seed=42).select(...)` for actual random sampling, or correct the paper text to say "first 200 samples."

### 12. Error Handling Silently Swallows Failures
**Files:** `scripts/eval/run_single_model.py:219-223`

```python
except Exception as e:
    print(f"\n  Warning: sample {i} failed ({e}), skipping")
    pred = ""
```

Failed samples count as incorrect but aren't tracked separately. For Phi pre-fix, ALL 200 samples failed silently — results showed 0% accuracy with no indication of total failure.

**Fix:** Track failed_count separately, report it in output JSON, and abort if failure rate exceeds a threshold (e.g., 10%).

### 13. `compute_metrics.py` Tries lmms-eval Format First
**Files:** `scripts/analysis/compute_metrics.py:102-105`

```python
results = parse_lmms_eval_results(model_dir)
if not results:
    results = parse_custom_results(model_dir)
```

If someone later adds an lmms-eval JSON file to the same directory, it would silently override the custom results. Fragile.

**Fix:** Accept a `--format` flag or detect based on filename convention.

### 14. DynamicCache Patch is Fragile
**Files:** `scripts/eval/run_single_model.py:33-40`

The monkey-patch for Phi-3.5 compatibility:
```python
DynamicCache.seen_tokens = property(...)
DynamicCache.get_max_length = lambda self: None
DynamicCache.get_usable_length = lambda self, new_seq_len, layer_idx=0: self.get_seq_length(layer_idx)
```

This modifies a global class and could break other models or future transformers versions. Not documented in the paper.

**Fix:** Wrap in a version check (`if transformers.__version__ >= "5.0"`), document in paper's reproducibility section, and add a comment explaining why.

### 15. `run_all.sh` Doesn't Detect Failures
**Files:** `scripts/eval/run_all.sh`

Uses `set -uo pipefail` but NOT `set -e`. If `run_single_model.py` fails, the script continues to the next benchmark. Combined with the skip-if-exists logic, a broken run produces a result file with 0% accuracy that is then skipped on re-run.

**Fix:** Check the exit code of each evaluation. If non-zero, delete the (possibly partial) result file and report failure.

---

## MINOR (Nice to have)

### 16. Placeholder Text in Paper
- `paper/main.tex`: Author = "Author Name", Affiliation = "Affiliation", email = "email@example.com"
- `paper/sections/conclusion.tex`: URL = "https://github.com/[REPO-URL]"

### 17. Inconsistent Path Constants
- `run_single_model.py` computes `PROJECT_ROOT` from `__file__`
- `compute_metrics.py` does the same independently
- `run_all.sh` computes it from `BASH_SOURCE`
- Should centralize in a shared config.

### 18. Color Palette Hardcoded for 5 Models
**Files:** `figures/generation_scripts/generate_radar_chart.py:32`

```python
colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]
```

Works for 2 models but will silently wrap if >5 models are added.

### 19. `export_tables.py` Not Used in Pipeline
**Files:** `scripts/analysis/export_tables.py`

Never called by any script or Makefile. `compute_metrics.py` already generates LaTeX tables. Dead code.

### 20. Dev Subsets Created but Not Used
**Files:** `data/dev_subsets/` (50 samples each)

Created by `download_datasets.py` but never used in the evaluation pipeline (which uses `--max-samples 200` on the raw data). The `--use-dev` flag exists but is never passed.

### 21. Notebooks Not Updated with Real Results
**Files:** `notebooks/03_results_analysis.ipynb`, `notebooks/04_error_analysis.ipynb`

These were created with placeholder code. They won't produce useful output until re-run with actual results.

### 22. Missing `.gitignore` Entries
- `results/aggregated/` is not gitignored (contains generated files)
- `figures/*.pdf` and `figures/*.png` are not gitignored
- `paper/*.aux`, `paper/*.bbl`, `paper/*.blg` should be gitignored

---

## Priority Order for Fixing

| Priority | Items | Effort |
|----------|-------|--------|
| **P0 — Before any submission** | #1 (fix metric), #2 (add CIs), #3 (full benchmarks or justify), #4 (investigate DocVQA), #11 (random sampling) | ~1 day |
| **P1 — For credibility** | #5 (fix classifier), #7 (ANLS), #8 (soften claims), #10 (reproducibility), #12 (error tracking) | ~0.5 day |
| **P2 — Polish** | #6 (failure figure), #9 (prompt ablation), #14 (patch docs), #15 (script robustness) | ~0.5 day |
| **P3 — Minor cleanup** | #16-#22 | ~1 hour |
