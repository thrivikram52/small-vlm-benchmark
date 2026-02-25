#!/usr/bin/env bash
# Orchestrate all model × benchmark evaluation runs.
#
# Runs Phase 1 models (Qwen2-VL-2B, Phi-3.5-Vision) on all 3 benchmarks.
# Models are run sequentially to avoid OOM on unified memory.
#
# Usage:
#   bash scripts/eval/batch_eval.sh [--custom]
#
# Options:
#   --custom   Use custom evaluation script instead of lmms-eval

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

USE_CUSTOM=false
if [[ "${1:-}" == "--custom" ]]; then
    USE_CUSTOM=true
fi

# MPS environment
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

echo "========================================"
echo "VLM Evaluation — Phase 1 (2 models)"
echo "========================================"
echo "Start time: $(date)"
echo ""

# Phase 1 models
declare -A MODELS
MODELS[qwen2_vl_2b]="Qwen/Qwen2-VL-2B-Instruct|qwen2_vl"
MODELS[phi35_vision]="microsoft/Phi-3.5-vision-instruct|phi3v"

BENCHMARKS=("chartqa" "docvqa" "textvqa")

total_start=$(date +%s)

for model_key in "${!MODELS[@]}"; do
    IFS='|' read -r hf_id lmms_model <<< "${MODELS[$model_key]}"

    echo ""
    echo "========================================"
    echo "Model: $model_key ($hf_id)"
    echo "========================================"

    if $USE_CUSTOM; then
        for bench in "${BENCHMARKS[@]}"; do
            echo ""
            echo "--- $model_key × $bench ---"
            result_file="$PROJECT_ROOT/results/raw/$model_key/${bench}_custom.json"
            if [ -f "$result_file" ]; then
                echo "Result exists: $result_file — skipping."
                continue
            fi
            python "$SCRIPT_DIR/run_single_model.py" \
                --model "$model_key" \
                --benchmark "$bench"
        done
    else
        bash "$SCRIPT_DIR/run_lmms_eval.sh" "$model_key" "$hf_id" "$lmms_model"
    fi

    # Clear MPS cache between models
    python -c "
import gc, torch
gc.collect()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
print('MPS cache cleared.')
"
done

total_end=$(date +%s)
total_elapsed=$((total_end - total_start))

echo ""
echo "========================================"
echo "All evaluations complete!"
echo "Total time: $((total_elapsed / 3600))h $((total_elapsed % 3600 / 60))m $((total_elapsed % 60))s"
echo "Results in: $PROJECT_ROOT/results/raw/"
echo "========================================"
