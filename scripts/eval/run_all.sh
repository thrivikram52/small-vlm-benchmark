#!/usr/bin/env bash
# Run all Phase 1 evaluations (2 models × 3 benchmarks) with sample limit.
# Models run sequentially to avoid MPS memory issues.

set -uo pipefail
# Note: not using -e so individual eval failures don't stop the whole pipeline

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

MAX_SAMPLES="${1:-200}"

echo "============================================"
echo "VLM Evaluation — Phase 1"
echo "Max samples per benchmark: $MAX_SAMPLES"
echo "Start: $(date)"
echo "============================================"

MODELS=("qwen2_vl_2b" "phi35_vision")
BENCHMARKS=("chartqa" "docvqa" "textvqa")

for model in "${MODELS[@]}"; do
    for bench in "${BENCHMARKS[@]}"; do
        result_file="$PROJECT_ROOT/results/raw/$model/${bench}_custom.json"
        if [ -f "$result_file" ]; then
            echo "SKIP: $model × $bench (result exists)"
            continue
        fi

        echo ""
        echo "--- $model × $bench ($(date)) ---"
        $PYTHON "$SCRIPT_DIR/run_single_model.py" \
            --model "$model" \
            --benchmark "$bench" \
            --max-samples "$MAX_SAMPLES" 2>&1 | grep -v "Loading weights\|Fetching\|Materializing"

        # Clear memory between runs
        $PYTHON -c "import gc, torch; gc.collect(); torch.mps.empty_cache() if torch.backends.mps.is_available() else None; print('Memory cleared')"
    done
done

echo ""
echo "============================================"
echo "All evaluations complete! $(date)"
echo "============================================"
