#!/usr/bin/env bash
# Run lmms-eval for a single model on all benchmarks.
#
# Usage:
#   bash scripts/eval/run_lmms_eval.sh <model_key> <hf_id> <lmms_model_name>
#
# Example:
#   bash scripts/eval/run_lmms_eval.sh qwen2_vl_2b Qwen/Qwen2-VL-2B-Instruct qwen2_vl

set -euo pipefail

MODEL_KEY="${1:?Usage: $0 <model_key> <hf_id> <lmms_model_name>}"
HF_ID="${2:?Usage: $0 <model_key> <hf_id> <lmms_model_name>}"
LMMS_MODEL="${3:?Usage: $0 <model_key> <hf_id> <lmms_model_name>}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/results/raw/$MODEL_KEY"

# MPS environment
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

TASKS="chartqa,docvqa_val,textvqa_val"

echo "============================================"
echo "Model:   $MODEL_KEY ($HF_ID)"
echo "Tasks:   $TASKS"
echo "Output:  $OUTPUT_DIR"
echo "Device:  mps (float16, batch_size=1)"
echo "============================================"

# Skip if results already exist
if [ -d "$OUTPUT_DIR" ] && [ "$(find "$OUTPUT_DIR" -name '*.json' | wc -l)" -ge 3 ]; then
    echo "Results already exist in $OUTPUT_DIR. Skipping."
    echo "Delete the directory to re-run."
    exit 0
fi

mkdir -p "$OUTPUT_DIR"

python -m lmms_eval \
    --model "$LMMS_MODEL" \
    --model_args "pretrained=$HF_ID,dtype=float16,device=mps" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --output_path "$OUTPUT_DIR/" \
    --log_samples \
    --seed 42 \
    2>&1 | tee "$OUTPUT_DIR/eval.log"

echo ""
echo "Evaluation complete for $MODEL_KEY."
echo "Results saved to $OUTPUT_DIR"
