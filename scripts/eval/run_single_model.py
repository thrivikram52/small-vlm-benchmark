#!/usr/bin/env python3
"""Custom evaluation script for models not supported by lmms-eval.

Runs a single model on a single benchmark using direct HuggingFace inference,
applying standard VQA accuracy normalization.

Usage:
    python scripts/eval/run_single_model.py \
        --model qwen2_vl_2b \
        --benchmark chartqa \
        --max-samples 0  # 0 = all samples
"""

import argparse
import gc
import json
import os
import re
import string
import time
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from tqdm import tqdm

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Patch DynamicCache for Phi-3.5-Vision compatibility
# Phi's remote code uses deprecated cache methods removed in newer transformers
from transformers import DynamicCache
if not hasattr(DynamicCache, "seen_tokens"):
    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: None
if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = lambda self, new_seq_len, layer_idx=0: self.get_seq_length(layer_idx)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_config():
    with open(PROJECT_ROOT / "configs" / "models.yaml") as f:
        models_cfg = yaml.safe_load(f)
    with open(PROJECT_ROOT / "configs" / "benchmarks.yaml") as f:
        benchmarks_cfg = yaml.safe_load(f)
    return models_cfg, benchmarks_cfg


def normalize_answer(answer: str) -> str:
    """Standard VQA accuracy normalization."""
    answer = str(answer).lower().strip()
    # Remove punctuation
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    # Remove articles
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    # Reduce whitespace
    answer = " ".join(answer.split())
    return answer


def vqa_accuracy(pred: str, gold) -> float:
    """Compute VQA accuracy (exact match OR containment after normalization).

    Uses relaxed matching: if the normalized gold answer is fully contained
    in the normalized prediction (or vice versa), it counts as correct.
    This handles VLMs that produce full sentences containing the answer.
    """
    pred_norm = normalize_answer(pred)

    def _match(gold_str: str) -> bool:
        g = normalize_answer(gold_str)
        # Exact match
        if g == pred_norm:
            return True
        # Gold contained in prediction (model is verbose)
        if g and g in pred_norm:
            return True
        # Prediction contained in gold (model is terse)
        if pred_norm and pred_norm in g:
            return True
        return False

    if isinstance(gold, list):
        return float(any(_match(str(g)) for g in gold))
    return float(_match(str(gold)))


def load_model(model_key: str, models_cfg: dict):
    """Load a model and its processor."""
    model_cfg = models_cfg["models"][model_key]
    hf_id = model_cfg["hf_id"]

    print(f"Loading {model_cfg['name']} from {hf_id}...")

    if "qwen2" in model_key.lower():
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            hf_id, torch_dtype=torch.float16, device_map=DEVICE
        )
        processor = AutoProcessor.from_pretrained(hf_id)
        return model, processor, "qwen2_vl"

    elif "phi" in model_key.lower():
        from transformers import AutoModelForCausalLM, AutoProcessor
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch.float16, device_map=DEVICE,
            trust_remote_code=True, _attn_implementation="eager",
        )
        processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
        return model, processor, "phi3v"

    else:
        raise ValueError(f"Unknown model key: {model_key}")


def run_inference(model, processor, model_type: str, image, question: str) -> str:
    """Run inference for a single sample."""
    from PIL import Image as PILImage
    import io
    # Ensure image is RGB PIL Image (datasets may store as bytes, PIL, or path)
    if isinstance(image, bytes):
        image = PILImage.open(io.BytesIO(image)).convert("RGB")
    elif isinstance(image, str):
        image = PILImage.open(image).convert("RGB")
    elif hasattr(image, "convert"):
        # Already a PIL Image
        if image.mode != "RGB":
            image = image.convert("RGB")
    else:
        raise ValueError(f"Unexpected image type: {type(image)}")

    # Resize large images to prevent MPS OOM (DocVQA images can be 2000+ px)
    MAX_DIM = 1280
    w, h = image.size
    if max(w, h) > MAX_DIM:
        scale = MAX_DIM / max(w, h)
        image = image.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)

    if model_type == "qwen2_vl":
        # For Qwen2-VL: pass PIL image directly to processor, skip process_vision_info
        # (process_vision_info expects URLs/paths, not PIL images)
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question + "\nAnswer the question with a short phrase or single word."},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image],
                           padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=128)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    elif model_type == "phi3v":
        messages = [{"role": "user", "content": f"<|image_1|>\n{question}\nAnswer the question with a short phrase or single word."}]
        prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(prompt, images=[image], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=128,
                                     eos_token_id=processor.tokenizer.eos_token_id)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    raise ValueError(f"Unknown model type: {model_type}")


def main():
    parser = argparse.ArgumentParser(description="Run custom VLM evaluation")
    parser.add_argument("--model", required=True, help="Model key from configs/models.yaml")
    parser.add_argument("--benchmark", required=True, help="Benchmark key from configs/benchmarks.yaml")
    parser.add_argument("--max-samples", type=int, default=0, help="Max samples (0=all)")
    parser.add_argument("--use-dev", action="store_true", help="Use dev subset instead of full dataset")
    args = parser.parse_args()

    models_cfg, benchmarks_cfg = load_config()
    bench_cfg = benchmarks_cfg["benchmarks"][args.benchmark]

    # Load dataset
    data_dir = PROJECT_ROOT / "data" / ("dev_subsets" if args.use_dev else "raw") / args.benchmark
    ds = load_from_disk(str(data_dir))
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    print(f"Dataset: {bench_cfg['name']}, {len(ds)} samples")

    # Load model
    model, processor, model_type = load_model(args.model, models_cfg)

    # Find question and answer columns (datasets use different naming)
    # ChartQA: query/label, DocVQA: query/answer+answers, TextVQA: question/answers
    QUESTION_COLS = ["question", "query"]
    ANSWER_COLS = ["answers", "label", "answer"]  # prefer 'answers' (list) over 'answer' (dict)
    q_col = next((c for c in QUESTION_COLS if c in ds.column_names), None)
    a_col = next((c for c in ANSWER_COLS if c in ds.column_names), None)
    img_col = "image" if "image" in ds.column_names else ds.column_names[0]

    if q_col is None or a_col is None:
        raise ValueError(f"Could not find question/answer columns in {ds.column_names}")
    print(f"Using columns: question={q_col}, answer={a_col}, image={img_col}")

    # Run evaluation
    results = []
    correct = 0
    start_time = time.time()

    def extract_question(val):
        """Handle question fields that may be dicts (multilingual) or strings."""
        if isinstance(val, dict):
            return val.get("en", str(next(iter(val.values()))))
        return str(val)

    def extract_answer(val):
        """Handle answer fields that may be dicts, lists, or strings."""
        if isinstance(val, dict):
            return val.get("text", str(val))
        if isinstance(val, list):
            return val  # vqa_accuracy handles lists
        return str(val)

    for i in tqdm(range(len(ds)), desc=f"Evaluating {args.model} on {args.benchmark}"):
        sample = ds[i]
        question = extract_question(sample[q_col])
        gold = extract_answer(sample[a_col])

        try:
            pred = run_inference(model, processor, model_type, sample[img_col], question)
        except Exception as e:
            print(f"\n  Warning: sample {i} failed ({e}), skipping")
            pred = ""
        acc = vqa_accuracy(pred, gold)
        correct += acc

        # Periodic memory cleanup to prevent MPS fragmentation
        if i > 0 and i % 50 == 0 and DEVICE == "mps":
            torch.mps.empty_cache()

        gold_str = gold if isinstance(gold, str) else str(gold[0]) if isinstance(gold, list) else str(gold)
        results.append({
            "index": i,
            "question": question,
            "gold_answer": gold_str,
            "prediction": pred,
            "correct": bool(acc),
        })

    elapsed = time.time() - start_time
    accuracy = correct / len(ds) * 100

    print(f"\nResults: {accuracy:.2f}% accuracy ({int(correct)}/{len(ds)})")
    print(f"Time: {elapsed:.1f}s ({elapsed/len(ds):.2f}s/sample)")

    # Save results
    output_dir = PROJECT_ROOT / "results" / "raw" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.benchmark}_custom.json"

    output = {
        "model": args.model,
        "benchmark": args.benchmark,
        "accuracy": accuracy,
        "correct": int(correct),
        "total": len(ds),
        "elapsed_seconds": elapsed,
        "samples": results,
    }
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {output_file}")

    # Cleanup
    del model, processor
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
