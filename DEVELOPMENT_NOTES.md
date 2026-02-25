# Development Notes

Detailed notes on bugs, fixes, environment setup, and dataset quirks encountered during development. This document is intended to save hours of debugging for anyone reproducing or extending this work.

---

## Working Environment

**Tested and verified on:**
- macOS (Darwin 24.6.0), Apple M2 Max, 32GB unified memory
- Python 3.10.11 (via pyenv)
- PyTorch 2.10.0 (MPS backend)
- transformers 5.2.0
- datasets 4.5.0
- lmms-eval 0.6.1 (installed from GitHub, not used in final pipeline)
- qwen-vl-utils (for Qwen2-VL processor)
- einops (required by Phi-3.5-Vision)

**Critical MPS environment variables** (set in `run_single_model.py`):
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1          # Fall back to CPU for unsupported MPS ops
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0   # Disable MPS memory limit (prevents OOM on large images)
```

---

## Dataset Column Mappings

Each HuggingFace dataset uses different column names and formats. This took multiple crashes to discover.

| Dataset | Question Column | Answer Column | Image Column | Notes |
|---------|----------------|---------------|--------------|-------|
| **ChartQA** (`ahmed-masry/chartqa`) | `query` (str) | `label` (str) | `image` (bytes) | NOT `question`/`answer` |
| **DocVQA** (`nielsr/docvqa_1200_examples`) | `query` (multilingual dict) | `answers` (list of str) | `image` (bytes) | `query` is `{en: "...", de: "...", ...}`, `answer` column exists but is metadata dict |
| **TextVQA** (`lmms-lab/textvqa`) | `question` (str) | `answers` (list of str) | `image` (bytes) | Must use `lmms-lab/textvqa` mirror, NOT `facebook/textvqa` |

### DocVQA Format Details

The `query` field is a multilingual dictionary:
```python
{"en": "What is the total?", "de": "Was ist die Summe?", "es": "...", "fr": "...", "it": "..."}
```
Extract with: `query["en"]` or `next(iter(query.values()))`

The `answer` field (singular) is a metadata dict — **do NOT use this**:
```python
{"match_score": 1.0, "matched_text": "975.00", "start": 123, "text": "975.00"}
```
Use `answers` (plural) instead, which is a list of valid answer strings: `["975.00", "$975.00"]`

### Image Format

HuggingFace datasets saved to disk store images as raw bytes, NOT PIL Images:
```python
# WRONG: image.convert("RGB")  → crashes with "embedded null byte"
# RIGHT:
if isinstance(image, bytes):
    image = PIL.Image.open(io.BytesIO(image)).convert("RGB")
```

---

## Bugs Encountered & Fixes (Chronological)

### Bug 1: TextVQA Download Failure
**Error:** `RuntimeError: Dataset scripts are no longer supported`
**Cause:** `facebook/textvqa` uses legacy dataset scripts incompatible with `datasets>=4.0`
**Fix:** Changed to `lmms-lab/textvqa` mirror in `download_datasets.py`

### Bug 2: Column Name Mismatch (ChartQA)
**Error:** `StopIteration` on `next(c for c in ds.column_names if "question" in c.lower())`
**Cause:** ChartQA uses `query`/`label`, not `question`/`answer`
**Fix:** Replaced dynamic column detection with explicit priority lists:
```python
QUESTION_COLS = ["question", "query"]
ANSWER_COLS = ["answers", "label", "answer"]
```

### Bug 3: PIL Image Type Error
**Error:** `ValueError: embedded null byte`
**Cause:** HF datasets store images as raw bytes when saved to disk
**Fix:** Added type detection:
```python
if isinstance(image, bytes):
    image = PILImage.open(io.BytesIO(image)).convert("RGB")
```

### Bug 4: Qwen qwen_vl_utils TypeError
**Error:** `startswith first arg must be bytes or a tuple of bytes, not str`
**Cause:** `process_vision_info()` expects URLs/file paths, not PIL images
**Fix:** Pass PIL image directly to processor, skip `process_vision_info()`

### Bug 5: MPS Out-of-Memory on DocVQA
**Error:** `Failed to allocate private MTLBuffer for size 25825775616` (25.8GB!)
**Cause:** DocVQA document images at 2000+ px resolution cause massive MPS allocations
**Fix:** Added image resizing before inference:
```python
MAX_DIM = 1280
w, h = image.size
if max(w, h) > MAX_DIM:
    scale = MAX_DIM / max(w, h)
    image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
```

### Bug 6: DocVQA Answer Format (metadata dict)
**Error:** 0% accuracy — gold answers were `{'match_score': 1.0, 'matched_text': ...}` instead of strings
**Cause:** DocVQA `answer` column contains metadata dicts, not plain strings
**Fix:** Added `extract_answer()` function and reordered answer column priority to prefer `answers` (list) over `answer` (dict):
```python
ANSWER_COLS = ["answers", "label", "answer"]  # answers first!
```

### Bug 7: DocVQA Multilingual Query
**Error:** Questions showed as `{'en': '...', 'de': '...', ...}` instead of strings
**Cause:** DocVQA `query` field is a multilingual dictionary
**Fix:** Added `extract_question()` function:
```python
def extract_question(q):
    if isinstance(q, dict):
        return q.get("en", next(iter(q.values())))
    return str(q)
```

### Bug 8: 0% Accuracy on DocVQA (Verbose Model Outputs)
**Error:** Model produces "The total amount of other expenses is $975.00." but gold is "$975.00"
**Cause:** Strict exact-match fails when model gives full-sentence answers
**Fix:** Two changes:
1. Added prompt suffix: "Answer the question with a short phrase or single word."
2. Implemented relaxed VQA accuracy with containment matching

### Bug 9: Phi-3.5-Vision DynamicCache Incompatibility
**Error:** `AttributeError: 'DynamicCache' object has no attribute 'seen_tokens'`
**Cause:** Phi-3.5's remote model code (`trust_remote_code=True`) uses deprecated `DynamicCache` methods removed in transformers 5.x
**Fix:** Monkey-patched three missing methods before model loading:
```python
from transformers import DynamicCache

# Property: cache.seen_tokens
if not hasattr(DynamicCache, "seen_tokens"):
    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

# Method: cache.get_max_length() → returns None (unlimited cache)
if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: None

# Method: cache.get_usable_length(new_seq_len, layer_idx)
if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = lambda self, new_seq_len, layer_idx=0: self.get_seq_length(layer_idx)
```
**Important:** This patch must be applied BEFORE importing the model class. It's in `run_single_model.py` at the top level.

---

## Performance Characteristics

| Model x Benchmark | Speed | Notes |
|-------------------|-------|-------|
| Qwen2-VL-2B x ChartQA | ~1.0 s/sample | Fast, small charts |
| Qwen2-VL-2B x DocVQA | ~9.9 s/sample | Slow — large document images even after resize |
| Qwen2-VL-2B x TextVQA | ~4.8 s/sample | Medium |
| Phi-3.5-Vision x ChartQA | ~4.6 s/sample | Slower than Qwen (larger model) |
| Phi-3.5-Vision x DocVQA | ~2.4 s/sample | Faster than Qwen on DocVQA (interesting) |
| Phi-3.5-Vision x TextVQA | ~2.1 s/sample | Faster than Qwen on TextVQA |

**Total Phase 1 wall time:** ~1.5 hours on M2 Max (sequential, not parallel)

---

## Evaluation Details

- **Sample selection:** First 200 samples from each dataset (NOT random — `ds.select(range(200))`)
- **Metric:** Relaxed VQA accuracy with containment matching after normalization
- **Prompt:** Both models use "Answer the question with a short phrase or single word."
- **Precision:** float16 for both models
- **Batch size:** 1 (required for MPS stability)
- **MPS cache cleanup:** Every 50 samples via `torch.mps.empty_cache()`
- **Max generation tokens:** 128 for Qwen, 128 for Phi

---

## Tips for Extending

### Adding a New Model
1. Add config to `configs/models.yaml`
2. Check if it needs `trust_remote_code=True`
3. Test with 3 samples first: watch for DynamicCache-like incompatibilities
4. Check chat template format — different models use different prompt formats
5. Verify image input format (some models expect URLs, not PIL images)

### Running on CUDA Instead of MPS
- Change `DEVICE` detection in `run_single_model.py`
- Remove MPS-specific env vars and cache cleanup
- Can likely increase batch size beyond 1
- DocVQA should be much faster

### Adding a New Benchmark
1. Add config to `configs/benchmarks.yaml`
2. Add to `download_datasets.py`
3. Verify column names (see mappings above — every dataset is different)
4. Add question type classifier to `error_analysis.py`
