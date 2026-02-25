# Small VLM Benchmark: Chart & Document Understanding

A systematic evaluation of sub-4B Vision-Language Models on chart and document understanding benchmarks, run entirely on consumer hardware (Apple M2 Max).

## Key Findings

| Model | ChartQA | DocVQA | TextVQA | Average |
|-------|---------|--------|---------|---------|
| **Qwen2-VL-2B** (2B) | 52.0% | **91.5%** | **85.5%** | **76.3%** |
| **Phi-3.5-Vision** (3.8B) | **62.5%** | 69.0% | 67.5% | 66.3% |

- **Architecture > Scale**: Qwen2-VL-2B (2B params) outperforms the nearly 2x larger Phi-3.5-Vision (3.8B) by 10 points on average
- **Complementary errors**: Jaccard overlap as low as 0.197 on DocVQA, suggesting ensemble potential
- **Arithmetic is the bottleneck**: Both models struggle with chart arithmetic (32.7%–50.0%)

## Project Structure

```
├── configs/              # Model and benchmark configurations
│   ├── models.yaml
│   └── benchmarks.yaml
├── scripts/
│   ├── setup/            # Dataset download scripts
│   ├── eval/             # Evaluation pipeline
│   │   ├── run_single_model.py   # Core evaluation script
│   │   └── run_all.sh            # Orchestrator for all model x benchmark runs
│   └── analysis/         # Post-evaluation analysis
│       ├── compute_metrics.py    # Aggregate results into summary CSV
│       ├── error_analysis.py     # Error categorization and overlap analysis
│       └── export_tables.py      # LaTeX table generation
├── figures/
│   └── generation_scripts/       # Radar chart, error bars, failure panels
├── notebooks/            # Jupyter notebooks for exploration and visualization
├── paper/                # LaTeX paper (NeurIPS 2024 template)
│   ├── main.tex
│   ├── sections/         # Modular paper sections
│   └── references.bib
├── data/                 # Downloaded datasets (gitignored)
├── results/              # Evaluation outputs (gitignored)
└── requirements.txt
```

## Setup

```bash
# Create virtual environment
python3.10 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download datasets
python scripts/setup/download_datasets.py
```

## Running Evaluations

```bash
# Set HuggingFace token (required for gated datasets)
export HF_TOKEN=your_token_here

# Run all evaluations (2 models x 3 benchmarks x 200 samples)
bash scripts/eval/run_all.sh 200

# Or run a single model on a single benchmark
python scripts/eval/run_single_model.py --model qwen2_vl_2b --benchmark chartqa --max-samples 200
```

## Analysis Pipeline

```bash
# Aggregate results
python scripts/analysis/compute_metrics.py

# Error analysis
python scripts/analysis/error_analysis.py

# Generate figures
python figures/generation_scripts/generate_radar_chart.py
python figures/generation_scripts/generate_error_bars.py
```

## Hardware Requirements

- Apple Silicon Mac (MPS backend) or NVIDIA GPU with CUDA
- 16GB+ RAM (32GB recommended for Phi-3.5-Vision)
- ~10GB disk for model caches

## Models Evaluated

| Model | Parameters | Architecture |
|-------|-----------|-------------|
| [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | 2B | Native vision-language |
| [Phi-3.5-Vision-Instruct](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) | 3.8B | Language model + vision adapter |

## Benchmarks

| Benchmark | Task | Samples Used |
|-----------|------|-------------|
| [ChartQA](https://huggingface.co/datasets/ahmed-masry/chartqa) | Chart understanding & reasoning | 200 |
| [DocVQA](https://huggingface.co/datasets/nielsr/docvqa_1200_examples) | Document comprehension | 200 |
| [TextVQA](https://huggingface.co/datasets/lmms-lab/textvqa) | Scene text reading | 200 |

## Known Limitations

See [REVIEW_IMPROVEMENTS.md](REVIEW_IMPROVEMENTS.md) for a detailed review of methodological limitations and planned improvements. Key caveats:

- Relaxed VQA accuracy (containment matching) may inflate absolute scores
- 200 samples per benchmark — results may vary with full test sets
- No confidence intervals or significance tests yet
