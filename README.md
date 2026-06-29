# FlashAttention-2 Triton Reproduction

This project reproduces FlashAttention-2 with Triton and benchmarks it against the official `flash_attn` implementation. It focuses on efficient GPU attention kernels, supporting both causal and non-causal attention, with forward and backward passes implemented in Triton.

The project was written as an independent GPU optimization study for large language models. It explores how far Triton can go as a high-level DSL for custom attention kernels while keeping the implementation readable, testable, and close to the official FlashAttention-2 behavior.

## Features

- Triton implementation of scaled dot-product attention.
- Forward and backward kernels with causal masking support.
- Benchmark scripts comparing Triton kernels with official FlashAttention-2.
- Detailed performance collection for different sequence lengths.
- Pre-generated CSV, PNG, and HTML outputs for quick inspection.

## Repository Layout

- `flash_attention.py` - core Triton attention implementation.
- `flash_attention_standard.py` - benchmark and comparison script with official FlashAttention-2.
- `benchmark.py` - simple inference benchmark on `deepseek-ai/DeepSeek-V2-Lite-Chat`.
- `benchmark_detailed.py` - detailed Triton vs FlashAttention-2 performance collection.
- `trition3.py` - an additional Triton-based attention implementation variant.
- `requirements.txt` - Python dependencies.
- `performance.csv`, `performance_plot.csv`, `final_comparison.csv`, `official_comparison.csv` - benchmark outputs.
- `performance.png`, `performance_plot.png`, `final_comparison.png`, `official_comparison.png` - generated plots.
- `results.html` - HTML summary of benchmark results.

## Requirements

- Python 3.9 or later.
- A CUDA-capable NVIDIA GPU.
- PyTorch with CUDA support.
- Triton.
- `flash-attn` installed for comparison against the official implementation.

The benchmark scripts are designed for memory-hungry attention workloads. The PDF report used `DeepSeek-V2-Lite-Chat` for practicality, and recommended at least 16 GB of VRAM.

## Installation

```bash
git clone <your-repo-url>
cd flash_attention_test
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `flash-attn` cannot be installed from `requirements.txt` because of a CUDA or PyTorch mismatch, install the wheel that matches your local environment following the upstream FlashAttention instructions.

## Usage

Run the main benchmark:

```bash
python benchmark.py
```

Run the detailed kernel comparison:

```bash
python benchmark_detailed.py
```

Run the official comparison benchmark and generate plots:

```bash
python flash_attention_standard.py
```

The scripts write their outputs to CSV and plot files in the repository root.

## Experimental Setup

The PDF report describes the following benchmark configuration:

- Batch size: 4
- Number of heads: 12
- Head dimension: 64 or 128 depending on the script
- Sequence lengths: 1024, 2048, 4096, 8192
- Data type: FP16

## Summary

The reproduction shows that Triton can implement FlashAttention-2-style kernels with strong forward-pass performance and correct causal/non-causal behavior. The included benchmark artifacts show that Triton is competitive in several settings, while the official implementation can still be faster in some backward-pass cases.

## Notes

- `benchmark.py` uses `deepseek-ai/DeepSeek-V2-Lite-Chat` by default.
- You can change `model_id` in the script if you want to benchmark another model.
- The benchmark scripts assume a working CUDA environment and enough GPU memory to load the model and attention tensors.
