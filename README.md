# 🚀 DynamicKV: Task-Aware Adaptive KV Cache Compression for Long-Context LLMs  

---


[![Paper](https://img.shields.io/badge/arXiv-2412.14838-b31b1b.svg)](https://arxiv.org/abs/2412.14838)  [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)]()

**DynamicKV** is a task-aware, layer-adaptive KV cache compression method for long-context LLM inference. It dynamically allocates KV cache budgets per layer based on task-specific attention patterns, achieving **~90% of FullKV performance with only 1.7% cache retention**.

> 💡 **Key Insight**: Different tasks (e.g., QA, summarization, code completion) exhibit distinct token importance distributions across transformer layers. Fixed-pattern compression (e.g., pyramid, sliding window) fails to capture this variability.

---

## 🔍 Method Overview

### Why DynamicKV?
Existing KV compression methods (e.g., StreamingLLM, PyramidKV) use **fixed retention patterns** across layers and tasks, ignoring task-specific attention dynamics.

### How It Works
1. **Dynamic Budget Allocation**: For each layer, retain top-K tokens based on attention scores with the most recent window.
2. **Progressive Cache Update**: Every `m` layers, globally re-normalize and adjust historical KV cache sizes to respect total memory budget.

### Advantages
- ✅ **Task-aware**: Adapts to QA, summarization, code, etc.
- ✅ **High compression**: 1.7% cache → 90% performance.
- ✅ **No training required**.
- ⌛️ **Plug-and-play**: Only modifies prefill phase; compatible with vLLM, FlashAttention.

---

## 📊 Model Comparison（LongBench, KV Cache = 512）

| Model | FullKV | StreamingLLM | H2O | SnapKV | PyramidKV | **DynamicKV (Ours)** |
|-------|--------|--------------|-----|--------|-----------|----------------------|
| Llama-3-8B-Instruct | 41.95 | 34.70 | 37.20 | 40.30 | 40.18 | **40.73** |
| Mistral-7B-Instruct-v0.2 | 42.71 | 30.06 | 37.37 | 40.71 | 40.47 | **40.90** |
| Qwen2-7B-Instruct | 40.71 | 29.65 | 35.63 | 38.47 | 38.19 | **39.16** |
| InternLM-2.5-7B-Chat-1M | 43.21 | 32.25 | 34.65 | 37.84 | 37.86 | **38.39** |

> 💡 **Conclusion**: DynamicKV **consistently outperforms SOTA** under extreme compression (6.9% context ratio).

### Needle-in-a-Haystack (32K context, 64 cache)
| Method | Accuracy |
|--------|----------|
| FullKV | 92% |
| StreamingLLM | 26% |
| PyramidKV | 72% |
| **DynamicKV** | **83%** |

---

## ⚡ Quick Start

### Install
```bash
git clone https://github.com/DreamMr/DynamicKV.git
cd DynamicKV
pip install transformers>=0.44.1
```

### Run Example
```bash
bash run/longbench/scripts/run_qwen2/run_qwen2_7b_instruct_dynamic_v11_maxpool.sh 
```

### Supported Models
- `meta-llama/Llama-3-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.2`
- `Qwen/Qwen2-7B-Instruct`
- `internlm/internlm2_5-7b-chat-1m`

---

## LongBench comparison and performance measurements

Pass configuration directories (the directories that directly contain datasets such as `qasper/`) to the comparison command. It reads the existing prediction files and writes `comparison.csv`. An existing run can be scored without a model or GPU. Add `--plot` to write `comparison.svg` when runs have paired LongBench predictions and measured cache sizes (requires Matplotlib).

```bash
python run/longbench/compare.py --results_dir results/qwen2-7b-instruct_dynamickv_v11_512_8_7_maxpool results/qwen2-7b-instruct_fullkv_512_8_7_maxpool --plot
```

Use `--profile_perf` with your usual `pred.py` command to collect measurements alongside new predictions. To add measurements to an existing run, pass the same model, dataset sampling, and compression arguments with `--perf_only`. This mode leaves the existing prediction files in place. Both commands use the same dataset and method directory names as the original runner.

```bash
python run/longbench/pred.py --model_path /path/to/qwen2-7b-instruct --model_name qwen2-7b-instruct --dataset_file data/LongBench --save_dir results --method dynamickv_v11 --max_capacity_prompts 512 --window_size 8 --kernel_sizes 7 --pooling maxpool --datasets qasper --perf_only --perf_repeats 3 --perf_max_examples 10 --perf_diagnostics
```

- Profiling requires one CUDA device and batch size 1. Cache measurements include backing storage, and the Prefill and Decode memory peaks use PyTorch's allocated-byte counters. Decode uses a deterministic continuation shared by matching prompts, with 128 forward steps by default. LongBench predictions continue to use the task's own stopping rules.
- `--perf_fixed_lengths 4096 8192 16384` measures exact synthetic input lengths derived from dataset prompts. Use a separate `--save_dir` for this workload. To build the quality–cache curve, profile the actual task input without this flag. The curve uses the shared measured samples for all included points in a model and split.
- Sidecars are named `<method>.perf.jsonl`. The run manifest records the settings, software versions and device. In the CSV, `quality_pair` reports paired task-score deltas and confidence intervals. `performance_pair` reports actual byte differences and the number of requests within 5% of the baseline's bytes. `equal_bytes_quality_pair` and `equal_length_quality_pair` show the corresponding paired quality comparisons when available. Default baselines are `dynamickv_v11` and `fullkv`. Fields for unavailable measurements are empty.
- Use `--datasets qasper_e` to evaluate the supplied LongBench-E file. The comparison tool detects `_e` directories and records. For older LongBench-E results without split labels, pass `--longbench_e` when comparing those directories.
- New cache implementations can expose `iter_kv_cache_metrics()` and yield `CacheLayer` records with cache tensors, metadata, and optional generation-tail tensors. For new selectors, use the optional `selection_trace()` observer to record per-head scores and final token positions in the separate diagnostic pass.

## 📚 Citation

If you find DynamicKV useful, please cite our paper:

```bibtex
@inproceedings{
    zhou2025dynamickv,
    title={Dynamic{KV}: Task-Aware Adaptive {KV} Cache Compression for Long Context {LLM}s},
    author={Xiabin Zhou and Wenbin Wang and Minyan Zeng and Jiaxian Guo and Xuebo Liu and Li Shen and Min Zhang and Liang Ding},
    booktitle={The 2025 Conference on Empirical Methods in Natural Language Processing},
    year={2025},
    url={https://openreview.net/forum?id=eDc56RuoC6}
}
```

> 🔗 **Code**: [https://github.com/DreamMr/DynamicKV](https://github.com/DreamMr/DynamicKV)  
> 📄 **Paper**: [arXiv:2412.14838](https://arxiv.org/abs/2412.14838)
