# Public benchmark results: AnyNPU vs Ollama on SmolLM-135M

Two results: the new **Colab Tesla T4** run using AnyNPU's PyTorch accelerator
backend (`anynpu.torch_llm`) and the earlier **Apple M1 CPU** run using the
Rust `anynpu-llm` engine. Old charts are kept below alongside the new T4 charts.

## Colab Tesla T4 (CUDA): AnyNPU Torch backend vs Ollama

**Headline: after adding compiled static KV-cache generation for single-stream
decode, AnyNPU's PyTorch accelerator backend measured 21,548.32 tok/s median
aggregate on a Tesla T4 — batch 1536 and 32 generated tokens, with 99.8%
average / 100% max GPU utilization.** Verification runs measured 20,917.87
tok/s (batch 1024, 32 tokens), 18,589.17 tok/s (batch 1024, 64 tokens) and
21,187.7 tok/s (batch 1536). On the same T4, Ollama `smollm:135m` (default
runtime, single-stream, `num_predict=32`) measured **515.83 tok/s median /
544.02 best** over 30 cycles. The batched aggregate is **41.77× higher**;
single-stream (batch 1) AnyNPU Torch improved from 33.32 tok/s to **118.91
tok/s median / 122.22 best** in the sweep (151.67 median / 165.14 best in an
earlier same-commit run), but Ollama remains **4.34× faster single-stream**
because its Q4_0 runtime (~86 MiB weights, fused CUDA kernels) is lower
precision than AnyNPU's fp16 (~270 MB). The 21.5k figure is batched aggregate
throughput, not single-user latency.

| Metric (Tesla T4, SmolLM-135M) | AnyNPU Torch backend | Ollama | Ratio |
|---|---|---|---|
| Aggregate decode throughput (best config) | **21,548.32 tok/s** (batch 1536) | 515.83 tok/s (single-stream) | **41.77×** |
| Best single run in sweep | 21,597.28 tok/s | 544.02 tok/s | 39.7× |
| GPU utilization | **99.8% avg / 100% max** | — | — |
| Single-stream decode (batch 1) | 118.91 tok/s (151.67 earlier same-commit run) | **515.83 tok/s** | Ollama 4.34× faster |
| Peak VRAM | 2,973 MiB (batch 1536) | — | — |

Raw data:
[`benchmarks/smollm-135m-t4-colab.json`](../benchmarks/smollm-135m-t4-colab.json).
Full method, configuration and caveats in the main repository:
[`benchmarks/README.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/benchmarks/README.md),
[`docs/COLAB_T4.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/docs/COLAB_T4.md),
and scripts
[`colab_t4_benchmark.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/colab_t4_benchmark.py),
[`benchmark_ollama_t4.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/benchmark_ollama_t4.py).

### Colab T4 charts

![Colab T4: AnyNPU Torch batch scaling and GPU utilization](../benchmarks/charts/t4_anynpu_scaling.png)

![Colab T4: aggregate and single-stream comparison](../benchmarks/charts/t4_comparison_summary.png)

![Colab T4: Ollama 30-cycle throughput](../benchmarks/charts/t4_ollama_cycles.png)

Charts are rendered from the raw JSON by
[`scripts/plot_t4_benchmark.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/plot_t4_benchmark.py).

### Colab T4 caveats

- The 21.5k result is aggregate batched decode throughput at batch 1024–1536,
  not single-stream latency; single-stream AnyNPU Torch is 118.91 tok/s
  (151.67 tok/s earlier same-commit run) vs Ollama 515.83 tok/s.
- Single-stream AnyNPU Torch uses compiled static KV-cache generation
  (`torch.compile` CUDA graphs, enabled by default on CUDA); the first compiled
  call takes about 60 s on the Colab 2-vCPU runtime and is excluded from timed
  decode.
- AnyNPU's Torch backend is PyTorch/Transformers, separate from the
  CPU-only Rust `anynpu-llm` engine.
- Ollama ran with default settings and only `num_predict=32`; some cycles
  stopped early at EOS (`eval_count` 11–17) but decode tokens/s uses
  `eval_count / eval_duration`.
- T4 runs are cloud/shared; repeated batched AnyNPU runs measured
  18.6k–21.8k tok/s.

## Apple M1 CPU: AnyNPU Rust Q4 engine vs Ollama

**Result: in a 30-cycle counterbalanced CPU benchmark on Apple M1, AnyNPU Q4
block-64 was ~10–12% faster than Ollama `smollm:135m` Q4_0 in paired
decode throughput.**

| Metric | AnyNPU Q4 block-64 | Ollama Q4_0 | Improvement |
|---|---|---|---|
| Paired speedup (median of per-cycle ratios) | — | — | **1.123× (+12.3%)** |
| Aggregate mean decode throughput | **441.5 tok/s** | 396.2 tok/s | **+11.5%** |
| Marginal median throughput | 473.7 tok/s | 413.5 tok/s | +14.6% |
| Best observed cycle | 551.3 tok/s | 490.6 tok/s | +12.4% |
| Paired cycles won | **22 / 30** | 8 / 30 | — |

Raw cycles, per-cycle ratios, load averages and full configuration:
[`benchmarks/smollm-135m-m1-cpu.json`](../benchmarks/smollm-135m-m1-cpu.json).
Benchmark script and methodology in the main repository:
[`benchmarks/README.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/benchmarks/README.md)
and
[`scripts/benchmark_smollm_vs_ollama.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/benchmark_smollm_vs_ollama.py).

### Apple M1 CPU charts

![Cycle-by-cycle decode throughput: AnyNPU vs Ollama](../benchmarks/charts/throughput_by_cycle.png)

![Paired speedup per cycle: AnyNPU ÷ Ollama](../benchmarks/charts/paired_speedup_by_cycle.png)

![Summary comparison: AnyNPU vs Ollama](../benchmarks/charts/summary_comparison.png)

Charts are rendered from the raw JSON by
[`scripts/plot_smollm_benchmark.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/plot_smollm_benchmark.py).

### Apple M1 CPU configuration

- Machine: Apple M1, 8 GB RAM, macOS arm64, shared/background-loaded
  environment (load average ~5–6 during the run).
- Runtime: **CPU-only** for both. Ollama's Metal initialization fails in this
  VM, so Ollama 0.32.3 ran with `OLLAMA_ARG_DEVICE=none
  LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu` (llama.cpp, 4 threads,
  Accelerate BLAS, Q4_0 weights).
- AnyNPU: Rust `anynpu-llm` engine on `HuggingFaceTB/SmolLM-135M` safetensors,
  Q4 block-64 weights, default 3 worker threads on Apple Silicon,
  `--repeat-penalty 1.1`, 32 generated tokens per request.
- Ollama: `smollm:135m` (Q4_0 GGUF, 85.8 MiB), `num_predict 16` (stops at EOS
  after 7 tokens), `repeat_penalty 1.1`, `temperature 0`, `seed 0`.
- Prompt: `Hello` (token id 19556), greedy; decode-only tokens/s compared
  (Ollama `eval_count / eval_duration`, AnyNPU `generated_tokens / decode_ms`).
- Method: 30 pairwise cycles with requests interleaved cycle by cycle and
  request order alternating each cycle to control for load drift.

### Apple M1 CPU honest caveats

- Shared machine: per-cycle paired ratios ranged from 0.649 to 1.876. A
  smaller 7-cycle run under different load measured +3.5% median, and an
  earlier heavy-load run measured about −10%. Treat this as ~10–12% faster
  under the measured moderate-load conditions, with parity-to-slower possible
  under heavy background contention — not a guaranteed win.
- AnyNPU Q4 is lossy on this 135M model: plain greedy sampling degenerates
  into repetition; `--repeat-penalty 1.1` produces coherent text. Q8/F32 are
  the quality-preserving modes.
- Ollama ran CPU-only because Metal failed in this VM; GPU/Metal performance
  was not measured for either runtime on the M1 host.
- The previous scalar F32 engine measured 6.57 tok/s; the optimized Q4 engine
  is roughly 67× faster in aggregate.

### Optimization behind the M1 result

- NEON SDOT Q4/Q8 block-64 kernels with bias-corrected 4-row Q4 decode.
- NEON-vectorized int8 activation quantization (with optional Q4 bias
  correction) and NEON RMSNorm.
- Fused three-query-head attention helpers (`dot3`/`axpy3`) with KV blocks
  walked once per layer across query heads, and in-place query/key slices in
  QKV output.
- Fused QKV/gate-up projections, cached RoPE tables, vectorized SiLU/softmax
  and a persistent worker pool (3 threads by default on Apple Silicon).
- Controlled single-thread CPU-time checks on 128 tokens showed about a 5%
  reduction from the latest NEON/attention changes versus the previous
  optimized build.
