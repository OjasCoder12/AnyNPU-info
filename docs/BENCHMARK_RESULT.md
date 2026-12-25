# Public benchmark result: AnyNPU vs basic Ollama on SmolLM-135M (CPU)

**Result: in a 30-cycle counterbalanced CPU benchmark on Apple M1, AnyNPU Q4
block-64 was ~10–12% faster than basic Ollama `smollm:135m` Q4_0 in paired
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

## Charts

![Cycle-by-cycle decode throughput: AnyNPU vs Ollama](../benchmarks/charts/throughput_by_cycle.png)

![Paired speedup per cycle: AnyNPU ÷ Ollama](../benchmarks/charts/paired_speedup_by_cycle.png)

![Summary comparison: AnyNPU vs Ollama](../benchmarks/charts/summary_comparison.png)

Charts are rendered from the raw JSON by
[`scripts/plot_smollm_benchmark.py`](https://github.com/OjasCoder12/AnyNPU/blob/main/scripts/plot_smollm_benchmark.py).

## Configuration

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

## Honest caveats

- Shared machine: per-cycle paired ratios ranged from 0.649 to 1.876. A
  smaller 7-cycle run under different load measured +3.5% median, and an
  earlier heavy-load run measured about −10%. Treat this as ~10–12% faster
  under the measured moderate-load conditions, with parity-to-slower possible
  under heavy background contention — not a guaranteed win.
- AnyNPU Q4 is lossy on this 135M model: plain greedy sampling degenerates
  into repetition; `--repeat-penalty 1.1` produces coherent text. Q8/F32 are
  the quality-preserving modes.
- Ollama ran CPU-only because Metal failed in this VM; GPU/Metal performance
  was not measured for either runtime.
- The previous scalar F32 engine measured 6.57 tok/s; the optimized Q4 engine
  is roughly 67× faster in aggregate.

## Optimization behind this result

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
