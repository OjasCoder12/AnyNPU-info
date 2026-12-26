# Native Rust core, profiling, memory and the fast CPU LLM runtime

The main AnyNPU repository now includes a std-only Rust workspace
(`rust/`, 12 crates) reached from Python through a versioned C ABI, alongside
the existing ONNX Runtime orchestration path. Full audit, defect list,
hardware matrix and limitations live in the main repository:
[`docs/ARCHITECTURE_AUDIT.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/docs/ARCHITECTURE_AUDIT.md),
[`docs/LLM_RUNTIME.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/docs/LLM_RUNTIME.md),
[`docs/HARDWARE_MATRIX.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/docs/HARDWARE_MATRIX.md),
[`docs/BENCHMARKING.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/docs/BENCHMARKING.md).

## What was added

### Capability contracts, reliability and execution profiling
- Versioned `ProviderSpec` contract (`contract_version = 1`, optional
  `min_ort_version`), validated plugin loading with isolated failures and
  `plugin_diagnostics()`; `anynpu doctor` and `anynpu capabilities` surface
  contract, health and diagnostic data.
- Conservative capability declarations per backend: operations, tensor
  formats, dtypes, quantization, memory (host/device/shared/unified,
  `zero_copy=false` unless proven), dynamic shapes, synchronization, graph
  compilation/cache, and separate inference/training support with explicit
  `implemented_and_verified` vs `implemented_hardware_validation_pending`
  labels. Provider availability is not treated as execution proof.
- `anynpu profile MODEL` parses a real ONNX Runtime trace into per-op provider
  attribution, graph partitions, transfer events, init/run timings and
  execution state (`NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`,
  `UNKNOWN`). Missing attribution yields `UNKNOWN`. A real Core ML EP trace on
  `tiny_mlp.onnx` attributed the profiled node to `CoreMLExecutionProvider`;
  the trace cannot prove ANE-vs-GPU internal placement, which is documented.
- `run_provider_conformance()` / `anynpu capabilities --health-check` check
  availability, session creation, execution and CPU parity.

### Confidence-aware benchmarking and workload tuning
- 14 workload dimensions (model hash/architecture, backend, hardware,
  driver/firmware, runtime versions, batch, input/output sequence lengths,
  dtype, quantization, concurrency, power state) in the tuning cache key and
  fingerprint validation.
- Repeated trials (default 3), warmup, cold-start, bootstrap 95% median CI,
  peak memory/CPU utilization, honest nullable accelerator/transfer/energy
  fields, execution-state verification flag.
- Conservative selection: an accelerated provider wins only with significant
  CI lower bound above `1 + min_improvement`; fewer than 2 samples can never be
  significant; CPU baseline remains otherwise.

### Memory subsystem
- Rust `anynpu-memory` bounded offset allocator with pooling/best-fit reuse,
  coalescing, fragmentation and utilization stats, RAII allocation handles,
  OOM errors, transfer accounting and synchronization. Python
  `anynpu.MemoryManager` uses the native handle via C ABI with a pure-Python
  fallback. It is not integrated into ORT IO binding; zero-copy is not claimed.

### Optimization of the Rust LLM engine (`anynpu-llm`)
- Transformer detection (llama/mistral/qwen2/smollm; gpt2 rejected),
  SafeTensors F32/F16/BF16 loading, paged KV cache with reference-counted
  prefix caching and worst-case admission, continuous-batching scheduler with
  priorities/chunked prefill/backpressure, streaming, cancellation and
  deterministic sampling now with repeat penalty.
- Weight formats F32, **Q8 block-64** and **Q4 block-64** (block size 64
  divides SmolLM-135M's 576/192/1536/49152 dimensions without padding).
- ARMv8.2 `SDOT` kernels on aarch64 (portable scalar fallback): Q4 packed
  bytes consumed directly by SDOT with precomputed `8*sum(qx)` bias correction,
  4-row paired decode path, NEON-vectorized int8 activation quantization with
  optional Q4 bias correction, NEON RMSNorm, fused three-query-head attention
  helpers (`dot3`/`axpy3`) with KV blocks walked once per layer and in-place
  query/key slices, fused QKV/gate-up projections, RoPE sin/cos tables computed
  once per position, vectorized degree-6 polynomial exp for SiLU and softmax,
  and a persistent per-thread-count worker pool (default 3 threads on Apple
  Silicon, configurable with `--threads`).

## SmolLM-135M CPU benchmark (Apple M1, 8 GB)

Shared machine, CPU-only: Metal initialization fails in this VM, so Ollama
0.32.3 `smollm:135m` (Q4_0 GGUF, llama.cpp 4 threads, Accelerate BLAS) was run
with `OLLAMA_ARG_DEVICE=none LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu`.
AnyNPU ran HuggingFaceTB/SmolLM-135M safetensors with prompt `Hello`
(token id 19556), greedy, repeat penalty 1.1, 32 generated tokens. The public
run used 30 pairwise cycles with request order alternating each cycle under
shared system load (~5–6):

| Metric | AnyNPU Q4 block-64 | Ollama Q4_0 | Improvement |
|---|---|---|---|
| Paired speedup (median of per-cycle ratios) | — | — | **1.123× (+12.3%)** |
| Aggregate mean decode throughput | **441.5 tok/s** | 396.2 tok/s | **+11.5%** |
| Marginal median throughput | 473.7 tok/s | 413.5 tok/s | +14.6% |
| Best observed cycle | 551.3 tok/s | 490.6 tok/s | +12.4% |
| Paired cycles won | **22 / 30** | 8 / 30 | — |

Other modes: AnyNPU Q8 block-64 (3 threads) ~240–300 tok/s (coherent quality
mode); F32 (3 threads) ~29–46 tok/s (exact reference, memory-bound). Previous
scalar F32 engine: 6.57 tok/s. Controlled single-thread CPU-time checks on 128
tokens showed about a 5% reduction from the latest NEON/attention changes
versus the previous optimized build.

**Honest caveats:** results depend heavily on background load — per-cycle
paired ratios ranged from 0.649 to 1.876. A smaller 7-cycle run under different
load measured +3.5% median, and an earlier heavy-load run measured about −10%.
Treat this as ~10–12% faster under moderate load conditions, with
parity-to-slower possible under heavy contention — not a guaranteed win. Q4 is
lossy on this tiny model: plain greedy sampling degenerates into repetition;
`--repeat-penalty 1.1` produces coherent text. Q8 is the quality-preserving
reduced-memory mode. GPT-2 is detected but not executed; a Rust-native BPE
tokenizer, FlashAttention, GPU/NPU offload, device-resident weights and tiled
prefill GEMM are not implemented for the Rust engine and are reported as such
by `anynpu llm info`.

**Colab Tesla T4 update:** a separate PyTorch accelerator backend
(`anynpu.torch_llm`, `anynpu llm bench --backend torch`, auto-selected on CUDA)
now runs Hugging Face causal LMs on CUDA/MPS/CPU and uses compiled static
KV-cache generation for single-stream decode. On a Colab Tesla T4 it measured
**21,548.32 tok/s median aggregate** at batch 1536, 32 tokens, with 99.8% avg /
100% max GPU utilization (verification runs 18.6k–21.8k tok/s), vs **515.83
tok/s median single-stream** for Ollama `smollm:135m` on the same T4 (41.77×
aggregate). Single-stream AnyNPU Torch measured 118.91 tok/s (151.67 tok/s
earlier same-commit verification), still slower than Ollama's Q4_0 runtime; the
21.5k result is batched aggregate, not single-user latency. The Rust engine
itself remains CPU-only. Charts and raw data:
[`benchmarks/README.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/benchmarks/README.md),
[`benchmarks/smollm-135m-t4-colab.json`](../benchmarks/smollm-135m-t4-colab.json),
and [`BENCHMARK_RESULT.md`](BENCHMARK_RESULT.md).

Raw data, configuration and reproduction:
[`benchmarks/smollm-135m-m1-cpu.json`](../benchmarks/smollm-135m-m1-cpu.json),
[BENCHMARK_RESULT.md](BENCHMARK_RESULT.md), and in the main repository
[`benchmarks/README.md`](https://github.com/OjasCoder12/AnyNPU/blob/main/benchmarks/README.md).

## Reproduce

```bash
# Build native library
cd rust && cargo build --release --workspace && cd ..

# Honest feature status
PYTHONPATH=src python3 -m anynpu llm info

# Maximum-token CPU benchmark (Q4, default 3 threads on Apple Silicon)
PYTHONPATH=src python3 -m anynpu llm bench MODEL_DIR \
  --prompt "Hello" --max-tokens 32 --runs 3 --warmup 1 \
  --quantize-q4 --repeat-penalty 1.1 --json

# Quality mode (Q8)
PYTHONPATH=src python3 -m anynpu llm generate MODEL_DIR \
  --prompt "Hello" --max-tokens 32 --quantize-q8 --repeat-penalty 1.1
```

Test status in the main repository: Rust 81 passed; Python base 362 passed,
24 skipped; with optional tools 386 passed; smoke 20 passed, 1 skipped; ruff
clean. No release/tag was created for this change set.
