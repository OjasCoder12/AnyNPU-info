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
  4-row paired decode path, fused QKV/gate-up projections, RoPE sin/cos tables
  computed once per position, vectorized degree-6 polynomial exp for SiLU and
  softmax, and a persistent per-thread-count worker pool (default 3 threads on
  Apple Silicon, configurable with `--threads`).

## SmolLM-135M CPU benchmark (Apple M1, 8 GB)

Shared machine, CPU-only: Metal initialization fails in this VM, so Ollama
0.32.3 `smollm:135m` (Q4_0 GGUF, llama.cpp 4 threads, Accelerate BLAS) was run
with `OLLAMA_ARG_DEVICE=none LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu`.
AnyNPU ran HuggingFaceTB/SmolLM-135M safetensors with prompt `Hello`
(token id 19556), greedy, repeat penalty 1.1, 32 generated tokens. Requests
were interleaved cycle by cycle under the same system load:

| Runtime | Median tok/s | Best tok/s | Notes |
|---|---|---|---|
| Ollama `smollm:135m` Q4_0 (llama.cpp, 4 threads) | 350.4 | 426.6 | 7 tokens/request until EOS; decode-only speed |
| AnyNPU Q4 block-64 (default 3 threads) | **393.2** | **475.2** | Final alternating run, +10–12% median/best |
| AnyNPU Q8 block-64 (3 threads) | ~289 | ~300 | Coherent quality mode |
| AnyNPU F32 (3 threads) | ~29–46 | — | Exact reference; memory-bound |

Previous scalar F32 engine: 6.57 tok/s. Single-thread Q4 now ~242 tok/s; the
default 3-thread pool reaches ~393–462 tok/s at 32 tokens (~334 tok/s at 128
tokens as attention grows).

**Honest caveats:** results depend heavily on background load — at load average
~3.3 AnyNPU was 458.8 vs Ollama 416.2 tok/s (+10%); at load ~7 it was 358.8 vs
Ollama 398.7 tok/s (-10%). Treat it as parity-to-slightly-faster under moderate
load, not a guaranteed win. Q4 is lossy on this tiny model: plain greedy
sampling degenerates into repetition; `--repeat-penalty 1.1` produces coherent
text. Q8 is the quality-preserving reduced-memory mode. GPT-2 is detected but
not executed; a Rust-native BPE tokenizer, FlashAttention, GPU/NPU offload,
device-resident weights and tiled prefill GEMM are not implemented and are
reported as such by `anynpu llm info`.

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

Test status in the main repository: Rust 81 passed; Python base 359 passed,
24 skipped; with optional tools 383 passed; smoke 20 passed, 1 skipped; ruff
clean. No release/tag was created for this change set.
