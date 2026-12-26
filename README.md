# AnyNPU-info

**Architecture, diagrams and deep-dive documentation for [AnyNPU](https://github.com/OjasCoder12/AnyNPU) — a cross-platform NPU runtime driver, universal model runtime, adaptive training engine and low-RAM staged execution layer.**

This repository is the documentation companion to the main AnyNPU code repository. It explains *how* the system works, *why* it is built this way, and where the boundaries are, using diagrams, worked examples and implementation-linked explanations. There is no application code here — only documentation and diagrams.

[Main code repository](https://github.com/OjasCoder12/AnyNPU) · [Releases](https://github.com/OjasCoder12/AnyNPU/releases) · [AnyNPU 1.0.0](https://github.com/OjasCoder12/AnyNPU/releases/tag/v1.0.0)

---

## Contents

| Document | What it explains |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Layered design, module boundaries, provider selection, fallback and extension points |
| [Inference pipeline](docs/INFERENCE.md) | NPU detection, provider ranking, parity-checked tuning, universal `AutoModel`, bundles, server and quantization |
| [Adaptive Training Engine](docs/TRAINING.md) | Profile → search → diagnose → execute/checkpoint, search space, gradient-accumulation equivalence, saved policies and reports |
| [Low-RAM staged execution](docs/LOWRAM.md) | Disk-backed ONNX stages, safe graph cuts, bounded LRU cache, activation release, plan format and memory accounting |
| [Advanced features](docs/ADVANCED-FEATURES.md) | Why the architecture is different from a thin provider wrapper or a plain session loader |
| [Native Rust core and fast CPU LLM runtime](docs/NATIVE_RUST_LLM.md) | Versioned capability contracts, real ORT profiling, memory manager, confidence tuning, Rust crate workspace, Q4/Q8 SDOT kernels, public SmolLM-135M benchmark vs Ollama ([result](docs/BENCHMARK_RESULT.md)) and honest caveats |
| [FAQ and verification](docs/FAQ.md) | Honest answers about scope, hardware coverage, measured results and limitations |
| [Diagram index](docs/DIAGRAMS.md) | All diagrams in this repository with their sources |

---

## Architecture at a glance

![AnyNPU architecture overview](diagrams/architecture.svg)

AnyNPU is a **user-mode runtime layer**, not a kernel driver. It sits between models and the vendor software stacks already installed on the machine, and makes them behave as one accelerator. Vendor OS drivers and runtimes (Qualcomm QNN, Intel OpenVINO, AMD Vitis AI / Ryzen AI, Apple Core ML, Android NNAPI, CUDA, ROCm, PyTorch device plugins) are still required; AnyNPU detects them, configures them, verifies them with measurements, and falls back safely when one cannot run the model.

On top of the Python ONNX Runtime orchestrator, the main repository now ships a **std-only Rust workspace** (`anynpu-core`, `anynpu-api`, `anynpu-cli`, `anynpu-device`, `anynpu-memory`, `anynpu-tensor`, `anynpu-scheduler`, `anynpu-model`, `anynpu-llm`, `anynpu-bench`, `anynpu-quant`, `anynpu-python`) reached through a small versioned C ABI. It provides capability contracts, a bounded memory manager, profiling/tuning statistics, SafeTensors integrity, quantization kernels and an optimized CPU transformer engine; see [Native Rust core and fast CPU LLM runtime](docs/NATIVE_RUST_LLM.md).

```mermaid
flowchart TB
  subgraph Models["Models and interfaces"]
    M1["ONNX and AnyNPU bundles"]
    M2["Hugging Face pipelines"]
    M3["TorchScript"]
    M4["scikit-learn / joblib"]
    M5["CLI and HTTP API"]
  end

  subgraph Runtime["AnyNPU runtime layer"]
    R1["Universal AutoModel and import/export"]
    R2["NPUDriver: plan, session, fallback"]
    R3["Tuning and parity verification"]
    R4["Adaptive Training Engine"]
    R5["Low-RAM staged execution"]
    R6["Server, preparation, linear probing"]
  end

  subgraph Adapters["Runtime adapters"]
    A1["ONNX Runtime execution providers"]
    A2["PyTorch training devices"]
    A3["Local storage, bundles and caches"]
  end

  subgraph Hardware["Hardware"]
    H1["NPUs"]
    H2["GPUs"]
    H3["CPU"]
  end

  M1 --> R1
  M2 --> R1
  M3 --> R1
  M4 --> R1
  M5 --> R2
  M5 --> R4
  M5 --> R5
  R1 --> R2
  R2 --> A1
  R3 --> A1
  R4 --> A2
  R5 --> R2
  R5 --> A3
  R6 --> R2
  R6 --> A1
  A1 --> H1
  A1 --> H2
  A1 --> H3
  A2 --> H1
  A2 --> H2
  A2 --> H3
```

---

## Advanced systems

### 1. NPU driver and measured provider selection

A provider is never chosen because it is an NPU; it is chosen because it can run the model correctly and fastest on this machine.

```mermaid
flowchart LR
  D["Detect OS hardware"] --> R["Rank provider candidates"]
  R --> S["Create session with provider options"]
  S -->|fails or silently dropped| F["Record attempt and fall back"]
  F --> S
  S -->|works| P["Check output parity vs CPU reference"]
  P -->|mismatch| X["Reject candidate"]
  P -->|ok| T["Measure latency and cache winner"]
  T --> U["run / infer uses cached winner"]
```

Key ideas documented in [docs/INFERENCE.md](docs/INFERENCE.md):

- OS-specific hardware probes for macOS (Apple Neural Engine), Windows (CIM/PnP: Hexagon, Intel AI Boost, Ryzen AI, Hailo, Ascend), Linux (PCI class `0x1200`, `/sys/class/accel`, `/dev/rknpu`) and Android (NNAPI).
- A provider catalog with aliases, install hints, tier/priority ranking and hardware-match scoring; modern ONNX Runtime plugin EPs (OpenVINO `OrtEpDevice` bound to the NPU device) plus legacy EPs.
- Provider-specific options and performance modes (`latency`, `throughput`, `efficiency`) and compilation caches (Core ML, OpenVINO, Vitis AI, QNN context models with stale-cache self-healing).
- Parity-checked tuning: each candidate is compared with the CPU reference using `--atol/--rtol`; a fast-but-wrong provider loses. The winner is cached per model hash, platform, mode and runtime version.

### 2. Adaptive Training Engine

Picking a training device is not the whole problem. The Adaptive Training Engine measures acceleration policies for the actual workload and explains why the winning policy won.

![Adaptive Training Engine pipeline](diagrams/adaptive-training-engine.svg)

```mermaid
flowchart LR
  P["1 Profile device"] --> G["2 Generate distinct policies"]
  G --> S["3 Screen all candidates"]
  S --> F["Re-measure top finalists"]
  F --> D["4 Diagnose bottleneck"]
  D --> E["5 Execute with AcceleratedTrainer"]
  E --> C["Checkpoint + resume position"]
  E --> O["policy.json and search-report.json"]
```

What makes it different:

- **Fixed effective batch**: micro-batch × gradient accumulation choices keep `B = b × k` constant, so comparisons measure speed rather than accidental batch changes. For a sample-mean loss, `k` micro-batches each scaled by `1/k` produce the same gradient as one full-batch step (covered by a numerical test).
- **Search dimensions**: precision (`fp32`/`bf16`/`fp16`), micro-batch splits (up to 5 divisors), probed optimizer modes (`fused`/`foreach`/`legacy`), CPU thread counts, oneDNN/MKLDNN toggle, CUDA TF32, fp16 reduced-precision reduction, `channels_last` for conv tasks and optional `torch.compile`.
- **Successive halving**: short screening pass over all candidates, then longer re-measurement of the best finalists; median optimizer-step time decides. A candidate replaces the baseline only if it beats it by more than 0.5% (noise guard).
- **Explainable diagnosis**: changed knobs relative to the baseline map to measured bottleneck classes (`compute-precision`, `optimizer-overhead`, `cpu-thread-scaling`, `step-granularity`, `cpu-kernel-library`, `matmul-tf32`, `fp16-reduction`, `memory-layout`, `kernel-fusion`, `multi-factor`, `baseline-optimal`), with evidence, failures and recommendations.
- **Safe execution**: autocast + GradScaler where applicable, gradient clipping, optimizer modes, non-finite loss check, and checkpoint/resume that restores model/optimizer/scheduler/scaler state plus the deterministic batch-stream position.
- **Reproducible artifacts**: saved policy JSON (`anynpu-training-policy-v1`) and full report JSON (`anynpu-training-search-report-v1`); runtime globals snapshotted before search and restored in `finally`.

Worked example: on the development Apple Silicon CPU, `anynpu train --demo --trials 100` evaluated 100/100 requested policies, selected `fp32,mb64x1,opt=fused,threads=1`, and improved median optimizer-step time from **0.533 ms to 0.199 ms (2.68×)** with diagnosis `multi-factor` (fused AdamW + CPU threads). Timings vary by machine and workload; this is a mechanism validation on the demo task, not a promise for every model.

Full details and verified CPU numbers: [docs/TRAINING.md](docs/TRAINING.md).

### 3. Low-RAM staged ONNX execution

A normal ONNX Runtime session loads every weight tensor into RAM before running. With `--low-memory`, AnyNPU splits the graph into disk-backed stages and loads only the stage currently executing.

![Low-RAM staged ONNX execution](diagrams/lowram-staged-execution.svg)

```mermaid
sequenceDiagram
  participant C as Caller
  participant S as LowRAMSession
  participant D as NPUDriver
  participant P as Disk plan stages
  participant R as RAM / provider session

  C->>S: run(feeds)
  loop each stage in order
    S->>R: is stage already in LRU cache?
    alt cache miss
      S->>D: create_session(stage_file)
      D-->>S: SessionBundle (provider selected / fallback applied)
      S->>R: load only this stage's weights
    end
    S->>R: execute stage with its declared inputs
    R-->>S: stage outputs
    S->>S: collect graph outputs, release tensors whose last consumer finished
    S->>R: evict least-recently-used stage if over budget
  end
  S-->>C: model outputs + stats()
```

What makes it different:

- **Real graph partitioning**: ONNX shape inference types intermediate tensors; nodes are scanned topologically and a stage is cut only when the weight budget is reached *and* every boundary tensor crossing the cut has known type/shape information. Skip connections stay alive across stages as runner-held tensors; unrelated tensors are not carried.
- **Stage files are normal ONNX models**: each stage contains only its nodes and the initializers they read (plus tensor attributes such as `Constant` values). They run through the same `NPUDriver` path as any model, so all execution providers, fallback rules and provider caches apply per stage.
- **Bounded RAM by default**: the default stage cache holds **one** stage session; `--memory-budget-mb` and `--max-loaded-stages` raise the LRU cache cap when RAM allows. A single stage larger than the budget is still loaded alone.
- **Activation release**: boundary and intermediate tensors are dropped after their last consumer stage instead of living for the whole model.
- **Portable plan directory**: `lowram.json` (format `anynpu-lowram-plan-v1`) records model input/output metadata, stage list, sizes, source hash and notes; `stages/stage_NNN.onnx` holds the slices. Plans are auto-cached under `~/.anynpu/lowram/<model>-<hash>/` when using `--low-memory`, or written explicitly with `anynpu lowram prepare`.
- **Measured fixture checks**: on the bundled `tiny_mlp.onnx` (848 initializer bytes), a 300-byte budget produced 2 stages with peak loaded 805 of 1,331 total stage bytes and exact output parity; a synthetic residual model tested at three budgets matched the normal ONNX Runtime session every time, including the 100-byte budget's 4 stages with 415 of 1,257 bytes peak. These are small-fixture mechanism checks, not multi-gigabyte RSS benchmarks.

Full algorithm, plan format, commands and limitations: [docs/LOWRAM.md](docs/LOWRAM.md).

### 4. Universal runtime, serving, quantization and linear probing

```mermaid
flowchart TB
  S["Source: local file, URL, HF repo, TorchScript, sklearn"] --> I["anynpu import"]
  I --> B["Portable bundle (anynpu.json)"]
  B --> U["AutoModel / anynpu infer"]
  O["Any ONNX model or bundle"] --> R["NPUDriver session"]
  R --> SV["anynpu serve: warm HTTP sessions + LRU + token auth"]
  O --> PR["anynpu prepare: static shapes + QDQ/dynamic quantize"]
  O --> TH["anynpu train-head: NPU feature extraction + CPU linear head"]
  U --> R
  U --> HF["Hugging Face pipeline (best PyTorch device)"]
  U --> TS["TorchScript (best PyTorch device)"]
  U --> SK["scikit-learn (CPU / joblib mmap best effort)"]
```

- **One interface across frameworks** (`AutoModel`, `anynpu infer`) with framework detection, bundle manifests, path confinement and staging builds.
- **Import/export** for ONNX files and URLs, Hugging Face ONNX repos, Hugging Face pipeline directories/repos, Optimum ONNX export, TorchScript bundles or ONNX export, and scikit-learn/joblib bundles.
- **Frozen-backbone linear probing** (`train-head`): run a feature-extracting ONNX backbone on any NPU provider, train a portable NumPy linear head on CPU, save/load `.npz` head.
- **Persistent local server**: warm sessions over HTTP JSON/NPZ with LRU eviction, model-change invalidation, bearer auth, serialized accelerator access and live stats.
- **Preparation**: dynamic shape fixing and QDQ quantization (uint8/uint16 activations, uint8/int8 weights, per-channel, synthetic or real `.npz` calibration) with validation reports.

Details: [docs/INFERENCE.md](docs/INFERENCE.md) and [docs/ADVANCED-FEATURES.md](docs/ADVANCED-FEATURES.md).

### 5. Native Rust core, execution proof, memory and fast CPU LLM runtime

```mermaid
flowchart LR
  CLI["anynpu CLI / Python API"] --> ORT["ONNX Runtime execution providers"]
  CLI --> NAT["_native.py ctypes bridge"]
  NAT --> FFI["anynpu-python C ABI (versioned, panic-isolated)"]
  FFI --> CORE["anynpu-core contracts + worker pool"]
  FFI --> MEM["anynpu-memory bounded pool"]
  FFI --> BENCH["anynpu-bench bootstrap CI + workload keys"]
  FFI --> LLM["anynpu-llm transformer engine"]
  LLM --> KV["paged KV cache + prefix cache"]
  LLM --> Q["Q4/Q8 block-64 SDOT kernels"]
  LLM --> SCHED["continuous batching + chunked prefill"]
  ORT --> PROF["anynpu profile: per-op attribution + execution state"]
```

- **Capability contracts and reliability**: versioned `ProviderSpec` (contract version 1, optional minimum ONNX Runtime version), validated plugin loading with isolated failures and diagnostics, conservative capability declarations with explicit verified vs hardware-validation-pending labels, and provider conformance/health checks.
- **Execution proof**: `anynpu profile` parses real ONNX Runtime traces into per-op provider attribution, graph partitions, transfer events and `NPU_FULL`/`GPU_FULL`/`CPU_FULL`/`HYBRID`/`FALLBACK`/`UNKNOWN` states; missing attribution stays `UNKNOWN`. Core ML traces cannot prove internal ANE-vs-GPU placement, which is stated explicitly.
- **Confidence-aware tuning**: 14 workload dimensions, repeated trials with warmup, bootstrap 95% median CI and explicit minimum improvement margin; cache keys invalidate when hardware, driver/firmware, runtime versions, batch/sequence/dtype/quantization/concurrency or power state change.
- **Local web console and desktop app (`anynpu web`, `anynpu-desktop`)**: stdlib-only loopback app with automatic detection of local model directories and Ollama models (`GET /api/models`, scanning `~/models`, `./models`, `~/.anynpu/models`, Hugging Face cache, `OLLAMA_MODELS`/`~/.ollama/models` and `--models-dir` roots) with GGUF metadata parsing and one-click move into AnyNPU's own model store (`POST /api/models/import`), pre-filled into the model pickers, a multi-turn chat tab (conversation sidebar, system prompts, backend/token/temperature controls, safe markdown-lite rendering, regenerate, Markdown export, browser-local history, automatic context trimming), a benchmark dashboard (committed T4 and M1 results, metric-switchable scaling chart, searchable/sortable/paginated table with CSV/JSON export, live benchmark runner), local LLM generation through the Torch/Rust engines with a keyboard-accessible model picker and browser-local session history, and live backend/system status. The desktop launcher opens the same console in the browser with a control window; the first production release 1.0.0 ships prebuilt desktop apps with checksums alongside the wheel and source archive: macOS `.dmg` (arm64 and x86_64), Windows `.exe` (x64 and ARM64) and Linux `.tar.gz` (x86_64 and ARM64).
- **Fast CPU LLM runtime**: paged KV cache, prefix caching, continuous batching, chunked prefill, streaming/cancellation, repeat-penalty sampling, F32/Q8/Q4 block-64 weights, ARMv8.2 SDOT kernels (bias-corrected 4-row Q4 decode), NEON activation quantization/RMSNorm, group-3 fused attention, fused QKV/gate-up projections, cached RoPE tables, vectorized SiLU/softmax and a persistent worker pool. A separate PyTorch accelerator backend (`anynpu.torch_llm`) adds CUDA/MPS/CPU batched decode and a Triton int8 CUDA-graph single-stream decoder; verified on a Tesla T4 at 708.84 tok/s single-stream and 19,519.67 tok/s aggregate (batch 1024, 99.9–100% GPU utilization).
- **Measured honesty**: on Apple M1 CPU-only, the public 30-cycle counterbalanced benchmark measured AnyNPU Q4 block-64 at **441.5 tok/s aggregate mean** vs Ollama `smollm:135m` Q4_0 **396.2 tok/s** (**+11.5% aggregate, +12.3% paired median speedup**, 22/30 paired cycles won; best 551.3 vs 490.6 tok/s), up from 6.57 tok/s for the previous scalar engine. Shared-machine load varies results (smaller or heavy-load runs ranged from +3.5% to about −10%); Q4 is lossy and requires `--repeat-penalty 1.1` for coherent SmolLM-135M greedy output; Q8 is the quality-preserving reduced-memory mode. On a **Colab Tesla T4**, AnyNPU's PyTorch accelerator backend (`anynpu.torch_llm`, `anynpu llm bench --backend torch`) measured **708.84 tok/s median single-stream** (best 717.14; 5-run verification 709.15) — **1.36× faster than Ollama's 521.82 tok/s** on the same T4 — using a Triton int8 CUDA-graph decoder (int8 group-64 weight-only quantization, higher precision than Ollama Q4_0), and **19,519.67 tok/s median aggregate** at batch 1024 and 32 generated tokens (best 19,527.49; 99.9% avg / 100% max GPU utilization; fp16 batched path; earlier runs reached 21.5k), vs **521.82 tok/s median single-stream** for Ollama (37.41× aggregate). Single-stream decoding is greedy and limited to 256 positions; other settings fall back to fp16. No NPU LLM speedup is claimed.

Full details, raw data and caveats: [docs/BENCHMARK_RESULT.md](docs/BENCHMARK_RESULT.md) and [docs/NATIVE_RUST_LLM.md](docs/NATIVE_RUST_LLM.md).

### Colab Tesla T4 benchmark charts: AnyNPU Torch backend vs Ollama

![Colab T4: AnyNPU Torch batch scaling and GPU utilization](benchmarks/charts/t4_anynpu_scaling.png)

![Colab T4: aggregate and single-stream comparison](benchmarks/charts/t4_comparison_summary.png)

![Colab T4: Ollama 30-cycle throughput](benchmarks/charts/t4_ollama_cycles.png)

### SmolLM-135M CPU benchmark charts: AnyNPU vs Ollama

![SmolLM-135M benchmark summary: AnyNPU vs Ollama](benchmarks/charts/summary_comparison.png)

![Cycle-by-cycle decode throughput: AnyNPU vs Ollama](benchmarks/charts/throughput_by_cycle.png)

![Paired speedup per cycle: AnyNPU ÷ Ollama](benchmarks/charts/paired_speedup_by_cycle.png)

Red bars are the 8/30 cycles where Ollama was faster under shared-machine load.
Raw data and reproduction:
[benchmarks/smollm-135m-t4-colab.json](benchmarks/smollm-135m-t4-colab.json),
[benchmarks/smollm-135m-m1-cpu.json](benchmarks/smollm-135m-m1-cpu.json),
[docs/BENCHMARK_RESULT.md](docs/BENCHMARK_RESULT.md), and the main repository's
[benchmarks/README.md](https://github.com/OjasCoder12/AnyNPU/blob/main/benchmarks/README.md).

---

## End-to-end request flow

```mermaid
sequenceDiagram
  participant User as CLI / Python / HTTP client
  participant AM as AutoModel or NPUDriver
  participant HW as Hardware + runtime discovery
  participant Rank as Provider ranking
  participant DRV as NPUDriver session creation
  participant EP as ONNX Runtime provider
  participant Cache as Tuning cache

  User->>AM: run / infer model with inputs
  AM->>HW: detect NPU hardware and installed EPs
  HW-->>AM: ranked capability report
  AM->>Cache: look up tuned winner for model hash + mode
  Cache-->>AM: cached provider or none
  AM->>Rank: build candidate list (explicit or auto)
  Rank-->>DRV: ordered candidates with options
  loop until a session works
    DRV->>EP: create session with provider options / caches
    alt provider fails or is silently dropped
      EP-->>DRV: error / missing EP
      DRV->>DRV: record attempt, try next candidate
    else works
      EP-->>DRV: SessionBundle
    end
  end
  DRV-->>AM: SessionBundle (provider in use, attempts, load time)
  AM->>EP: run(feeds)
  EP-->>User: outputs (or staged stage-by-stage in low-RAM mode)
```

For low-memory plans, the same flow runs once per stage: `LowRAMSession` calls `NPUDriver.create_session(stage_file)` on demand, executes the stage, then evicts the least-recently-used stage while keeping graph outputs.

---

## Quick commands

```bash
# Diagnostics and inference
anynpu doctor
anynpu capabilities --json
anynpu profile model.onnx --provider cpu
anynpu run model.onnx --provider cpu --input x=@input.npy --output result.npz
anynpu bench model.onnx
anynpu tune model.onnx --cache

# Fast CPU LLM runtime (native Rust engine)
cd rust && cargo build --release --workspace && cd ..
python -m anynpu llm info
python -m anynpu llm bench MODEL_DIR --prompt "Hello" --max-tokens 32 --runs 3 --quantize-q4 --repeat-penalty 1.1 --json
python -m anynpu llm generate MODEL_DIR --prompt "Hello" --max-tokens 32 --quantize-q8 --repeat-penalty 1.1

# Universal models and bundles
anynpu import model.onnx -o model.anynpu
anynpu infer hf:org/text-model "this movie was great" --task text-classification
anynpu serve model=model.npu.onnx --cache --preload

# Adaptive Training Engine
anynpu train --demo --trials 100 --save-policy policy.json --search-report report.json
anynpu train --demo --policy policy.json

# Low-RAM staged execution (needs the onnx package)
anynpu lowram prepare big.onnx -o big.lowram --stage-mb 64
anynpu lowram info big.lowram
anynpu run big.lowram --provider qnn
anynpu run big.onnx --low-memory --memory-budget-mb 256
anynpu infer big.onnx --low-memory --provider cpu
```

---

## Design principles

1. **Measure instead of guessing.** Provider choice and training policy choice are decided by measured latency and verified parity, not by device names. `anynpu tune` verifies outputs against a CPU reference; the training engine compares policies against a measured baseline.
2. **Explain every decision.** Tuning results, fallback attempts, training bottleneck diagnosis, low-RAM stats and preparation reports are structured and available as JSON.
3. **Safe fallback over hard failure.** If an NPU runtime rejects a model, session options or cache files, AnyNPU records why and tries the next candidate unless fallback is disabled.
4. **One driver path for everything.** Inference, staged low-RAM stages, linear probing, benchmarking and the server all go through `NPUDriver` — so provider rules never diverge between commands.
5. **Honest boundaries.** AnyNPU is a user-mode runtime layer. It does not replace vendor drivers, does not magically make a tiny model faster on an NPU, and does not claim universal optimality for training policies. GPU training branches and vendor NPU runtimes follow documented contracts and are tested with simulated runtimes plus CPU/physical Apple Silicon tests in this release.

---

## Verification and limits (summary)

- **Real end-to-end on Apple Silicon macOS:** ONNX Runtime CPU + Core ML, Core ML EP execution trace, PyTorch CPU training, TorchScript, scikit-learn, local Hugging Face pipeline, server HTTP/NPZ/auth, QDQ preparation with `onnx`, Adaptive Training Engine 100-trial search, low-RAM staged execution with real ONNX + ONNX Runtime, Rust workspace tests and SmolLM-135M F32/Q8/Q4 generation on CPU.
- **Simulated/unit-tested vendor paths:** QNN, OpenVINO plugin and legacy, Vitis AI, Android NNAPI, CUDA, ROCm, DirectML and vendor PyTorch training plugins (`torch_npu`, `torch_mlu`, Habana) follow official contracts and are covered by unit tests with simulated runtimes or synthetic device profiles; they were not physically tested on vendor hardware for this release.
- **Test counts:** 359 Python tests pass and 24 optional tests skip in the base environment; 383 pass with optional extras (`onnx`, PyTorch, Transformers, scikit-learn); Rust workspace 81 passed; smoke test 20 passed, 0 failed, 1 skipped without `onnx`. Ruff clean.
- **LLM scope:** the Rust CPU engine is optimized for aarch64 SDOT (portable scalar fallback elsewhere) and has no FlashAttention, GPU/NPU offload, device-resident weights, tiled prefill GEMM or Rust-native BPE tokenizer; GPT-2 is detected but not executed. Q4 quality is lossy (greedy SmolLM output needs repeat penalty 1.1), Q8/F32 are accuracy references, and CPU throughput varies with shared-machine load.
- **Low-RAM scope:** ONNX models/bundles only; preparation transiently loads the whole model and writes a second copy of weights as stage files. Peak loaded bytes account for stage file sizes, not OS RSS.
- **Training scope:** accuracy changes from bf16/fp16/TF32 are not automatically validated; check loss curves. The demo search optimizes a tiny MLP; use `autotune_training` with your own `TrainingTask` for real workloads.

More candour: [docs/FAQ.md](docs/FAQ.md).

---

## Repository map

```
AnyNPU-info/
  README.md                         this overview, with diagrams and flows
  diagrams/
    architecture.svg                layered system overview
    adaptive-training-engine.svg    training profile → search → diagnose → execute
    lowram-staged-execution.svg     disk stages, RAM cache, timeline and memory comparison
  docs/
    ARCHITECTURE.md                 layers, module map, provider ranking, fallback, extension points
    INFERENCE.md                    detection, tuning, universal AutoModel, bundles, server, quantization
    TRAINING.md                     Adaptive Training Engine deep dive, math, artifacts, limits
    LOWRAM.md                       staged execution deep dive, plan format, cache policy, stats, limits
    NATIVE_RUST_LLM.md              Rust core, profiling, memory, capabilities and fast CPU LLM benchmark
    ADVANCED-FEATURES.md            engineering comparison and design rationale
    FAQ.md                          scope, hardware coverage, verification and limitations
    DIAGRAMS.md                     diagram index and how each diagram maps to code
  LICENSE                           MIT
```

Main code repository layout (for reference): Python orchestration in `src/anynpu/` (`detect.py`, `providers.py`, `runtime.py`, `driver.py`, `tuning.py`, `capabilities.py`, `profiling.py`, `memory.py`, `llm.py`, `lora.py`, `training_engine.py`, etc.) and the std-only Rust workspace in `rust/crates/` (12 crates).

---

## License

MIT. See [LICENSE](LICENSE). AnyNPU is not affiliated with or endorsed by Apple, Qualcomm, Intel, AMD, Microsoft, Huawei, Google, Hugging Face or other vendors; all trademarks belong to their owners.
