# Advanced features and design rationale

This page explains what makes AnyNPU's approach different from a thin wrapper around ONNX Runtime or a simple model loader — and where the honest boundaries are.

## Comparison with common approaches

| Concern | Thin provider wrapper / vendor SDK sample | Plain ONNX Runtime loader | Plain PyTorch training script | AnyNPU's approach |
|---|---|---|---|---|
| Choosing an NPU/GPU/CPU backend | Hard-coded provider or manual `providers=[...]` list | Caller supplies providers; failures surface one at a time | Caller picks device manually (`cuda`, `cpu`, ...) | OS hardware detection + provider catalog + ranked candidates + recorded fallback attempts + explicit `--strict-npu`/`--no-fallback` controls |
| Knowing the winner is correct | Assumed | Caller writes comparisons | Assumed | Parity-checked benchmarking against a CPU reference (`--atol/--rtol`) and cached winner per model hash/platform/mode/runtime |
| Model formats | One format per sample | ONNX only | PyTorch only | Universal `AutoModel` across ONNX/bundles, Hugging Face pipelines, TorchScript and scikit-learn; `anynpu import` converts/creates portable bundles |
| Training acceleration | Hard-coded mixed precision/optimizer | Not applicable | Caller hand-tunes AMP, accumulation, threads, compile | Adaptive Training Engine profiles device, searches up to N distinct policies, measures median step time with successive halving, explains bottleneck, executes with AMP/accumulation/clipping/resume, saves reusable policy + report |
| Large models on low RAM | Not handled or vendor-specific | Whole session weights loaded into RAM | Whole model in RAM | Disk-backed ONNX stages + default one-stage LRU cache + memory budget + activation release + stats; stages execute through the same NPUDriver |
| Long-running inference | Process restart per call | Recreate session | Recreate model | Persistent HTTP server with warm sessions, LRU cache, model-change invalidation, token auth, JSON/NPZ API |
| NPUs without training support | Not supported | Not applicable | Needs PyTorch NPU plugin | `train-head`: extract features on any NPU provider, train portable CPU linear head (frozen-backbone linear probing) |
| Quantization for NPUs | Manual vendor tooling | Separate tools | N/A | `anynpu prepare`: static shape fixing, QDQ (uint8/uint16 activations, uint8/int8 weights, per-channel, synthetic or real calibration), dynamic weight-only quantization, validation report |
| Extending to new silicon | Fork/patch wrapper | Custom EP C++ work | Custom device plugin | `anynpu.providers` Python entry-point registry, provider spec catalog, alias/ranking integration |
| Observability | Log lines | Errors only | Print statements | Structured JSON for every command: hardware/capability report, provider attempts, parity diff, tuning trials/CI, real ORT trace per-op profiling, training search trials/diagnosis, low-RAM stage stats, server metrics |
| Native runtime layer | None (Python only) | C++ EP internals | PyTorch C++ | Std-only Rust workspace behind a versioned C ABI: capability contracts, bounded memory manager, quantization/SafeTensors/scheduler crates and an optimized CPU LLM engine with paged KV, continuous batching, Q4/Q8 SDOT kernels and repeat-penalty sampling |

## The Adaptive Training Engine: why this combination is uncommon

Most training scripts either use PyTorch defaults or apply one hand-picked trick (for example, enabling AMP). The Adaptive Training Engine instead treats training acceleration as a **policy search problem with an explainability layer**:

1. **Capability probing instead of version assumptions** — optimizer modes (`fused`, `foreach`, `legacy`) are probed by constructing a real optimizer on the target device; precision/TF32/GradScaler/oneDNN capabilities come from runtime APIs.
2. **Workload-faithful search** — every candidate keeps the same effective batch (`micro_batch × grad_accum`), and the demo uses a deterministic chunk-size-invariant batch stream, so candidates measure speed rather than different data or batch sizes.
3. **Statistically cautious selection** — successive-halving screening (cheap short trials) plus finalist re-measurement (longer trials) and a 0.5% selection margin; the plain baseline remains selected unless a candidate clearly beats it.
4. **Bottleneck explanation** — changed knobs between baseline and winner are mapped to a measured bottleneck class with supporting per-knob evidence, failure analysis and recommendations.
5. **Safety and reproducibility** — runtime knobs snapshotted and restored, failed trials recorded rather than hidden, policy JSON saved and validated, full search report retained, checkpoints restore optimizer/scheduler/scaler and data-stream position.
6. **Exact execution semantics** — gradient accumulation is normalized so `k` micro-batches equal one full-batch optimizer step for mean losses; CUDA fp16 uses GradScaler with unscale-before-clipping; non-finite loss raises.

The result is not just "faster training maybe" — it is a reusable, inspectable record of *what was tried, what was measured, why the winner won, and how to reproduce it*.

## Low-RAM staged execution: why it is more than mmap

Mapping a weight file does not by itself stop ONNX Runtime from materializing all weights at session creation, and it does not bound provider memory. AnyNPU's low-RAM design works at the graph level:

- partitions the ONNX graph into stages at **safe typed boundaries**, respecting weight budgets;
- writes each stage as a **self-contained normal ONNX model**, so any execution provider works without kernel changes;
- loads stages on demand through `NPUDriver` (provider selection/fallback/caches still apply);
- bounds loaded weight memory with a **configurable LRU stage cache** (default: one stage);
- **releases intermediate activations** after their last consumer stage instead of keeping them for the entire model;
- exposes **stage byte accounting and cache statistics** so the memory/latency trade-off is measurable and testable;
- supports skip connections and outer-scope subgraph captures with liveness analysis, and falls back to larger or single stages when types are unknown.

## Universal runtime and portability

- **Bundles (`anynpu.json`)** make a model directory self-describing, copyable and releasable, with path confinement and staging builds.
- **`anynpu import`** handles ONNX files/URLs, Hugging Face ONNX repos, Hugging Face pipeline dirs/repos, Optimum ONNX export, TorchScript bundles and ONNX export, and sklearn/joblib models.
- **`train-head`** turns inference-only NPUs into useful transfer-learning accelerators: NPU feature extraction with fixed-batch padding, NumPy linear-head training, portable `.npz` head.
- **Server** makes warm compiled sessions accessible from any language over JSON/NPZ HTTP with LRU eviction and model-change invalidation.

## Engineering principles

1. **Measure, don't guess.** Provider selection and training policies are decided by measurements with parity checks; small models often win on CPU and that is reported honestly.
2. **Explain every decision.** Structured reports expose attempts, errors, timings, parity diffs, bottlenecks and stage statistics.
3. **Fail safe, not silent.** Fallback chains record why each candidate failed; stale caches self-heal; unsupported training candidates are skipped with reasons.
4. **One driver path.** Inference, low-RAM stages, linear probing, benchmarks, server and preparation all use the same provider-aware driver.
5. **No inflated claims.** AnyNPU is a user-mode runtime layer, not a kernel driver; GPU/NPU training and vendor EP paths are contract-tested and simulated where physical hardware was unavailable; low-RAM figures are stage byte accounting, not OS RSS.

## Honest limitations

- Vendor OS drivers/runtimes are still required; AnyNPU does not replace them.
- NPU-accelerated inference is ONNX/bundle based; Hugging Face/TorchScript run on native PyTorch devices unless exported to ONNX.
- Training acceleration search was verified on physical CPU for this release; CUDA/ROCm/XPU/MPS/NPU plugin branches follow documented PyTorch contracts and are unit-tested with synthetic profiles, not run on physical GPUs/NPUs here.
- Mixed precision and TF32 can change convergence; validate accuracy on your task.
- Low-RAM staging is ONNX-only, requires `onnx` for preparation, duplicates weights on disk, and trades reload latency for RAM unless more stages are cached.
- `bench`/`tune` operate on source ONNX models/bundles; low-RAM plans run through `run`, `infer`, `AutoModel` and `NPUDriver`.
- The Rust LLM engine is a CPU implementation (no FlashAttention, GPU/NPU offload, device-resident weights, tiled prefill GEMM or Rust-native BPE tokenizer yet). A separate PyTorch accelerator backend (`anynpu.torch_llm`) adds CUDA/MPS/CPU execution and measured **21,548.32 tok/s aggregate** on a Tesla T4 at batch 1536 (99.8% avg / 100% max GPU utilization; verification runs 18.6k–21.8k), vs Ollama 515.83 tok/s single-stream on the same T4; single-stream AnyNPU Torch measured 118.91 tok/s (151.67 tok/s earlier same-commit run) with compiled static KV-cache generation, so the 21.5k figure is batched aggregate and Ollama's Q4_0 runtime is still faster single-stream. Its Q4 mode is lossy on tiny models (SmolLM-135M greedy output degenerates without repeat penalty 1.1; Q8/F32 are quality references), and CPU throughput varies with shared-machine load: the public 30-cycle CPU benchmark measured 441.5 tok/s aggregate mean vs Ollama Q4_0 396.2 tok/s (+11.5% aggregate, +12.3% paired median, 22/30 wins), while smaller or heavy-load runs ranged from +3.5% to about −10%. GPU/Metal was not measured for the Rust engine because Metal initialization fails in this VM.
- Capability declarations for vendor NPU/GPU providers are conservative (`implemented_hardware_validation_pending`); only CPU ONNX Runtime, PyTorch CPU, Core ML EP trace and CPU Rust/PyTorch paths were physically run here.

See [FAQ.md](FAQ.md) for the full verification and limitation summary and [NATIVE_RUST_LLM.md](NATIVE_RUST_LLM.md) for the native core and LLM benchmark details.
