# FAQ, verification and limitations

## Is AnyNPU a kernel driver?

No. It is a **user-mode runtime driver layer** primarily written in Python with a std-only Rust core reached through a versioned C ABI. It detects NPU hardware and installed vendor runtimes, configures ONNX Runtime execution providers and PyTorch training devices, creates sessions, verifies outputs and manages caches. You still install the vendor's OS driver and runtime (Qualcomm QNN, Intel OpenVINO, AMD Vitis AI / Ryzen AI, Apple Core ML, Android NNAPI, CUDA, ROCm, PyTorch NPU plugins, ...). AnyNPU never installs drivers or changes system settings.

## Does AnyNPU make every model faster on an NPU?

No. Small models can lose to CPU after session creation and copy overhead; some EPs reject ops and fall back to CPU per node or entirely. That is exactly why `anynpu tune` measures every candidate against a CPU reference, checks parity within `--atol/--rtol`, and only caches the fastest *correct* provider. `anynpu run --json` shows which provider actually ran and every failed attempt.

## How does the Adaptive Training Engine choose a policy?

It measures. It profiles the selected device (precision options, TF32, GradScaler, probed optimizer modes, CPU threads, oneDNN, channels_last, compile), generates up to N distinct policies at a fixed effective batch, measures a plain baseline, screens all candidates briefly, re-measures the best finalists longer, and selects the fastest finalist only if it beats the baseline by more than 0.5% in median optimizer-step time. Then it explains the changed knobs as a bottleneck class and executes with `AcceleratedTrainer`.

## Is the selected training policy optimal for my model?

Only for the measured workload, device and runtime. The built-in demo optimizes a tiny XOR MLP to validate the mechanism; for your own model, create a `TrainingTask` with your model/optimizer/loss/dataloader and call `autotune_training` (or reuse the saved demo policy shape as a starting point via `--policy`). Timings are noisy on shared machines; finalist re-measurement and the 0.5% margin reduce but do not eliminate noise.

## Does gradient accumulation change the training result?

For a sample-mean loss, no: with effective batch `B = b × k`, the engine divides each micro-batch loss by `k` before backward, so `k` micro-gradients sum to the full-batch mean gradient and the optimizer steps once per effective batch. A numerical test verifies that `8×1` and `4×2` produce matching losses and weights with the same seed and deterministic data stream. If your loss uses sum reduction instead of mean, normalize accordingly.

## How does low-RAM mode actually reduce RAM?

`anynpu lowram prepare` splits an ONNX graph into stages stored as separate small ONNX models on disk (each stage contains only its nodes and weights). At runtime `LowRAMSession` loads a stage only when its turn comes, runs it through the normal `NPUDriver`, releases intermediate activations after their last consumer stage, and evicts the least-recently-used stage according to the cache policy. By default only **one** stage session is loaded at a time; `--memory-budget-mb` and `--max-loaded-stages` can keep more stages cached if RAM allows.

## Does low-RAM mode load only one layer?

Not necessarily one layer — one **stage**. A stage is a contiguous graph slice whose weights fit the stage budget (`--stage-mb`, default 64 MiB, or `--stage-bytes` / `--max-nodes-per-stage`). Small layers may be grouped into a stage; a single large node can exceed the budget and becomes its own stage. Cuts are only made at graph boundaries where every crossing tensor has known type/shape information, so skip connections are handled correctly. If no safe cut is possible, the model becomes a single stage.

## Is low-RAM memory accounting the same as process RSS?

No. `peak_loaded_bytes` sums the file sizes of concurrently loaded stages as a proxy for weight RAM. It does not include ONNX Runtime allocator overhead, session optimization copies, or activation memory inside the currently executing stage. The fixture checks in this repository verify partitioning, cache eviction, activation release and output parity; no multi-gigabyte model OS-RSS benchmark was run for this release.

## Does low-RAM work for Hugging Face or TorchScript models?

`AutoModel(..., low_memory=True)` stages **ONNX** models/bundles through the low-RAM engine. For scikit-learn/joblib models it attempts `joblib.load(..., mmap_mode="r")` and falls back to normal loading if unsupported. Hugging Face pipelines and TorchScript currently use their framework's normal loading and ignore the flag.

## Does `bench` or `tune` accept a low-RAM plan?

`run`, `infer`, `AutoModel` and `NPUDriver.create_session` accept plan directories (auto-detected) or `--low-memory` for ONNX files. `bench` and `tune` create candidate sessions directly from a source ONNX model/bundle; run the source model for tuning and the plan for low-RAM execution.

## Does AnyNPU run LLMs? How fast is it?

Yes, through the std-only Rust `anynpu-llm` engine (`anynpu llm info/generate/bench`). It supports Llama/Mistral/Qwen2/SmolLM-style transformers, SafeTensors loading, paged KV cache with prefix caching, continuous batching with chunked prefill, streaming/cancellation, repeat-penalty sampling and F32/Q8/Q4 block-64 weights with ARMv8.2 SDOT kernels and a persistent CPU worker pool.

On Apple M1 (8 GB, CPU-only because Metal initialization fails in this VM), the public 30-cycle counterbalanced benchmark measured SmolLM-135M Q4 block-64 at **441.5 tok/s aggregate mean** vs Ollama `smollm:135m` Q4_0 **396.2 tok/s** (**+11.5% aggregate, +12.3% paired median speedup**, 22/30 paired cycles won; best 551.3 vs 490.6 tok/s), up from 6.57 tok/s for the previous scalar F32 engine. Shared-machine load varies results (a smaller 7-cycle run measured +3.5%, an earlier heavy-load run about −10%), so treat this as ~10–12% faster under the measured moderate-load conditions, not a guaranteed win. On a **Colab Tesla T4**, the PyTorch accelerator backend (`anynpu.torch_llm`) measured **708.84 tok/s median single-stream** (best 717.14; 5-run verification 709.15) with its Triton int8 CUDA-graph decoder — **1.36× faster than Ollama's 521.82 tok/s** on the same T4 — and **19,519.67 tok/s median aggregate** at batch 1024, 32 tokens, 99.9% avg / 100% max GPU utilization (fp16 batched path; earlier runs reached 21.5k; 37.41× aggregate vs Ollama single-stream). Single-stream uses int8 group-64 weight-only quantization (higher precision than Ollama Q4_0), is greedy and limited to 256 positions with fp16 fallback for other settings. Q4 is lossy: SmolLM-135M greedy output degenerates without `--repeat-penalty 1.1`; Q8 is the quality-preserving reduced-memory mode; F32 is the reference. FlashAttention, GPU/NPU offload for the Rust engine, device-resident weights and a Rust-native BPE tokenizer are not implemented yet and are reported honestly by `anynpu llm info`; GPU execution is provided by the separate PyTorch backend. Details: [BENCHMARK_RESULT.md](BENCHMARK_RESULT.md) and [NATIVE_RUST_LLM.md](NATIVE_RUST_LLM.md).

## What was actually verified?

**Tests and smoke test**

- Python base suite without `onnx`: **372 passed, 24 skipped**; with optional extras (`onnx`, PyTorch, Transformers, scikit-learn): **396 passed**.
- Rust workspace: **81 passed** (`cd rust && cargo test --workspace`); release build succeeds.
- Smoke test: **20 passed, 0 failed, 1 skipped** without `onnx`; lint clean.

**Real end-to-end on Apple Silicon macOS**

- ONNX Runtime CPU and Core ML execution providers.
- PyTorch CPU training, Adaptive Training Engine 100-trial search, gradient-accumulation equivalence, checkpoint resume, policy save/load/validation, CLI/JSON/search-report paths.
- Low-RAM staged execution with real ONNX + ONNX Runtime CPU EP: multi-stage preparation, manifest round-trip, output parity on the bundled MLP and a synthetic residual model, one-stage cache peak accounting, LRU cache hits, memory-budget eviction, activation release, auto-cache reuse, CLI/driver/AutoModel integration and error paths.
- Local Hugging Face pipeline, TorchScript, scikit-learn, QDQ preparation with `onnx`, server HTTP/NPZ/token auth, bundles/import.

**Simulated/unit-tested paths (not physically run on vendor hardware here)**

- Qualcomm QNN, Intel OpenVINO plugin and legacy EP, AMD Vitis AI, Android NNAPI, CUDA, ROCm, DirectML.
- Vendor PyTorch training plugins (`torch_npu`, `torch_mlu`, Habana HPU), Intel XPU, Apple MPS (MPS was built into the VM's PyTorch but unavailable in the VM), DirectML training.
- Hugging Face → ONNX export through Optimum (implemented via Optimum CLI; covered with a simulated CLI test).

## What are the biggest limitations?

- User-mode layer; vendor drivers/runtimes required.
- NPU inference is ONNX/bundle based; other model families run natively or need import/export to ONNX.
- Training acceleration search not physically tested on GPU/NPU hardware in this release; mixed precision/TF32 can affect accuracy.
- Low-RAM staging is ONNX-only, needs `onnx` to prepare, transiently loads the whole model during preparation, and writes a second copy of weights on disk.
- `anynpu serve` serializes accelerator jobs, has no built-in TLS, and serves ONNX/bundles only.
- Quantization accuracy depends on calibration data; validate prepared outputs against the float model.
- TorchScript archives, joblib/scikit-learn pickles and ONNX models are code-like input; only load trusted models.
- The Rust LLM engine is CPU-only (no FlashAttention/GPU/NPU offload/device-resident weights/native BPE/tiled prefill yet); Q4 is lossy and needs repeat penalty 1.1 on SmolLM-135M greedy, Q8/F32 are quality modes, and CPU throughput varies with background load. Vendor accelerator capability declarations remain hardware-validation-pending.

## How does the tuning cache work?

Key: workload-aware — `model SHA-256` plus architecture, backend, hardware, driver/firmware, runtime versions, mode, batch size, input/output sequence lengths, dtype, quantization, concurrency and power state. Values include the system fingerprint, measured workload, repeated-trial statistics, parity results and errors; selection uses bootstrap 95% confidence intervals and a minimum improvement margin (default 5%) with the CPU baseline as default. Writes are atomic to `~/.anynpu/tuning.json` (overridable via `ANYNPU_HOME`). A cached provider is ignored if it is no longer available or the workload fingerprint differs. `anynpu tuning --clear` deletes the cache. Use `anynpu profile MODEL` for real per-op execution attribution.

## Why use successive halving instead of measuring every policy fully?

Measuring every candidate with long runs is slow. A short screening pass rejects clearly slow policies cheaply; only top finalists are re-measured with more steps for an accurate decision. With the 0.5% margin and finalist re-measurement, the engine avoids selecting noise while keeping search quick (for the tiny demo, 100 trials take roughly 0.6 s on a laptop CPU).

## Why save policies and reports?

A saved policy (`anynpu-training-policy-v1`) lets later runs skip search and apply the validated configuration directly (`--policy`), with device/precision/batch validation. A search report (`anynpu-training-search-report-v1`) records every trial's policy, timing, status, loss, error and the diagnosis evidence, so results can be inspected, compared and audited.

## Why are diagrams provided as both Mermaid and SVG?

Mermaid blocks in the Markdown files render natively on GitHub and are easy to edit. The SVG files in `diagrams/` are static, high-contrast visual overviews that render anywhere without a Mermaid runtime. The diagram index in [DIAGRAMS.md](DIAGRAMS.md) maps each diagram to the code it describes.
