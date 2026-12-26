# Inference pipeline, universal runtime and serving

This document explains the inference side of AnyNPU end to end: hardware detection, provider ranking, parity-checked tuning, the universal `AutoModel` interface, bundles/import, quantization preparation, frozen-backbone head training and the persistent server.

## End-to-end inference flow

```mermaid
sequenceDiagram
  participant U as User / app
  participant D as NPUDriver
  participant DD as detect_hardware + discover_runtime
  participant P as rank_candidates
  participant S as create_session_bundle
  participant EP as ONNX Runtime provider
  participant T as tuning cache

  U->>D: create_session(model, provider=auto)
  D->>DD: inspect hardware and available EPs
  DD-->>D: HardwareReport + RuntimeInfo
  D->>T: lookup tuned winner (if enabled by caller)
  T-->>D: cached provider or none
  D->>P: rank candidates with options and fallback rules
  P-->>D: ordered Candidate list
  loop candidate in order
    D->>S: attempt session creation
    S->>EP: InferenceSession(model, sess_options, providers)
    alt session created and EP active
      S-->>D: SessionBundle
    else failure or EP silently dropped
      EP-->>S: error / provider list mismatch
      S-->>D: SessionCreationError + recorded Attempt
      D->>D: continue to next candidate
    end
  end
  D-->>U: SessionBundle (provider_id, ep_used, attempts, load_ms)
  U->>D: run_once(bundle, feeds)
  D->>EP: session.run(feeds)
  EP-->>U: outputs
```

## Hardware detection

`detect_hardware()` is read-only and OS-specific:

- **macOS:** Apple Silicon arm64 → Apple Neural Engine (confirmed).
- **Windows:** PowerShell CIM/PnP queries for `AI Boost`, `Ryzen AI`, `Hexagon`, `Hailo`, `Ascend`, `NPU Compute Accelerator`; falls back to CPU-model heuristics (Core Ultra, Ryzen AI / Ryzen 7040/8040 family, Snapdragon).
- **Linux:** `/sys/bus/pci/devices` entries with PCI class `0x1200` (processing accelerators) and known vendor IDs, `/sys/class/accel`, `/dev/rknpu`, plus CPU/SoC heuristics.
- **Android:** build properties and NNAPI hint.

The report includes per-device confidence (`confirmed` vs `inferred`), vendor, source and the processor description. `anynpu doctor` renders this along with runtime readiness and install hints.

## Provider catalog and ranking

Providers are defined in `providers.py` with tier, priority, EP names, vendor hints and install hints. Built-in providers: `coreml`, `qnn`, `openvino` (modern plugin EP and legacy), `vitisai`, `nnapi`, `cuda`, `rocm`, `directml`, `cpu`. Aliases map user-friendly names (`intel`, `amd`, `gpu`, `npu`, etc.) to canonical ids.

Ranking combines provider priority with hardware evidence (confirmed NPU match > inferred match > foreign NPU penalty > no NPU detected), and adds a plugin-EP bonus when an OpenVINO plugin has an enumerated NPU device. The resulting plan records skipped providers with reasons and hints.

Explicit selection rules:

- `--provider ID` validates that provider is available and either restricts execution to it or ranks it first with fallback.
- `--strict-npu` restricts candidates to NPU-tier providers and fails with an explanation if none is usable.
- `--no-fallback` prevents trying anything other than the selected/top candidate.

## Session options, modes and caches

- **Modes:** `latency` (default), `throughput`, `efficiency` map to vendor performance hints and QNN graph-finalization settings.
- **Defaults:** Core ML `MLProgram` + cache directory; OpenVINO plugin NPU device binding + `load_config` with cache dir; OpenVINO legacy `device_type=NPU` + graph optimization disabled; Vitis AI cache key; DirectML sequential execution and memory pattern disabled; QNN HTP options and context model caching.
- **QNN context cache:** the first cached run compiles and embeds a QNN context model at `<cache>/qnn/<model-hash>_ctx.onnx`; later sessions load it directly. If loading fails, the stale context file is removed and the session retries with the original model, then recreates the cache on a later run.
- **Cache retry:** if a vendor runtime rejects cache-related options, the session is retried once without cache and reports `cache_retry: true`.

## Parity-checked benchmarking and tuning

`benchmark_model` and `tune_model` follow the same structure:

```mermaid
flowchart TB
  A["Resolve model and CPU reference candidate"] --> B["Create CPU reference session"]
  B --> C["Build shared feeds (real or synthetic)"]
  C --> D["Run CPU reference outputs"]
  D --> E["For each candidate provider: create session, warmup, timed runs"]
  E --> F["Compare candidate outputs to reference within atol/rtol"]
  F -->|parity fail| G["Mark parity FAIL, do not select"]
  F -->|parity ok| H["Record mean/median/p95 latency, load time, speedup"]
  G --> I["Rank correct providers by median latency"]
  H --> I
  I --> J["Write tuning cache atomically (tune only)"]
```

- Parity uses `--atol` and `--rtol` (default `0.01`); max absolute/relative differences are reported.
- Tuning cache key: workload-aware — model SHA-256 plus architecture, backend, hardware, driver/firmware, runtime versions, mode, batch size, input/output sequence lengths, dtype, quantization, concurrency and power state; entries store system fingerprint, measured workload, every provider's repeated-trial statistics (bootstrap CI, cold start, peak memory/CPU) and errors. Selection requires a significant confidence interval improvement over CPU unless an explicit provider is requested.
- `anynpu profile MODEL` parses a real ONNX Runtime trace into per-op provider attribution and execution state (`NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`, `UNKNOWN`); missing attribution reports `UNKNOWN`. `anynpu capabilities` declares conservative per-backend capabilities and validation evidence.
- `anynpu run` consults the cache and prefers the cached winner only if that provider is currently available.
- Tiny models often lose to CPU after session/copy overhead; tuning exists so the result is measured rather than assumed.

## Universal `AutoModel` and bundles

```mermaid
flowchart LR
  S["Input source"] --> Detect{"Detect framework"}
  Detect -->|".onnx or ONNX bundle"| O["NPUDriver session (NPU/GPU/CPU)"]
  Detect -->|"HF dir/repo"| HF["Transformers pipeline on best PyTorch device"]
  Detect -->|".pt/.torchscript"| TS["torch.jit.load on best PyTorch device"]
  Detect -->|".joblib/.pkl"| SK["joblib model on CPU"]
  O --> Out["predict / predict_json"]
  HF --> Out
  TS --> Out
  SK --> Out
```

Bundle format (`anynpu.json`, `format: anynpu-model-bundle-v1`):

```json
{
  "format": "anynpu-model-bundle-v1",
  "name": "my-model",
  "framework": "onnx",
  "model": "model.onnx",
  "task": null,
  "source": "local:/path/model.onnx",
  "anynpu_version": "1.0.0",
  "inputs": [{"name": "input", "shape": [1, 8], "type": "tensor(float)"}],
  "outputs": [{"name": "logits", "shape": [1, 4], "type": "tensor(float)"}],
  "notes": []
}
```

- Frameworks: `onnx`, `torchscript`, `hf`, `sklearn`.
- `model` can be a relative file inside the bundle, a local directory reference (HF local copy), or a Hub model reference.
- Paths are confined to the bundle directory.
- ONNX bundles work anywhere an ONNX model path is accepted by the driver-based commands.

### `anynpu import`

Supported sources:

1. Local `.onnx` files and direct `.onnx` URLs (single-file or with external-data sidecars).
2. Hugging Face repositories containing ONNX files (primary model + external data + tokenizer/config companions).
3. Hugging Face Transformers models exported through Optimum (`optimum-cli export onnx --model SRC [--task T] OUTDIR`).
4. Hugging Face pipeline bundles (local copy or Hub reference).
5. TorchScript files: bundled as TorchScript, or converted to ONNX with `--format onnx --input-shape ...` (static float32 dummy inputs).
6. scikit-learn / joblib models bundled for `infer`.

Builds use a staging directory, validate the resulting bundle, and replace the target only with `--force`.

### Low-memory option

`AutoModel.load(..., low_memory=True)` and `anynpu infer --low-memory` route ONNX models through staged execution ([LOWRAM.md](LOWRAM.md)); scikit-learn uses `joblib.load(..., mmap_mode="r")` best-effort; Hugging Face and TorchScript ignore the flag and use their native loading.

## Preparation and quantization

`anynpu prepare` makes ONNX models NPU-friendly:

```mermaid
flowchart LR
  In["Float ONNX model"] --> Shape["Optional static shape fixing (--batch-size / --shape)"]
  Shape --> Mode{"--format"}
  Mode -->|none| Out["Static-shape model"]
  Mode -->|qdq| Calib["Calibration data (real .npz or synthetic)"]
  Calib --> QDQ["Static QDQ quantization: activations uint8/uint16, weights uint8/int8, optional per-channel"]
  QDQ --> Validate["Validate quantized model with ONNX Runtime"]
  Mode -->|dynamic| Dyn["Weight-only dynamic quantization"]
  Dyn --> Validate
  Validate --> Out
```

- QDQ targets QNN / Vitis AI / OpenVINO style static quantized models.
- Dynamic quantization is weight-only and is not a full NPU acceleration path.
- Synthetic calibration smoke-tests the pipeline; accuracy should be validated against the float model on a real validation set with real calibration data.

## Frozen-backbone linear probing (`train-head`)

```mermaid
sequenceDiagram
  participant U as User
  participant TH as train-head
  participant D as NPUDriver
  participant NPU as NPU provider
  participant CPU as NumPy CPU trainer

  U->>TH: backbone_features.onnx + dataset.npz
  TH->>D: create_session(backbone)
  D->>NPU: selected NPU provider session
  loop batches (padded for fixed batch models)
    TH->>NPU: run batch
    NPU-->>TH: feature vectors
  end
  TH->>TH: drop padded rows, stratified train/val split, standardize features
  TH->>CPU: train softmax linear head (full-batch Adam + L2)
  CPU-->>TH: weights, bias, classes, normalization
  TH-->>U: accuracy/loss report and optional head.npz
```

- Works with inference-only NPUs because backpropagation only happens on the tiny CPU linear head.
- Fixed-batch backbones are padded internally and padded rows are dropped.
- Saved `.npz` heads load with `anynpu.LinearHead.load(...)` and predict on features from the same backbone.

## Persistent server

`anynpu serve` keeps compiled sessions warm in one process and serves them over HTTP:

- **Endpoints:** `GET /health`, `GET /v1/status`, `GET /v1/models`, `POST /v1/run` (JSON or NPZ), `POST /v1/warm`, `POST /v1/unload`, `POST /v1/bench`, `POST /v1/tune`.
- **Warm cache:** sessions keyed by model name + provider + mode + fallback/options; LRU eviction when over `--max-sessions`; automatic invalidation when the model file changes.
- **Safety:** loopback default, optional bearer token (`ANYNPU_SERVER_TOKEN` or `--token`), model allowlist, request body-size limit, one accelerator lock so jobs serialize with `queue_ms` reported.
- **Client:** `anynpu.server.NPUClient` provides `run`, `run_npz`, `warm`, `bench`, `tune`, `unload`.

Limitations: no built-in TLS, ONNX/bundle models only, and one accelerator job at a time per server process.

## Related documents

- [ARCHITECTURE.md](ARCHITECTURE.md) — module map, ranking, fallback, extension points
- [TRAINING.md](TRAINING.md) — Adaptive Training Engine deep dive
- [LOWRAM.md](LOWRAM.md) — staged low-RAM execution deep dive
- [ADVANCED-FEATURES.md](ADVANCED-FEATURES.md) — comparison and rationale
- [FAQ.md](FAQ.md) — scope, verification and limits
