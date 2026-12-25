# Architecture

AnyNPU is organized as layers with a single rule: every model execution path converges on the same provider-aware driver, and every optimization decision is measured and explainable.

## System layers

```mermaid
flowchart TB
  subgraph L1["1. Interfaces"]
    cli["CLI commands"]
    api["Python API"]
    http["HTTP server"]
    universal["AutoModel"]
  end

  subgraph L2["2. Orchestration"]
    driver["NPUDriver"]
    feeds["Feeds and parity"]
    tuning["Tuning cache"]
    train["Adaptive Training Engine"]
    lowram["LowRAMSession"]
    prepare["Prepare and quantize"]
    head["Frozen-backbone head training"]
  end

  subgraph L3["3. Runtime adapters"]
    runtime["ONNX Runtime adapter"]
    runtime_ep["Provider catalog and EP options"]
    caches["Compilation caches and QNN context cache"]
    torchdev["PyTorch device probes and plugins"]
  end

  subgraph L4["4. Platform"]
    detect["OS hardware detection"]
    osdrv["Vendor OS drivers and runtimes"]
    hw["NPU / GPU / CPU"]
  end

  cli --> driver
  api --> driver
  http --> driver
  universal --> driver
  universal --> torchdev
  driver --> runtime
  runtime --> runtime_ep
  runtime --> caches
  feeds --> driver
  tuning --> driver
  train --> torchdev
  lowram --> driver
  prepare --> runtime
  head --> driver
  driver --> detect
  runtime_ep --> osdrv
  torchdev --> osdrv
  osdrv --> hw
```

See the visual overview: [architecture.svg](../diagrams/architecture.svg).

## Module map (main repository `src/anynpu/`)

| Module | Responsibility |
|---|---|
| `detect.py` | OS-specific hardware detection: macOS Apple Neural Engine, Windows CIM/PnP queries (`AI Boost`, `Ryzen AI`, `Hexagon`, `Hailo`, `Ascend`, `NPU Compute Accelerator`), Linux PCI class `0x1200` / `/sys/class/accel` / `/dev/rknpu`, Android NNAPI hints; CPU vendor/model classification. |
| `providers.py` | Built-in provider catalog (`coreml`, `qnn`, `openvino`, `vitisai`, `nnapi`, `cuda`, `rocm`, `directml`, `cpu`), aliases, tier/priority metadata, install hints, and the `anynpu.providers` entry-point plugin registry. |
| `runtime.py` | ONNX Runtime discovery; OpenVINO plugin registration and `OrtEpDevice` NPU binding; legacy EP support; provider options and modes; compilation caches; QNN context model generation/reuse/self-heal; `SessionBundle` abstraction with `inputs`, `outputs`, `run`. |
| `driver.py` | `NPUDriver`: hardware + runtime snapshot, candidate ranking, session creation with fallback attempts, run helpers, benchmark helpers, low-RAM session shortcut. |
| `feeds.py` | Input metadata, random tensor generation from model input metadata, literal/file parsing, feed building, parity comparison, output summaries. |
| `tuning.py` | `benchmark_model`, `tune_model`, parity-checked candidate evaluation, tuning cache at `~/.anynpu/tuning.json`, lookup by provider/model hash, cache clearing. |
| `training.py` | PyTorch training device discovery (`torch_npu`, `torch_mlu`, Habana, CUDA/ROCm, XPU, DirectML, MPS, CPU), selection, script runner with environment export, built-in demo wired to the Adaptive Training Engine. |
| `training_engine.py` | Adaptive Training Engine: `DeviceProfile` probing, policy model, deterministic candidate generation, successive-halving search, bottleneck diagnosis, `AcceleratedTrainer` with AMP/accumulation/clipping/checkpointing, policy and report persistence. |
| `lowram.py` | Low-RAM plans: ONNX graph partitioning at typed boundaries, stage model serialization (`lowram.json`), `LowRAMSession` with on-demand stage loading, LRU cache and memory budget, activation release, stats, auto-cache resolution. |
| `head_training.py` | Frozen-backbone linear probing: feature extraction on any NPU provider with fixed-batch padding, NumPy linear head training with stratified validation split, `LinearHead` `.npz` save/load. |
| `prepare.py` | Static shape fixing, QDQ quantization (uint8/uint16 activations, uint8/int8 weights, per-channel, real or synthetic calibration), dynamic quantization, validation report. |
| `server.py` | Persistent local HTTP server: warm session LRU cache, model allowlist, bearer token, JSON/NPZ endpoints (`/health`, `/v1/status`, `/v1/models`, `/v1/run`, `/v1/warm`, `/v1/unload`, `/v1/bench`, `/v1/tune`), serialized accelerator access, stats; `NPUClient`. |
| `bundle.py` | Portable AnyNPU bundle format (`anynpu.json`, `anynpu-model-bundle-v1`), manifest validation, path confinement, ONNX model resolution, fingerprinting support. |
| `universal.py` | `AutoModel`: framework detection, loading, prediction and JSON-friendly conversion across ONNX/bundles, Hugging Face pipelines, TorchScript and scikit-learn; low-memory routing for ONNX. |
| `importer.py` | Import/conversion into bundles from local `.onnx`, `.onnx` URLs, Hugging Face ONNX repos, Hugging Face pipeline dirs/repos, Optimum ONNX export, TorchScript bundles/export, sklearn/joblib models. |
| `doctor.py` | Capability report and human-readable renderer combining hardware, runtime, provider readiness, install hints and training devices. |
| `cli.py` | All `anynpu` commands, argument validation, text and JSON rendering, structured error handling. |
| `errors.py` | Typed error hierarchy (`ModelError`, `ProviderError`, `SessionCreationError`, `TrainingError`, `LowRAMError`, ...). |
| `models.py`, `utils.py` | Shared dataclasses (hardware, benchmark, parity, provider spec) and helpers (hashing, cache paths, atomic JSON, formatting). |

## Provider selection and fallback

### Ranking inputs

1. **Hardware report** (`detect.py`): NPU devices with `vendor`, `confidence` (`confirmed` / `inferred`), source and name.
2. **Runtime report** (`runtime.py`): installed ONNX Runtime version, available EPs, OpenVINO plugin devices and metadata.
3. **Provider specifications** (`providers.py`): tier (`npu`, `gpu`, `cpu`), priority, vendor list, EP names, install hints.
4. **Availability** (`provider_availability`): whether the runtime exposes the EP, whether the platform matches, whether a hardware NPU match exists, and whether plugin binding is possible.

### Scoring rule

The ranking in `runtime.py` combines provider priority with hardware-match signals:

- confirmed NPU match adds a large bonus; inferred match adds a smaller one;
- a detected NPU of another vendor penalizes unrelated NPU providers;
- when no NPU is detected, NPU providers are down-weighted;
- an OpenVINO plugin with an enumerated NPU device gets a bonus so it can beat the legacy EP on Intel Core Ultra systems.

Explicit `--provider` selection validates availability and either restricts the plan to that provider or ranks it first according to `allow_fallback` / `strict_npu`.

### Session creation and fallback

```mermaid
stateDiagram-v2
  [*] --> Plan
  Plan --> Candidate
  Candidate --> CreateSession: try provider + options + cache
  CreateSession --> Success: session created and EP present
  CreateSession --> Failed: exception or EP silently dropped
  Failed --> NextCandidate: record Attempt(reason)
  NextCandidate --> Candidate: more candidates
  NextCandidate --> Error: none left
  Success --> Bundle: SessionBundle(provider, ep_used, load_ms, attempts)
  Error --> [*]
  Bundle --> [*]
```

- Classic EP sessions are checked against `session.get_providers()` so a provider that claims availability but is silently ignored does not win by accident. OpenVINO plugin sessions are exempt because their `get_providers()` representation differs.
- If cache options are rejected (for example a QNN build without context support), the session is retried once without cache options and `cache_retry` is recorded.
- Stale cached QNN context models are deleted and the original model is used, so a stale cache self-heals on the next run.
- `anynpu run --json` reports every attempt (`provider_id`, `success`, `error`, `elapsed_ms`), so fallback is observable.

### Provider options and modes

Mode `latency` / `throughput` / `efficiency` maps to vendor-specific settings:

| Mode | QNN HTP | Core ML compute units | OpenVINO hint |
|---|---|---|---|
| `latency` | `htp_performance_mode=burst`, graph finalization `3` | `CPUAndNeuralEngine` | `LATENCY` |
| `throughput` | `htp_performance_mode=sustained_high_performance`, graph finalization `3` | `ALL` | `THROUGHPUT` |
| `efficiency` | `htp_performance_mode=power_saver`, graph finalization `2` | `CPUAndNeuralEngine` | `LATENCY` |

Provider-specific defaults include Core ML `ModelFormat=MLProgram` and `RequireStaticInputShapes=0`; OpenVINO plugin NPU device binding with `load_config`; Vitis AI cache keys; DirectML sequential execution with memory pattern disabled; QNN HTP backend options and context compilation caching.

Session-level options can be passed as `--provider-option session.KEY=VALUE` (routed to `SessionOptions.add_session_config_entry`) or `ep.context_*` (QNN context cache entries).

## Tuning cache architecture

```mermaid
flowchart LR
  Model["Model file or bundle"] --> Hash["model_fingerprint (SHA-256 of resolved ONNX)"]
  Hash --> Key["Key: hash + platform slug + mode + ORT version"]
  Key --> Lookup["lookup_tuned_provider"]
  Lookup -->|cache hit valid| Prefer["Prefer cached provider if still available"]
  Lookup -->|miss| Rank["Normal ranking"]
  Tune["anynpu tune: parity + latency benchmark"] --> Write["Atomic write ~/.anynpu/tuning.json"]
  Write --> Key
```

The tuning cache stores every provider's latency, parity and error result; a cached winner is ignored if it is no longer available. Writes use atomic replace so an interrupted run cannot corrupt the cache.

## Universal layer and bundles

- A bundle is a directory with an `anynpu.json` manifest (`format: anynpu-model-bundle-v1`) and the model files it references. Paths are confined to the bundle directory (`..` escapes rejected).
- `AutoModel` detects frameworks: `.onnx`/ONNX bundle/ONNX model directory → ONNX driver; `.pt`/`.pth`/`.torchscript` → TorchScript; `.joblib`/`.pkl` → scikit-learn; Hugging Face directories or `org/repo` IDs → Transformers pipeline.
- `anynpu import` supports ONNX URLs, Hugging Face ONNX repositories (primary model + external data + tokenizer/config companions), Optimum ONNX export, TorchScript→ONNX export with static dummy input shapes, TorchScript bundles, and sklearn/joblib bundles. Builds happen in staging directories with a final move, avoiding partially written bundles.

## Extension points

1. **Provider plugins** via Python entry points:

   ```toml
   [project.entry-points."anynpu.providers"]
   my_npu = "my_npu.plugin:provider"
   ```

   A plugin supplies a `ProviderSpec` and optional `ProviderAvailability` logic. Once installed, `anynpu doctor` lists it and ranking considers it whenever its EP is present.

2. **Hardware reports** can be constructed manually and passed to `NPUDriver(hardware=..., runtime=...)` for custom detection.

3. **Training tasks**: `TrainingTask` accepts `make_model`, `make_optimizer`, `loss_fn`, `make_batches` and `effective_batch_size`; any PyTorch workload can use the Adaptive Training Engine without changing AnyNPU.

4. **Low-RAM plans** are portable directory artifacts; custom tooling can inspect `lowram.json`, or execute plans through `LowRAMSession`/`NPUDriver`.

## Design trade-offs

| Decision | Why | Cost / trade-off |
|---|---|---|
| Normalize all NPU inference through ONNX Runtime | One driver path covers QNN, OpenVINO, Vitis AI, Core ML, NNAPI, CUDA, ROCm, DirectML, CPU; provider selection, fallback and tuning work uniformly. | Non-ONNX families (Hugging Face, TorchScript) use native runtimes until imported/exported to ONNX. |
| Verify parity before caching a tuning winner | Fast-but-wrong backends are worse than slower correct ones; vendor EPs can silently use lower precision or fall back per node. | Tuning is slower than a single run; caching amortizes it. |
| Measure training policy on a workload | Optimal precision/threads/optimizer mode depends on model size, hardware and runtime; guessing from device names is unreliable. | Search costs time on the first run; saved policies make reuse free. |
| Split ONNX model into stages for low RAM | Works with every provider without kernel changes and needs only ONNX Runtime to execute a plan. | Disk duplication and stage reload latency; preparation needs `onnx` and transient full-model memory. |
| User-mode layer | Works on any PC/Mac with standard Python, no kernel signing or system changes. | Vendor OS drivers/runtimes still required. |
