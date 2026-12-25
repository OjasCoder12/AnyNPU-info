# Low-RAM staged ONNX execution — deep dive

A normal ONNX Runtime session loads every weight tensor into RAM before it can run. AnyNPU's low-RAM mode splits an ONNX graph into **disk-backed stages** and loads only the stage currently executing. The default cache holds one stage at a time, so weight RAM is bounded by the largest stage rather than the whole model.

Visual overview: [lowram-staged-execution.svg](../diagrams/lowram-staged-execution.svg).

```mermaid
flowchart TB
  A["ONNX model"] --> B["Shape inference: type intermediate tensors"]
  B --> C["Scan nodes topologically"]
  C --> D["Accumulate node weight cost<br/>(initializers + tensor attributes + subgraph outer captures)"]
  D --> E{"Budget reached and<br/>cut boundary typed?"}
  E -->|no| C
  E -->|yes| F["Finalize stage slice"]
  F --> C
  F --> G["Save each stage as its own ONNX model<br/>only its nodes and initializers"]
  G --> H["Write lowram.json plan manifest"]
```

## Plan directory format

```
model.lowram/
  lowram.json          # format: anynpu-lowram-plan-v1
  stages/
    stage_000.onnx     # graph slice + only the weights it needs
    stage_001.onnx
    ...
```

`lowram.json` contains:

- `format`: `anynpu-lowram-plan-v1`;
- `name`, `source_model` (basename), `source_hash` (SHA-256 of the source ONNX);
- `stage_bytes`: the target stage weight budget;
- `total_weight_bytes`, `total_size_bytes`;
- `inputs`, `outputs`: model-level metadata (`name`, `shape`, `type`) so feeds can be constructed without loading a stage;
- `stages`: list of `{index, file, inputs, outputs, node_count, weight_bytes, size_bytes}`;
- `notes` and `anynpu_version`.

Plan loading validates the format, stage ordering, path confinement (stage files must stay inside the plan directory) and that every stage file exists.

## Partitioning algorithm (`prepare_lowram`)

1. **Load ONNX model** with external data and run ONNX shape inference (`strict_mode=False`, `check_type=False`, `data_prop=False`) so intermediate tensors have ValueInfo shapes/types where possible.
2. **Compute node cost**:
   - initializer inputs read by the node;
   - tensor attributes (e.g. `Constant` values);
   - nested graph initializers/tensor attributes inside `If`/`Loop`/`Scan` subgraphs;
   - outer-scope tensors captured by nested subgraphs are collected as node dependencies so dataflow stays correct.
3. **Track liveness**: for every tensor name, its last consuming node index and whether it is a graph output.
4. **Greedy safe cuts**: walk nodes in topological order; accumulate stage weight cost. When the stage budget is reached (or `max_nodes_per_stage` is reached) and more nodes remain, cut **only if** every tensor produced in the current stage that crosses the cut (used by a later node or a graph output) has typed ValueInfo. If a boundary is untyped, keep adding nodes until a safe boundary appears or the graph ends.
5. **Build stage models**: each stage graph contains:
   - its nodes in source order;
   - only the initializers its nodes read (external data loaded and embedded; `external_data` metadata cleared);
   - stage inputs: original model inputs and boundary tensors consumed by the stage that are not produced inside the stage and not initializers;
   - stage outputs: tensors produced in the stage that are used by a later stage or are graph outputs.
   - same opset imports, IR version and local functions as the source model.
6. **Write atomically**: build in a temporary directory, write stage files and `lowram.json`, then move the directory into place. `force=True` replaces an existing plan.

Notes:

- **Skip connections** are fine: a tensor produced in stage 0 and consumed in stage 2 becomes a stage-0 output, lives in the runner's `current` map across stage 1, is passed as a stage-2 input, and is released after stage 2.
- **Shared weights** are duplicated in every stage that reads them, because each stage is a self-contained ONNX model.
- Models with sparse initializers are rejected with a clear `LowRAMError`.
- If no safe cut is possible, the model becomes a single stage (still handled by the same runner and stats).

## Runtime execution (`LowRAMSession`)

`LowRAMSession` implements the same surface as an ONNX Runtime session:

- `get_inputs()` / `get_outputs()` return lightweight metadata objects built from the plan;
- `run(output_names, feeds)` executes stages in order;
- `stats()`, `close()`, context-manager support;
- `is_lowram = True` so `AutoModel`, `NPUDriver.run_once`, feed builders and CLI payloads can recognize it.

```mermaid
sequenceDiagram
  participant C as Caller
  participant S as LowRAMSession
  participant Cache as Stage LRU cache
  participant D as NPUDriver
  participant P as Provider session

  C->>S: run(feeds)
  loop stage in plan.stages
    S->>S: collect declared stage inputs from current tensors
    alt stage not loaded
      S->>Cache: make room (evict LRU while over count / byte limit)
      S->>D: create_session(stage_file, provider/mode/options)
      D->>P: provider selection + fallback + caches
      P-->>S: SessionBundle for this stage
      S->>Cache: insert stage with size_bytes accounting
    else already loaded
      S->>Cache: move to most-recently-used, count cache_hit
    end
    S->>P: session.run(stage.outputs, stage_inputs)
    P-->>S: stage output arrays
    S->>S: store outputs, collect graph outputs
    S->>S: release tensors whose last consumer stage finished
  end
  S-->>C: outputs (model order or requested order)
```

### Stage sessions go through `NPUDriver`

Each stage is a normal ONNX model file, so `LowRAMSession` calls `driver.create_session(stage_path, ...)` with the requested provider/mode/cache/provider options/fallback/strict_npu settings. That means:

- provider ranking and safe fallback apply per stage;
- compilation caches (Core ML, OpenVINO, Vitis AI, QNN context) apply per stage, keyed by that stage file;
- the outer `SessionBundle` adopts provider metadata from the first loaded stage (stage 0 is preloaded when the session is created, so provider failure surfaces at load time and `load_ms`/attempts are populated).

### Activation release

The session computes, for each tensor name, the last stage that consumes it as an input. After that stage executes, the tensor is removed from the runner's `current` map unless it is a model output. Stage outputs that are graph outputs are collected into the result dictionary; intermediate stage outputs are only kept while future stages still need them. This prevents intermediates and skip tensors from accumulating for the whole model lifetime.

### Cache policy

Defaults:

- If neither `memory_budget_mb` nor `max_loaded_stages` is given, `max_loaded_stages = 1`: only one stage session is kept loaded.
- `memory_budget_mb` sets a byte cap (stage `size_bytes` accounting). The session evicts least-recently-used stages until adding the next stage fits, but always permits at least one stage even if that single stage exceeds the budget.
- `max_loaded_stages` sets a count cap; if both limits are given, both apply.
- When a stage is already loaded, it is moved to most-recently-used and counted as a cache hit.

Because stages execute in a fixed order, a cache size of 1 reloads every stage on every `run()`. Raising the cache to cover all stages turns repeated runs into cache hits (at the cost of holding all stages in RAM). The trade-off is explicit and measurable through `stats()`.

### Statistics

`session.stats()` returns:

| Field | Meaning |
|---|---|
| `stage_count` | number of stages in the plan |
| `stage_bytes_budget` | plan stage budget |
| `total_weight_bytes` | sum of initializer bytes across stages |
| `total_size_bytes` | sum of stage file sizes |
| `max_loaded_stages`, `memory_budget_mb` | active cache policy |
| `loaded_stage_indices`, `loaded_bytes` | current cache contents |
| `peak_loaded_stages`, `peak_loaded_bytes` | maximum observed during execution |
| `stage_loads`, `stage_unloads`, `cache_hits`, `runs` | cumulative counters |
| `activations_released` | always `true` |
| `notes` | plan preparation notes |

`peak_loaded_bytes` is a proxy for weight RAM based on stage file sizes. It does not include ONNX Runtime allocator overhead, per-session optimization copies, or activation memory inside the current stage.

## Commands and API

### Prepare a plan

```bash
pip install "anynpu[lowram]"          # or [prepare]; installs onnx
anynpu lowram prepare big.onnx -o big.lowram --stage-mb 64
anynpu lowram prepare big.onnx -o big.lowram --stage-bytes 1048576
anynpu lowram prepare big.onnx -o big.lowram --max-nodes-per-stage 12
anynpu lowram info big.lowram --json
```

- `--stage-mb` sets the target stage weight budget in MiB (default 64).
- `--stage-bytes` sets an exact byte budget (overrides `--stage-mb`; useful for tiny models/tests).
- `--max-nodes-per-stage` also cuts after that many nodes in a stage.
- Existing matching plans are reused; `--force` rebuilds. A plan built from another source requires `--force` to replace.
- `anynpu lowram prepare` accepts an ONNX file or an ONNX AnyNPU bundle directory (resolves the bundle's ONNX file).

### Run a plan

```bash
# Plan directory is auto-detected by the driver
anynpu run big.lowram --provider qnn
anynpu infer big.lowram --provider cpu
anynpu run big.onnx --low-memory --stage-mb 64 --memory-budget-mb 256
anynpu infer big.onnx --low-memory --max-loaded-stages 2
```

With `--low-memory` and a source ONNX file/bundle, AnyNPU prepares and caches a plan under:

```
~/.anynpu/lowram/<model-stem>-<sha256[:16]>/
```

and reuses it when the source hash matches. Deleting the cache directory rebuilds it; `anynpu lowram prepare -o DIR` gives explicit control over location.

### Python

```python
from anynpu import (
    AutoModel, NPUDriver, LowRAMSession,
    prepare_lowram, load_lowram_plan, is_lowram_plan,
)

plan = prepare_lowram("big.onnx", "big.lowram", stage_mb=64)
print(plan.stage_count, plan.total_weight_bytes, plan.total_size_bytes)

driver = NPUDriver()
bundle = driver.create_session("big.lowram", provider="cpu")  # auto-detected
# or: bundle = driver.create_session("big.onnx", provider="cpu", low_memory=True)
outputs = bundle.run({"input": x})
print(bundle.session.stats())

model = AutoModel.load("big.onnx", low_memory=True, provider="cpu",
                       stage_mb=64, memory_budget_mb=256, max_loaded_stages=None)
print(model.describe()["low_memory"])
```

`NPUDriver.create_lowram_session(model, ...)` is a shortcut for `create_session(model, low_memory=True, ...)`.

## Worked mechanism checks on the development machine

With real ONNX and ONNX Runtime 1.23.2 CPU EP on macOS ARM64:

1. **Bundled MLP** (`tests/fixtures/tiny_mlp.onnx`, 3 nodes, 848 initializer bytes):
   - `stage_bytes=300` → 2 stages (stage 0: 1 node, 576 initializer bytes; stage 1: 2 nodes, 272 bytes).
   - Peak loaded: 805 bytes of 1,331 total stage bytes with default one-stage cache.
   - Outputs matched a normal ONNX Runtime session within `atol=1e-5`.
   - Second run with default cache reloaded both stages (`stage_loads` doubled); with `max_loaded_stages=2`, second run had zero new loads and cache hits increased.
2. **Synthetic residual model** (skip connection from node 0 output to node 3 input; 5 nodes):
   - Tested budgets 100 / 500 / 2000 bytes → 4 / 2 / 1 stages.
   - Every budget matched the normal ORT session output.
   - At 100 bytes: 4 stages, peak loaded 415 bytes of 1,257 total stage bytes; one stage had 2 inputs (`h2a`, `h1`), proving the skip tensor was carried correctly and released after its last consumer.
3. **Cache/budget controls**:
   - `max_loaded_stages = stage_count`: second run added zero loads (all cache hits).
   - Tiny `memory_budget_mb` evicted to at most the budget, loading multiple stages in LRU order while respecting the cap.
   - Missing stage file, malformed manifest, wrong format, empty stages, bad budgets and non-ONNX files all raise clear `LowRAMError`/`ModelError` exceptions.

These fixtures are small (hundreds to ~1,300 bytes) and validate the partitioning/cache/parity mechanism. No multi-gigabyte model OS-RSS benchmark was run for this release.

## Why this design

- **Provider-agnostic by construction**: stages are ordinary ONNX models, so QNN, OpenVINO, Vitis AI, Core ML, NNAPI, CUDA, ROCm, DirectML and CPU all work through the existing driver instead of requiring per-vendor memory-mapping kernels.
- **Predictable bound**: with the default one-stage cache, the largest stage determines loaded weight memory; the user can choose `--stage-mb` to control that bound, and can trade RAM for fewer reloads with `--memory-budget-mb` / `--max-loaded-stages`.
- **Correct across complex graphs**: skip connections and subgraph outer captures are handled by liveness analysis and typed boundaries rather than assuming a simple linear chain.
- **Observable**: every plan, stage size and runtime cache event is inspectable as text or JSON; the runner reports peak loaded bytes, load/unload counts and cache hits so the trade-off is measured rather than asserted.

## Limitations

- **ONNX only**: low-RAM staging applies to ONNX models and ONNX bundles. In `AutoModel(..., low_memory=True)`, scikit-learn uses `joblib.load(..., mmap_mode="r")` best-effort (falling back if the file format does not support it); Hugging Face pipelines and TorchScript ignore the flag.
- **Preparation requires `onnx`** (`pip install "anynpu[lowram]"`) and loads the whole source model in RAM transiently while splitting/writing stages. The plan directory is roughly the weight size again (plus shared-weight duplication and protobuf overhead). The original file is not needed after preparation.
- **Reload latency**: the default one-stage cache trades RAM for stage session creation time on every transition/repeated run. Use the cache controls when RAM allows.
- **Stage boundaries**: cuts only occur where every crossing tensor has a known ValueInfo type. If shape inference cannot type a boundary, stages grow larger; models with sparse initializers are rejected. Custom/unsupported operators follow the provider's normal rules per stage.
- **Provider caches** are keyed per stage model file when `--cache` is used, not per original model.
- **`bench` / `tune`** create provider sessions directly from a source ONNX model/bundle; execute low-RAM plans through `run`, `infer`, `AutoModel` or `NPUDriver`.
- **Memory accounting**: `peak_loaded_bytes` counts stage file sizes of concurrently loaded stages; it is not process RSS and excludes allocator overhead and activations inside a stage. Set `--stage-mb` to control the per-stage activation/weight trade-off.
