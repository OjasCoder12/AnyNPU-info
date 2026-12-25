# Diagram index

All diagrams are provided as static SVG images in `diagrams/` and as editable Mermaid blocks inside the docs. The code references point to the main AnyNPU repository (`https://github.com/OjasCoder12/AnyNPU`).

## Static SVG diagrams

| Diagram | File | What it shows | Code areas |
|---|---|---|---|
| System architecture | [architecture.svg](../diagrams/architecture.svg) | Models/interfaces → runtime layer → runtime adapters → hardware, with the feature boxes for AutoModel, NPUDriver, tuning, Adaptive Training Engine, low-RAM staged execution and serving/prepare | `src/anynpu/` overall; `driver.py`, `runtime.py`, `training_engine.py`, `lowram.py`, `server.py`, `prepare.py` |
| Adaptive Training Engine | [adaptive-training-engine.svg](../diagrams/adaptive-training-engine.svg) | Profile → generate policies → screen/re-measure → diagnose → execute/checkpoint, selection margin, artifacts, search-space chips and gradient-accumulation equivalence | `training_engine.py`, `training.py` |
| Low-RAM staged execution | [lowram-staged-execution.svg](../diagrams/lowram-staged-execution.svg) | Disk plan directory with stage files, RAM panel with loaded stage and live tensors, LRU load/evict arrows, execution timeline and conceptual memory comparison | `lowram.py`, `driver.py`, `runtime.py` |

## Mermaid diagrams in docs

| Document | Diagram | Purpose |
|---|---|---|
| [README.md](../README.md) | Architecture flowchart | High-level system map with layered subgraphs |
| [README.md](../README.md) | Provider selection flowchart | Detect → rank → session → parity → measure/cache |
| [README.md](../README.md) | Training Engine flowchart | Five-stage optimisation loop |
| [README.md](../README.md) | Low-RAM sequence diagram | Stage-by-stage run with cache load/evict and activation release |
| [README.md](../README.md) | Universal runtime flowchart | Import, bundles, AutoModel, server, prepare, train-head |
| [README.md](../README.md) | Native Rust core and LLM flowchart | CLI/Python → ORT / ctypes C ABI → crates (contracts, memory, bench, LLM, KV, Q4/Q8, scheduler) and ORT profiler |
| [README.md](../README.md) | End-to-end request sequence | Full request path from CLI/Python/HTTP to provider output |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layer flowchart | Module dependencies between interfaces, orchestration, adapters and platform |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Session state diagram | Provider attempt, failure recording, fallback and success |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Tuning cache flowchart | Fingerprint → cache key → lookup/prefer or rank → atomic cache write |
| [INFERENCE.md](INFERENCE.md) | Inference sequence diagram | Session creation with attempts and run path |
| [INFERENCE.md](INFERENCE.md) | Benchmark/parity flowchart | CPU reference, candidate timing, parity check, cache selection |
| [INFERENCE.md](INFERENCE.md) | AutoModel flowchart | Framework detection and runtime dispatch |
| [INFERENCE.md](INFERENCE.md) | Preparation flowchart | Shape fixing, QDQ/dynamic quantization and validation |
| [INFERENCE.md](INFERENCE.md) | Linear probing sequence | NPU feature extraction and CPU head training |
| [TRAINING.md](TRAINING.md) | Search flowchart | Baseline measurement, time budget, screening, finalist re-measurement and 0.5% selection margin |
| [TRAINING.md](TRAINING.md) | Execution flowchart | Runtime policy application, autocast, scaled backward, optimizer step, checkpointing |
| [LOWRAM.md](LOWRAM.md) | Low-RAM flowchart | Preparation pipeline from ONNX model to plan directory |
| [LOWRAM.md](LOWRAM.md) | Low-RAM sequence diagram | Stage input collection, cache miss/LRU eviction, provider session, activation release |

## How to view

- On GitHub: Mermaid code blocks render automatically; SVG images open inline through relative paths.
- Offline: open the SVG files in any browser or image viewer; read the Markdown in any editor that supports Mermaid preview (or paste blocks into a Mermaid renderer).

## Keeping diagrams accurate

Diagrams are high-level explanatory aids, not generated call graphs. For exact field names, signatures, error types and limits, follow the code references and the documentation pages linked from each diagram. If behavior changes, update both the SVG label and the corresponding Mermaid block in the docs.
