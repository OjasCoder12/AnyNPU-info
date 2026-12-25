# Adaptive Training Engine — deep dive

The Adaptive Training Engine (ATE) turns training acceleration from a guess into a measured, explainable loop:

```
profile → generate distinct policies → screen → re-measure finalists → diagnose → execute/checkpoint
```

Implementation: `src/anynpu/training_engine.py` (engine) and `src/anynpu/training.py` (CLI demo wiring); public API exported from `anynpu`.

Visual overview: [adaptive-training-engine.svg](../diagrams/adaptive-training-engine.svg).

## Why this exists

Training performance on a PC depends on a combination that is not predictable from the device name alone:

- whether bf16/fp16 autocast is faster than fp32 for this model and shape;
- whether fused/foreach AdamW is supported by this PyTorch build and device;
- how many CPU threads help (more threads can hurt small models due to synchronization and oversubscription);
- micro-batch size vs gradient accumulation steps at the same effective batch (per-step launch overhead vs larger fused kernels);
- CUDA TF32 and fp16 reduced-precision reduction flags;
- `channels_last` for convolution workloads;
- oneDNN/MKLDNN and `torch.compile` availability.

Instead of hard-coding one default, the engine measures the options on the workload and picks the fastest policy that is not merely noise.

## Stage 1 — Profile the device

`probe_device_profile(device, torch_module=None)` returns a `DeviceProfile` snapshot:

| Field group | What is probed |
|---|---|
| Identity | `device_id`, `device_type`, `name`, `backend`, `kind`, `torch_version` |
| Precision | `precision_options` (`fp32`/`bf16`/`fp16`), `supports_bf16`, `supports_fp16`; CUDA bf16 via `torch.cuda.is_bf16_supported()` or compute capability |
| GPU flags | `supports_tf32`, `supports_grad_scaler`, `supports_pin_memory` |
| Optimizer | `supports_fused_optimizer`, `supports_optimizer_foreach` — probed by actually building a tiny `AdamW` on the target device |
| CPU | `logical_cores`, `physical_cores`, current `cpu_threads`, `supports_mkldnn_control` |
| Layout/fusion | `supports_channels_last`, `supports_compile` |
| Notes | Human-readable capability description and device-specific caveats |

Device types have tailored profiles:

- **CPU**: fp32 + bf16 autocast, thread options, oneDNN toggle, channels_last, compile.
- **CUDA/ROCm**: bf16/fp16, TF32 flags, fused/foreach probes, GradScaler, pinned memory; ROCm notes reflect its different precision story.
- **Intel XPU / Apple MPS / vendor PyTorch plugins** (`torch_npu`, `torch_mlu`, Habana HPU, DirectML): candidate precisions and optimizer modes are proposed from known contracts and then **validated by trials** — unsupported combinations fail gracefully and are counted in the report.

## Stage 2 — Generate distinct candidate policies

A `TrainingPolicy` is a frozen dataclass:

```python
TrainingPolicy(
    device_id="cpu",
    device_type="cpu",
    precision="fp32",              # fp32 | bf16 | fp16
    micro_batch_size=64,
    grad_accum_steps=1,             # effective_batch = micro_batch_size * grad_accum_steps
    threads=1,                      # None for accelerators
    optimizer_mode="fused",         # default | fused | foreach | legacy
    mkldnn=None,                    # CPU oneDNN toggle
    allow_tf32=None,                # CUDA
    fp16_reduced_precision_reduction=None,
    channels_last=False,
    compile=False,
    source="search",
)
```

### Fixed effective batch

Every candidate keeps `effective_batch_size = micro_batch_size × grad_accum_steps` equal to the task's effective batch. This is what makes candidate comparison meaningful: speed differences come from execution characteristics, not from changing the amount of work per optimizer step.

Available micro-batch sizes are the largest divisors of the effective batch (up to 5 options). For effective batch 64: `64×1`, `32×2`, `16×4`, `8×8`, `4×16`.

### Search dimensions

| Knob | Allowed values | Source |
|---|---|---|
| Precision | profile precisions, optionally filtered by caller | `DeviceProfile.precision_options` |
| Micro-batch × accumulation | up to 5 largest divisors of effective batch | `effective_batch_size` |
| Optimizer mode | `fused` and/or `foreach`/`legacy` when probed supported, else `default` | profile probes |
| CPU threads | up to 4 distinct values from `1`, `2`, `physical//2`, `physical`, `logical` | profile core counts |
| oneDNN/MKLDNN | `True`/`False` when controllable | CPU profile |
| TF32 | `True`/`False` | CUDA profile |
| fp16 reduced-precision reduction | `True`/`False` | CUDA profile |
| channels_last | `False`/`True` when the task declares convolution support | `TrainingTask.supports_channels_last` |
| compile | `False`/`True` when `allow_compile=True` | profile `supports_compile` |

`generate_candidates(profile, effective_batch_size, trials=N, ...)` builds the cartesian product, deduplicates by policy key, samples deterministically with a seed, and always includes the zero-measurement heuristic policy first. It returns `(policies, candidate_space_size)`, where `len(policies) == min(N, available)`.

Examples:

- A CPU with 2 precisions, 5 batch splits, 3 optimizer modes, 4 thread choices and no exposed oneDNN toggle has `2 × 5 × 3 × 4 = 120` possible policies; `trials=100` evaluates 100 distinct ones (no duplicate policies).
- With a 2-way oneDNN toggle, the space becomes 240.
- A CUDA profile with 3 precisions, 5 splits, 3 optimizer modes, 2 TF32 values, 2 fp16-reduction values, channels_last and compile enabled has a much larger space; requesting 10,000 returns all distinct policies once.

## Stage 3 — Search with successive halving

```mermaid
flowchart TB
  A["Measure baseline policy<br/>fp32 · full batch · plain AdamW"] --> B{"Time budget left?"}
  B -->|no| H["Select baseline / best so far"]
  B -->|yes| C["Screen next candidate<br/>warmup + trial_steps optimizer steps"]
  C --> D["Record median/mean/min ms per step<br/>samples/s · loss · peak CUDA memory on GPU"]
  D --> B
  B -->|done screening| E["Sort successful candidates by median ms"]
  E --> F["Re-measure top K finalists<br/>warmup + finalist_steps optimizer steps"]
  F --> G{"Finalist median beats baseline<br/>by more than 0.5 percent?"}
  G -->|yes| H2["Select fastest finalist"]
  G -->|no| H3["Keep baseline (noise guard)"]
  H --> I["Diagnose evidence"]
  H2 --> I
  H3 --> I
```

Details:

- **Baseline** is plain PyTorch-like behavior: fp32, full effective batch, `default` optimizer, default runtime flags. It is measured first with warmup + screening steps.
- **Fairness**: every trial is built with the same seed and the same deterministic batch stream. For the demo, `make_batches(micro, seed)` slices one index sequence into micro-batches, so chunking does not change which examples appear.
- **Screening** uses short runs (`trial_steps`, default 2) to reject clearly slow candidates quickly.
- **Finalists** (`top_k`, default 6) are re-measured with longer runs (`finalist_steps`, default 6). If finalist re-measurement fails, the screening result is kept and a note records it.
- **Selection margin**: a searched policy wins only if `finalist_median < baseline_median × (1 − 0.005)` (more than 0.5% faster). Otherwise the baseline stays selected, avoiding noise-driven switches.
- **Time budget**: `time_budget_s` stops the screening loop early and records `budget_exhausted` plus a note.
- **Runtime safety**: global PyTorch knobs (thread count, mkldnn flag, TF32 flags, fp16 reduction flag) are snapshotted before measuring and **restored in a `finally` block** before returning. The returned report says which policy won; the caller applies it when executing training.

### Failed trials

Unsupported combinations (for example a fused optimizer that raises on a device, or a precision that fails) are caught per trial and recorded as `status="failed"` with a short error string. They do not abort the search; their count and most common error class appear in the diagnosis findings.

## Stage 4 — Diagnose the bottleneck

The engine compares the selected policy to the baseline and translates changed knobs into a bottleneck class with evidence:

| Bottleneck class | Triggered when the winning policy changes... |
|---|---|
| `compute-precision` | precision (fp32 ↔ bf16/fp16) |
| `optimizer-overhead` | optimizer mode (default ↔ fused/foreach/legacy) |
| `cpu-thread-scaling` | CPU thread count |
| `step-granularity` | micro-batch × accumulation split |
| `cpu-kernel-library` | oneDNN/MKLDNN toggle |
| `matmul-tf32` | CUDA TF32 flag |
| `fp16-reduction` | fp16 reduced-precision reduction flag |
| `memory-layout` | channels_last |
| `kernel-fusion` | torch.compile |
| `multi-factor` | more than one knob changed |
| `other` | policy differs without a mapped knob (rare) |
| `baseline-optimal` | no searched policy beat the baseline by the margin |

If a candidate failed, findings include the count and most common error class plus an example error.

`Diagnosis` also contains:

- `summary`: human explanation including measured speedup and winning changes;
- `evidence`: baseline/best step times, speedup, labels, trial and failure counts, and `best_ms_by_knob` — the best measured median step time per value of each knob. This is measured evidence, not proof of independent causal effect;
- `recommendations`: actionable suggestions derived from the winning changes (validate low-precision accuracy, pin thread count, prefer larger micro-batch with less accumulation, keep TF32/channels_last/compile if they helped, ...).

The diagnosis is intentionally conservative: the bottleneck label is a hypothesis grounded in the measured comparison, not a profiling trace of kernel internals. It tells you which policy lever moved the needle for this workload and what to try next.

## Stage 5 — Execute and resume

`AcceleratedTrainer` executes a policy:

```mermaid
flowchart TB
  A["from_task(task, device, policy)"] --> B["apply_runtime_policy: threads, oneDNN, TF32"]
  B --> C["seed RNG · build model · move/prepare model (channels_last / compile)"]
  C --> D["build optimizer through make_adamw_optimizer(strict=True)"]
  D --> E["train_steps(n)"]
  E --> F["per optimizer step: zero_grad"]
  F --> G["repeat grad_accum_steps: feed next micro-batch, move to device"]
  G --> H{"precision != fp32?"}
  H -->|yes| I["autocast bf16/fp16"]
  H -->|no| J["plain forward"]
  I --> K["loss ÷ grad_accum · backward (GradScaler if CUDA fp16)"]
  J --> K
  K --> L["all micro-batches done: optional clip_grad_norm_"]
  L --> M["scaler.unscale_/step/update or optimizer.step"]
  M --> N["optional scheduler.step · finite loss check · counters"]
  N --> O["save_checkpoint / load_checkpoint"]
```

### Mixed precision

- `bf16`/`fp16` use `torch.autocast(device_type=..., dtype=...)`, with fallbacks to vendor/CPU/CUDA amp autocast APIs when older PyTorch signatures are missing.
- CUDA `fp16` additionally creates a `GradScaler`; the step path scales the loss, unscales before clipping, steps the optimizer through the scaler, and updates the scaler.
- CPU bf16 and accelerator fp16/bf16 are validated by trials — if a combination fails, that trial is marked failed and skipped.

### Gradient accumulation equivalence

For an effective batch `B = b × k` and a sample-mean loss:

- Each micro-batch computes `L_i` over `b` samples.
- The engine computes `scaled = L_i / k` and calls `backward()`.
- Gradients sum across the `k` micro-batches: `Σ (1/k) ∇L_i`.
- For sample-mean loss, `L_full = (1/k) Σ L_i`, so `∇L_full = (1/k) Σ ∇L_i`.
- The optimizer steps once after all `k` micro-batches.

The test suite verifies numerical equivalence: with the same seed and deterministic batch stream, `micro=8 × accum=1` and `micro=4 × accum=2` produce matching losses and weights. (For non-mean loss reductions, scale appropriately in your `loss_fn`.)

### Gradient clipping, scheduler and non-finite check

- If `grad_clip` is set, `torch.nn.utils.clip_grad_norm_` runs after unscaling the scaler (when present) and before the optimizer step.
- A scheduler receives one step per optimizer step.
- If the mean loss is not finite, a `TrainingError` is raised rather than silently corrupting weights.

### Checkpoints and deterministic resume

`save_checkpoint(path, epoch=..., extra=...)` writes a `torch.save` payload with format `anynpu-training-checkpoint-v1`:

- policy, model state, optimizer state, scheduler state, scaler state;
- `steps_done`, `samples_done`, `first_loss`, `last_loss`;
- `feeder_position` — the count of micro-batches consumed from the deterministic batch stream;
- `torch_version` and optional extra metadata.

`load_checkpoint(path, strict=True)` restores model/optimizer/scheduler/scaler state, counters and **seeks the batch feeder forward** to the saved position (restarting the deterministic stream and consuming up to that position). This means resumed training continues on the same data sequence rather than repeating the beginning of the epoch. It requires `make_batches(micro_batch, seed)` to be deterministic for a given seed; the built-in demo satisfies this.

## CLI and Python API

### CLI

```bash
# Default demo: heuristic policy, no search
anynpu train --demo

# Search up to 100 acceleration policies, then train the demo with the winner
anynpu train --demo --trials 100 --save-policy policy.json --search-report report.json

# Search controls (top_k is available on autotune_training in the Python API; CLI default is 6)
anynpu train --demo --trials 100 --trial-steps 2 --finalist-steps 6
anynpu train --demo --trials 100 --search-budget 30

# Reuse a saved policy (zero search overhead; device/precision/batch validated)
anynpu train --demo --policy policy.json

# Capability report for the selected device, including acceleration fields
anynpu train --json --device cpu
```

`anynpu train --demo --json` includes:

- `policy_label`, `policy_source` (`heuristic` | `search` | `baseline` | `saved`), `precision`, `micro_batch_size`, `grad_accum_steps`, `threads`, `optimizer_mode`, `policy`, `saved_policy`, `search_report`;
- `autotune`: `trials_requested`, `trials_evaluated`, `speedup_vs_baseline`, `elapsed_s`, `bottleneck`, `diagnosis`, `failed_trials`, `top_trials`.

### Python API

```python
import torch
import torch.nn as nn
from anynpu.training_engine import (
    TrainingTask, TrainingPolicy, AcceleratedTrainer,
    autotune_training, probe_device_profile, heuristic_policy,
    make_adamw_optimizer, save_policy, load_policy, validate_policy,
)

task = TrainingTask(
    make_model=lambda: MyModel(),
    make_optimizer=lambda model, policy: make_adamw_optimizer(model, policy, lr=3e-4, strict=True),
    loss_fn=nn.CrossEntropyLoss(),
    make_batches=lambda micro_batch, seed: my_deterministic_loader(micro_batch, seed),
    effective_batch_size=64,
    supports_channels_last=True,  # only if your model is a convnet
    name="my-task",
)

device = torch.device("cuda:0")  # or "cpu", "mps", "xpu:0", "npu:0" ...
report = autotune_training(task, device, trials=100, trial_steps=2, finalist_steps=6, top_k=6)
print(report.best_policy.label)
print(report.speedup_vs_baseline, report.diagnosis.bottleneck)
print(report.diagnosis.summary)

save_policy("policy.json", report.best_policy)
loaded = load_policy("policy.json")
validate_policy(loaded, probe_device_profile(device), effective_batch_size=64)

trainer = AcceleratedTrainer.from_task(task, device, loaded, seed=0, strict=True)
metrics = trainer.train_steps(50)
trainer.save_checkpoint("checkpoint.pt", epoch=1)
```

`TrainingTask.make_batches(micro_batch_size, seed)` must return a fresh iterable of `(inputs, targets)` pairs (nested tuples/lists/dicts of tensors are moved to the device automatically). Finite iterables are restarted when exhausted; prefer a deterministic stream for fair trials and exact resume.

## Artifacts

### Policy JSON (`anynpu-training-policy-v1`)

```json
{
  "format": "anynpu-training-policy-v1",
  "policy": {
    "device_id": "cpu",
    "device_type": "cpu",
    "precision": "fp32",
    "micro_batch_size": 64,
    "grad_accum_steps": 1,
    "threads": 1,
    "optimizer_mode": "fused",
    "mkldnn": null,
    "allow_tf32": null,
    "fp16_reduced_precision_reduction": null,
    "channels_last": false,
    "compile": false,
    "source": "search",
    "effective_batch_size": 64,
    "label": "fp32,mb64x1,opt=fused,threads=1"
  }
}
```

`load_policy` validates the format and field values; `validate_policy` checks device type, precision availability and effective batch size against the target profile before training.

### Search report (`anynpu-training-search-report-v1`)

The report written by `--search-report` contains the task name, device profile, policy source, selected policy, demo settings and the full `autotune` report: baseline, best, speedup, diagnosis with evidence, notes, top results and every trial result (policy, phase, status, median/mean/min step ms, samples/s, steps measured, peak CUDA memory, last loss, error, selection flag).

## Measured example on the development machine

Environment: Apple Silicon macOS ARM64 VM, 8 logical/physical CPU cores (PyTorch 2.9.0 CPU; oneDNN toggle not exposed so candidate space = 120 policies).

Command: `anynpu train --demo --device cpu --epochs 2 --steps 2 --trials 100 --json`.

Observed result:

- Trials requested/evaluated: **100 / 100** (all 100 requested policies measured).
- Baseline median step time: **0.533 ms**.
- Selected policy: `fp32,mb64x1,opt=fused,threads=1`.
- Best median step time: **0.199 ms** (**2.68×** faster than baseline).
- Search elapsed: **~0.64 s**.
- Bottleneck: **`multi-factor`** — winning changes: optimizer mode `'default' -> 'fused'`; CPU threads default -> `1`.
- Training afterward reached validation accuracy ~79% on the XOR demo in two epochs (the demo is a plumbing/performance smoke test, not a model-quality benchmark).

Timings vary by machine, noise and PyTorch version. The honest claim is that the engine finds and explains a measured speedup for the workload it runs — not that the policy is optimal for every model or that the demo's accuracy is meaningful.

## Verification and limitations

Verified on physical CPU (Apple Silicon macOS, PyTorch 2.9):

- profile probing; candidate generation for CPU and synthetic CUDA profiles; 100-trial search; runtime knob restoration; policy save/load/validation; search report contents; gradient accumulation equivalence; checkpoint save/load/resume; CLI text/JSON paths; error handling.

Not physically verified for this release:

- CUDA, ROCm, Intel XPU, Apple MPS and vendor NPU PyTorch plugins were not run on physical GPU/NPU hardware here (MPS was built into the VM's PyTorch but unavailable). Their branches follow PyTorch's documented autocast/GradScaler/optimizer/TF32 contracts and are covered by unit tests with hand-built device profiles/simulated failure paths.

Other limits:

- Optimizing step time does not measure convergence/accuracy changes from bf16/fp16/TF32; check loss curves and adjust LR when using reduced precision.
- `torch.compile` is off by default (`allow_compile=True` enables it) because compile warm-up can dominate short runs.
- The demo optimizes a tiny MLP; for a real model, call `autotune_training` with your own `TrainingTask`.
- Trial timings are noisy on shared machines; finalist re-measurement and the 0.5% selection margin reduce but do not eliminate noise.
- `channels_last` is only tried when the task declares convolution support.
