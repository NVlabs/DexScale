# Compatibility and validation

Treat dex-scale, DexRL, Isaac Lab and the task packages as a compatible
workspace. A successful package installation does not establish simulator,
checkpoint or CUDA IPC compatibility.

## Source basis

The CLI and configuration references are generated and checked against this
repository revision. Use the [release installation guide](../../README.md#installation)
and native-patch manifest when installing a runtime; a documentation build does not qualify a
new combination of simulator, task packages and learning code.

The [DexRL manual](/dex-rl/index.md) is built and released independently from its
own repository. Read its algorithm and checkpoint contracts alongside the host
constraints below when selecting paired revisions.

## Runtime requirements

The [native patch guide](../../patches/README.md) records the Isaac Lab base,
patch hashes and source preparation steps. The
[container guide](../../docker/README.md) describes how that runtime is packaged.
The patch is needed by persistent workers even when incoming rollouts request
fresh stages.

The host imports `check_composition`, `check_window_retention`,
`validate_replay_intake` and `probe_window_starts` from `dex_rl.buffers.compose`.
Companion additions/renames must land in DexRL and advance the installed dependency
pin before the matching dex-scale change. Removals land in dex-scale first.

Loaded rollout builds are fingerprinted once per process and published in
environment discovery. The learner refuses a different build. Restart or
reload processes as a compatible group after changing their installed code.

## Current support boundaries

| Capability | Boundary |
| --- | --- |
| Logical replay windows | One learner shard per node; no per-slot boundary fields; declared recurrent alignment rules |
| Trailing replay windows | Supported feed-forward SAC/TD3 declarations, retaining replay and enough intake/context capacity |
| Multiple local learner GPUs | One storage owner per rank; all owners drain clients at shutdown |
| Writer detach/reattach | Graceful sequential attachment with fresh identity; completed replay remains resident |
| Learner stop/start/restart | Fixed complete cohort, compatible schema and successful old-client drain |
| Live learner modification | Supported algorithm fields at update boundaries; fixed membership; see [supported settings](../live_learner_modification.md) |
| Elastic learners | Explicit membership and placement changes; logical windows and rank-shard checkpoints are excluded; see [validation limits](../elastic_learners.md) |
| Collector replacement | Compatible loaded schema; environment rebuilt and replay retained; see [replacement contract](../collector_replacement.md) |
| Checkpoint restoration | Restores declared training state, not the old replay allocation |
| Simulator reuse | Matching build fingerprint and the native patch's supported owner/property restoration contract |
| Runtime hot reload | Idle-worker workflow; incompatible IPC layouts require owner/client restart together |
| Worker presets | Explicit physics/renderer selection routes through the DexRL adapter to Isaac Lab |

Shared metadata layouts 8/9/10 represent default/logical/trailing storage and
publication tracking. Discovery format, tensor schema and layout must agree
between owners and attached clients. Restart them together after such changes.
Consumed CUDA IPC reference tickets cannot be reused from a discovery file.

## What has been checked

The [lifecycle validation section](../learner_lifecycle_design.md#native-simulator-validation)
describes the source-pinned Dextrah benchmarks and the bounded memory checks,
including their remaining limitations. Within-backend timing comparisons do not
establish identical workloads across backends.

CPU Gloo tests exercise coordinated stop/restart with simulated nodes and real
ranks. Physical multi-host GPU/NCCL restart remains unverified. Sequential GPU
writer reattachment tests do not establish scheduler-driven migration or safe
overlap of old and new clients.

Earlier rewards and throughput do not validate a changed window mode, retention
rule, policy transport or collection schedule. The browser visualizer models
selected contracts; it is not a performance predictor.

The new first-run example is checked for configuration and command consistency
without starting a simulator during documentation builds. It is a startup
recipe, not a newly measured training result.

## Include these in a reproducibility report

- dex-scale, DexRL and task-package revisions, plus the runtime image/patch identity.
- Resolved `dex_scale_launch_config.yaml` and `dex_rl_exp.yaml` records.
- GPU topology, worker counts, selected physics/renderers, horizon and replay settings.
- The exact checkpoint and its configuration/attachment files.
- Metric scope and whether the run completed its budget or exited early.
