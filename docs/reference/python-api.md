# Python integration

Most users need the experiment schema and CLI. Use Python APIs when building
custom launchers, lifecycle hooks or algorithm integrations. Internal storage
composition is not a separate plugin API.

## Experiment declarations

```python
from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig
```

An experiment module exports a `config` value. `Dep`, `DepDataset`, `OsmoDataset`
and `NodeSelectionMatch` live in the same module. See the
[generated field reference](configuration.md) and [configuration guide](../guides/configuration.md).

## Read server state

```python
from dex_scale.cluster.client import DexScaleClient

client = DexScaleClient("localhost:9000")
health = client.health()
workers = client.pool_status()
scripts = client.list_scripts()
learner = client.learner_status("ant_training")
```

[`DexScaleClient`](../../src/dex_scale/cluster/client.py) wraps the HTTP control API.
It also exposes script execution, path management and pool controls. Request
failures raise `DexScaleClientError`. Use the cohort-aware CLI for multi-node learner
replacement; a single server request does not implement the full coordinated
prepare/stop/start/complete protocol.

## Register a learner or rollout

Learners and rollouts are independent extension points:

```python
from dex_scale.learners import DexRLLearner, register_learner
from dex_scale.rollouts import DexRLRollout, register_rollout
```

Subclass the relevant implementation, register it under a name, and import its
module through `learner_setup_scripts` or `rollout_setup_scripts` before lookup.
Set `ExperimentConfig.learner` and `ExperimentConfig.rollout` independently.
The implementations must agree on policy networks, environment metadata and
replay declarations; registration alone does not establish compatibility.

## Add a lifecycle hook

Hooks are Python classes passed directly through `HookSpec`. Define the class
in an importable module available on every participating server and worker:

```python
from dex_scale.lifecycle import Hook, HookContext, HookSpec


class ReportSetup(Hook):
    def on_learner_setup_complete(self, ctx: HookContext) -> None:
        print(f"Learner ready in {ctx.run_dir}")


# In ExperimentConfig(...):
hooks = [HookSpec(ReportSetup)]
```

The implemented phases are `rollout.setup_complete`, `learner.setup_complete`
and `learner.first_update`. The first-update hook runs after loggers are attached;
learner setup completes before that point. Do not assume that checkpoint or iteration hooks are
available merely because they would be useful; the `Phase` enum defines the
current fire sites. See [lifecycle hooks](../tutorials/12_lifecycle_hooks.md)
for deployment-artifact examples and phase filters.

## Algorithm and replay contracts

| Contract | Responsibility | Implementation location |
| --- | --- | --- |
| `dex_rl.core.algorithm.Algorithm` | Updates, schema declaration/binding, training-state hooks | DexRL |
| `dex_rl.core.buffer.Buffer` | Whole-horizon and window reads with defined lifetimes | DexRL `SlotBuffer`, dex-scale `SharedSlotBuffer` |
| `dex_rl.core.types.TensorSpec` | Field shape, dtype, time layout and trailing rows | DexRL core |
| `dex_rl.core.replay_sampler.ReplaySampler` | Resident slot/window selection | DexRL replay plugins |
| `dex_rl.core.retention.Retention` | Resident-data lifetime | DexRL replay rules |
| `dex_rl.core.flow_control.FlowControl` | Admission and pacing | DexRL replay rules |
| `dex_rl.core.planner.MinibatchPlanner` | Minibatch ordering after acquisition | DexRL |

Algorithms must use their buffer contract rather than reach into shared
metadata, a slot table or IPC state. See [the algorithm tutorial](../tutorial_add_algorithm.md)
for registration and assembly signatures.

## Shared storage host

```python
from dex_scale.replay_buffers import SharedGPUStorage, SharedSlotBuffer
```

`SharedGPUStorage` owns payloads, writes and client lifetimes. `SharedSlotBuffer`
owns learner reads and CUDA completion. Assembly supplies ready storage and
declared specs; readers validate immediately. Replay payload shapes and algorithm
TensorSpecs stay fixed for the allocation lifetime. The reporting schema can
append scalar Info fields through the coordinated admission protocol described
in [elastic learners](../elastic_learners.md#collectors-on-the-go); this does not
resize or replace existing replay tensors.

Closing a reader leaves owner storage intact. Closing a writer flushes and
abandons unfinished claims while preserving complete data and learner leases.
Only the owner unlinks the allocation. Use the [package map](../../src/dex_scale/replay_buffers/README.md)
and [lifetime contract](../replay_buffer.md#runtime-apis-and-data-invariants)
when implementing an integration.

## Embedded orchestration

`BaseOrchestrator.stop_learner()` and `restart_learner()` are embedded controls
for one node. Multi-node callers must coordinate the complete cohort phase
sequence. These APIs do not resize DDP or guarantee recovery from an owner crash.
The [lifecycle design](../learner_lifecycle_design.md) describes the session
generation and attachment fencing shared by the CLI and embedded orchestration.
