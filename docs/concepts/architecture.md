# Architecture

**Isaac Lab defines the environment, DexRL defines learning, and DexScale manages
distributed execution.** DexRL builds policies and critics with
`neural_blocks.BlockGraph`. The same learning contracts support a local training
process and independently managed simulation workers and learners.

Start with the [learning path](/overview/learning-path.md) for an ordered route
through installation, local training, evaluation and distributed execution.
This page explains how the libraries fit together and where each piece of state
lives.

DexScale disaggregates data generation, GPU experience storage and policy
optimization. That separation supports the project's central workflow: humans
and LLM agents evaluate behavior, revise the experiment and carry compatible
state forward. In this runtime, a persistent worker collects experience into
shared GPU storage; a learner reads it, updates an algorithm and publishes
weights for the workers.

## How the libraries fit together

There are two inputs to learning: an environment that produces experience and a
model that turns observations into actions. Isaac Lab supplies the environment;
`neural_blocks` supplies composable model graphs. DexRL connects them through
its policies, algorithms, collection loop and buffer contracts.

| Library or runtime | Uses | Owns |
| --- | --- | --- |
| Isaac Sim and physics backends | The compatible GPU, driver and simulator runtime | Physics, rendering and sensor infrastructure |
| Isaac Lab | The simulation backend and task assets | Environments, observations, actions, rewards, resets and preset validation |
| `neural_blocks` | PyTorch and the selected model's dependencies | Reusable neural blocks, their graph wiring and `BlockGraph` execution |
| DexRL | Isaac Lab environments and `neural_blocks` graphs | RL policy behavior, algorithms, replay rules, optimization and checkpoints |
| DexScale | Isaac Lab workers and DexRL's declared learning contracts | Process placement, shared GPU storage, policy transport and experiment lifecycle control |

The simulation branch runs from **Isaac Sim / backends → Isaac Lab → DexRL**.
The model branch runs from **PyTorch → neural_blocks → DexRL**. DexScale hosts
these components when collection and optimization run in separate processes.
Installing a learning package alone does not provision the simulator, task assets
or a compatible set of source revisions.

## Choose where the runtime lives

| What you want to do | Where the dependencies run | Installation path |
| --- | --- | --- |
| Train and evaluate locally | One compatible simulator environment with Isaac Lab, `neural_blocks` and DexRL | [Install DexRL](/dex-rl/installation.md) |
| Run persistent workers and separate learners | The GPU server's environment, with DexScale and this revision's native Isaac Lab stage-reuse patch | [Install the DexScale runtime](/dex-scale/getting-started/installation.md) |
| Send launch, status and log requests remotely | A control environment with DexScale and its declared package dependencies; simulation and learning remain on the servers | [Install the remote client](/dex-scale/getting-started/installation.md#control-a-remote-server) |

Standalone DexRL does not require a DexScale server or the persistent-worker
stage-reuse setup. A remote control client does not start a simulator for these
commands, although the package currently declares Torch as a dependency. For
the complete order of installation and checks, use the
[shared installation guide](/overview/installation.md).

Read [DexRL architecture](/dex-rl/architecture.md) for the local training loop,
model composition and algorithm interfaces. Continue below for the distributed
runtime, then use the DexScale manual's [replay architecture](../replay_buffer.md),
[simulator and learner lifecycles](../learner_lifecycle_design.md) and
[interactive data plane](data-plane.md) for the implementation contracts.

## Disaggregated, live-editable learning on Isaac Lab

The project website, paper and overview video present DexScale as **a
disaggregated, live-editable framework for continual robot learning at scale**.
Experiments evolve as researchers and LLM agents revise tasks, rewards, curricula,
data sources and compute in response to observed behavior. Each operation has
an explicit boundary for retained, restored and reset state. Independent
component lifetimes make those boundaries possible.

```{figure} /assets/diagrams/stack-ownership.svg
:alt: Isaac Lab owns the environment, DexRL owns learning, and DexScale coordinates execution; task and learning definitions support local and distributed training.
:name: stack-ownership
:figclass: dex-diagram

Task and learning definitions carry across execution hosts. DexScale supplies the
distributed runtime around Isaac Lab and DexRL. [Open the SVG](../assets/diagrams/stack-ownership.svg).
```

Develop an Isaac Lab task, train it locally with DexRL, then configure DexScale
to distribute collection and learning. Task and learning definitions carry
across hosts; placement, batch sizes and replay geometry must be configured for
the chosen topology.

The architecture separates four responsibilities: **data generation,
experience management, policy optimization and runtime orchestration**. Isaac
Lab environments produce experience. DexRL declares the learning and replay
contracts. DexScale hosts their shared GPU storage and independently managed
processes. The control interface lets researchers and agents act on that runtime.

## From evaluation to the next experiment

The overview follows task creation and validation, policy training, behavioral
evaluation, and a decision to revise the experiment or retain a checkpoint.
Humans and LLM agents use the same CLI and API; using an agent is optional.
Task definitions and policy checkpoints serve different purposes: one specifies
the environment; the other supplies learned state for a compatible subsequent
trial. Continual experimentation builds on these evaluated results as objectives
and data sources evolve.

```{figure} /assets/diagrams/agent-research-loop.svg
:alt: A researcher or agent defines an experiment, trains a policy, evaluates behavior, then revises the experiment or retains a compatible checkpoint.
:name: agent-research-loop
:figclass: dex-diagram

The research loop connects experiment controls to behavioral evidence and the next
decision. [Open the SVG](../assets/diagrams/agent-research-loop.svg).
```

Follow the [agent workflow guide](../guides/agent-workflows.md) for the controls
that connect these stages.

Mixing compatible tasks, physics engines and camera renderers changes the
experience supplied to a policy. Changing worker placement changes where that
experience is produced. Editing an experiment must also specify which state
remains valid: simulation, replay and learner state have separate owners.

The runtime exposes separate controls for these interventions:
[live learner modification](../live_learner_modification.md) changes supported
training settings without replacing allocations;
[collector replacement](../collector_replacement.md) reloads compatible task code
while retaining replay; and [elastic learner resizing](../elastic_learners.md)
changes a declared elastic cohort's placement while preserving surviving owners.
Live modification currently requires fixed membership. Collector replacement can
mix old and new rewards in retained replay, and elastic execution has explicit
backend, topology and validation limits.

[Coordinated learner replacement](../guides/learner-lifecycle.md) is a different
operation: it recreates learner allocations and discards replay.
[Stage reuse](../learner_lifecycle_design.md) preserves compatible simulation
across separate rollout scripts. Use each operation's contract to determine what
is retained, restored or rebuilt.

## Processes on one node

```{figure} /assets/diagrams/node-runtime.svg
:alt: Control requests coordinate persistent rollout workers and learner subprocesses. Workers write shared GPU replay, learners read through SharedSlotBuffer and publish policy weights. CPU metadata governs ownership; DDP synchronizes gradients across nodes with local replay on each node.
:name: node-runtime
:figclass: dex-diagram

Control, shared GPU payloads and cross-node gradient synchronization have separate
paths. The learner owns replay and policy allocations; workers attach as clients.
[Open the SVG](../assets/diagrams/node-runtime.svg).
```

The server manages workers and standalone processes. The orchestrator manages
one experiment: it chooses workers, starts learners, coordinates discovery and
monitors health. A DexScaleSimWorker retains the simulator process between scripts.
The learner is a normal subprocess and owns its replay and policy allocations.

HTTP carries control requests and discovery. CUDA IPC and the host's GPU copy
paths carry payloads inside a node; there is no HTTP request per environment
step or replay sample. Across nodes, learner ranks synchronize through PyTorch
distributed. Replay storage and policy IPC remain local to each node.
Elastic admission can add learners on another server, but that server also needs
collectors to feed its local allocation. It does not add network replay transport.
See [elastic placement](../elastic_learners.md) for the supported admission and
shrink sequence.

## The package boundary

| Responsibility | Owner |
| --- | --- |
| PPO, DAgger, SAC/TD3 losses and targets | DexRL algorithms |
| Reusable neural blocks and graph execution | `neural_blocks.BlockGraph` |
| RL policy wrappers, critics and inference records | DexRL |
| `Algorithm`, `Buffer`, `TensorSpec`, replay plugin contracts | DexRL core |
| Claims, sample selection, retention, accounting and logical indexing | DexRL `SlotTable` and its plugins |
| Local collection and storage | DexRL `LocalCollector` and `SlotBuffer` |
| Shared GPU allocation, IPC and writer attachments | dex-scale `SharedGPUStorage` |
| Distributed learner reads and CUDA completion | dex-scale `SharedSlotBuffer` |
| Process locks, discovery, timeouts and lifecycle control | dex-scale |
| Simulation, assets, sensors and preset validation | Isaac Lab and the task package |

An algorithm consumes `dex_rl.core.buffer.Buffer`. It does not need to know
whether the host is a local `SlotBuffer` or a distributed `SharedSlotBuffer`.
The latter implements that interface directly; it does not wrap a local buffer.

The learner adapter maintains `self.storage` for payload ownership and
`self.buffer` for reads and host telemetry. The algorithm receives the buffer
interface through `bind_buffer`. Optimizer, checkpoint and external-collection
integration use the declared `Algorithm` hooks.

## Startup follows the data dependencies

1. The CLI loads an `ExperimentConfig`, applies overrides and selects servers.
2. Rollout setup resolves the task YAML and constructs the environment. It
   publishes observation/action shapes, configuration location and build identity.
3. Learner setup resolves the same configuration and constructs the algorithm.
4. `algo.tensor_specs(window_mode)` declares the fields the learner needs.
5. Each local learner rank allocates a storage shard. The host translates
   declarations into physical storage and publishes attachment endpoints.
6. Setup constructs `SharedSlotBuffer`, validates composition and calls
   `algo.bind_buffer` before signaling readiness.
7. Writers attach to the ready generation, load its policy and begin collection.

This ordering catches unsupported replay combinations before collection. The
training payload schema remains fixed for its lifetime. New scalar reporting
keys can be admitted between horizons through the
[Info schema protocol](../elastic_learners.md#collectors-on-the-go); this does not resize the
training payload. Changing model shapes, horizon, replay layout or environment
schema requires a new compatible experiment setup.

## A rollout and an update

A writer claims a contiguous range of slots. One slot holds one environment's
nominal horizon of `T` transitions. It writes the declared fields and completes
the claim after GPU writes finish. Trailing mode also waits for declared future
rows before publication.

Whole-horizon algorithms such as PPO acquire a batch through `Buffer.acquire()`.
Window consumers such as SAC/TD3 draw anchors, gather the required context and
assemble targets in the algorithm. Replay sampling selects resident data;
minibatch planning orders the already-acquired batch.

The reader leases source slots while GPU work can still reference them.
`zero_copy` whole-horizon reads hold sources through the update; `copy_out`
releases them when its copy completes. Window reads gather private tensors and
keep their sources leased until the gather completes in either mode.

The learner then publishes policy state through `SharedPolicy`. A live
shared source can overlap optimizer writes. Frozen mode uses a guarded snapshot
and forces rollout-local copies. Neither mode synchronizes the entire training
and collection schedule. See [policy sharing](../policy_sharing.md).

The horizon and slot examples above describe single-action policies. For
action-chunk policies, collection uses DexRL's resolved decision horizon and
sequence declarations while physical simulation continues at control cadence.
PPO and synchronous DAgger support this path; elastic action-chunk execution
remains unqualified.

## Multiple learner ranks

Each local learner rank owns a shard on its GPU. Writers map the shards they
need; CPU metadata and the allocator lock coordinate their ownership. Multiple
nodes each have their own local replay storage and policy transport, while DDP
coordinates their learners.

`learner_batch_slots` is a **per-rank** batch size, and replay capacity is a
**per-node** total. A rank must be able to assemble its batch inside its shard.
Logical windows currently require one learner shard per node. Trailing windows
support multiple shards for their supported feed-forward algorithms.

Shutdown also has distributed ownership: every local owner signals shutdown
and waits for global client counts before dropping its allocation. A process
signal or timeout cleanup does not establish a successful CUDA IPC drain.

## Two independent lifetimes

| Operation | What remains alive |
| --- | --- |
| Successful rollout finishes | The worker and its retained simulator context/stage; environment wrappers and training attachments are released |
| Next launch uses `rollout_stage="reuse"` | A compatible retained simulation is adopted by fresh environment wrappers |
| Next launch uses `rollout_stage="fresh"` | The old retained context is replaced before the new script |
| `learner stop` | Rollout scripts and environments stay loaded; old replay and policy attachments drain |
| `learner start` / `restart` | Fresh learner allocations and a new generation; training state comes from a checkpoint or explicit fresh start |
| `dex_scale stop` | The experiment ends, including disconnected rollouts waiting for a learner |

See [simulator and learner lifetimes](../learner_lifecycle_design.md) for the
attachment protocol, support limits and native patch validation.

## Reading the code

Start with [the experiment schema](../../src/dex_scale/cluster/config.py),
[the DexRL learner adapter](../../src/dex_scale/learners/dex_rl.py) and
[the rollout adapter](../../src/dex_scale/rollouts/dex_rl.py). The
[replay package map](../../src/dex_scale/replay_buffers/README.md) describes
the storage components. To implement learning behavior, start in DexRL and
follow [adding an algorithm](../tutorial_add_algorithm.md).
