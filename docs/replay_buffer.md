# Replay storage and sampling

DexRL owns replay semantics. Its local `SlotBuffer` and dex-scale's
`SharedSlotBuffer` implement the same `Buffer` interface over different storage.
Algorithms, replay samplers, retention and flow-control plugins remain in DexRL;
dex-scale supplies process coordination and CUDA IPC.

Application components communicate through DexRL's core contracts. Assembly
chooses concrete classes; algorithms must not inspect a host's slot table, IPC
storage or private attributes. Shared implementation helpers may compose each
other directly inside the buffer host.

This document describes the current implementation. The [package map](../src/dex_scale/replay_buffers/README.md)
lists modules and API migrations; [window modes](replay_windows.md) covers layout
costs, examples and topology limits. Earlier design and handoff documents are
historical records.

## Concepts

| Term | Meaning |
| --- | --- |
| Slot | One environment's nominal horizon of `T` transitions. It is the unit of completion, metadata and leases. Fields may have additional trailing rows. |
| Allocation block | A contiguous group of environment slots claimed together. Logical writers may claim multiples of the owner's base block size. |
| Round | The configured collection volume: `round_slots × T` transitions. Under the standard launcher, `round_slots = envs_per_rollout × rollout worker count`; it sizes flow-control slack. |
| Replay sampler | Chooses resident slots or window anchors. `ReplaySampler` reads a `SlotView` of metadata; it does not read observation tensors. |
| Retention | Decides when data is freed or recycled. `ReplayRules` combines retention and flow control. |
| Logical index | Maps continuous trajectory fragments to physical slots and claim generations without copying their payloads. |

`policy` and `policy_version` refer to the control policy being trained. Replay
settings are called rules, samplers and flow control.

## Ownership and setup

```text
                      DexRL Algorithm
                           Buffer API
                     /                 \
       DexRL SlotBuffer          dex-scale SharedSlotBuffer
       collector + reader         learner reads + CUDA completion
               |                         |
               |                  SharedGPUStorage
               |                  allocation, IPC, writer clients
               |                         |
               |                    SlotManager
               |                  lock, polling, heartbeats
               \                         /
                        SlotTable
          claim, select, account, free, reset, index updates
                           |
                 LogicalWindowIndex (logical mode)
```

`SharedGPUStorage` uses `TensorStore` for physical GPU tensors and CUDA IPC
handles, and `SharedMetadata` for shared coordination columns. `SlotManager`
calls DexRL's `SlotTable` under the allocator lock. The table owns replay
decisions and updates its logical index at the same mutation boundary. Hosts do
not send a second set of index notifications.

| Integration boundary | Contract | Responsibility |
| --- | --- | --- |
| Host learner → algorithm | `core.algorithm.Algorithm` | Update/train, TensorSpec declaration, buffer binding, optimizer/checkpoint and external-collection hooks |
| Algorithm → training data | `core.buffer.Buffer`, `Batch` | Schema and composition checks, acquisition, window reads and read lifetime |
| Collector → policy/environment | Core policy APIs, `RolloutRecord`, `VecEnv` | Inference records and environment step/reset; distributed transport stays in the host |
| Table → replay sampler | `core.replay_sampler.ReplaySampler`, `Requirements` | Select resident slots/window anchors from `buffers.slot_view.SlotView` |
| Table → retention / flow | `core.retention.Retention`, `core.flow_control.FlowControl` | Resident-data lifetime and admission decisions |
| Algorithm → minibatch ordering | `core.planner.MinibatchPlanner` | Order an already acquired training batch |

Paths in this table are relative to `dex_rl`. `TensorSpec`, `RolloutRecord`,
`Batch` and `SlotView` are exchanged data, not separate services requiring ABCs.
The host's `DexRLLearner.buffer: SharedSlotBuffer` reference supplies telemetry;
other learners use the raw-horizon API. `algo.buffer` receives the core `Buffer`
interface. That keeps host reports out of the reusable algorithm contract.

There are no buffer subclasses for individual window modes. Local `SlotBuffer`
combines collection and reads in one thread; distributed `SharedSlotBuffer`
reads storage that independent processes can write. These scheduling differences
are checked as host capabilities during binding.

Setup follows the information dependencies:

1. Discover the environment's observation/action shapes and resolve configuration.
2. Construct the algorithm with its rollout horizon. It can exist with
   `buffer=None` during setup; `algo.tensor_specs(window_mode)` declares its data.
3. Allocate storage from those declarations. Dex-scale translates algorithm
   `TensorSpec` fields into physical `StorageTensorSpec` fields and adds host
   reporting aggregates.
4. Construct the ready `SharedSlotBuffer` and call `algo.bind_buffer(reader)`.
   Schema and composition validation finish before advertising readiness.

Standalone construction with an existing `SlotBuffer` uses the same declaration
and binding methods. The algorithm's no-argument `algo_tensor_specs()` extension
hook remains available to companion algorithms such as SFZ PlayPPO.

Worker clients attach to published storage independently of the learner view.
Sequential detach flushes writes, abandons unfinished claims and closes the
client's IPC attachment; completed data and learner leases remain. A new client
gets a fresh logical incarnation, even when its worker ID is reused. Changing
its environment count starts new streams. The current allocator supports
one-, two- and four-block claims; the standard launcher still creates equally
sized workers. Replacing a client that is still writing requires fencing those
writes before reuse. Client lifecycle support is separate from a scheduler API
for arbitrary worker migration.

## Configuration

The canonical layout knob belongs to the DexRL YAML:

```yaml
buffer:
  capacity_slots: 32768
  learner_read: zero_copy
  window_mode: default          # default | logical | trailing

algo_cfg:
  replay:
    sampling: UniformWindows
    retention: RecycleOldest
    flow_control: NoFlowControl
    min_complete_slots: 8192
```

This is a window-consumer example; capacity and intake must match the resolved
environment count and horizon. Whole-horizon consumers instead specify
`buffer.batch_slots` and omit `min_complete_slots`.

Dex-scale uses its existing YAML override path:

```python
task_args={"buffer.window_mode": "logical"}
```

`NodeConfig.replay_buffer.window_mode` is rejected with that replacement named.
Per-node capacity, read mechanism, claim locality, writer timeout and the lock
bound remain host settings:

```python
replay_buffer=dict(
    capacity_slots=81920,
    learner_read="zero_copy",  # zero_copy | copy_out
    claim_locality="require",  # require | prefer
    stale_timeout_s=60,
    metadata_lock_timeout_s=30,  # a dead lock holder fails loud instead of hanging every process
),
learner_batch_slots=8192,      # per learner rank; whole-horizon consumers only
```

`zero_copy` keeps a shared whole-horizon read leased through its update;
`copy_out` releases its sources once the GPU copy finishes. Window reads gather
selected data and release their source leases after those copies complete.
Standalone supports `zero_copy`; its default/trailing draws need no process
leases because collection and training share one thread.

`claim_locality` decides where a writer colocated with a learner shard claims
while its own shard is full. EMPTY grid positions are ordered pure-local, then
straddling into the local shard, then foreign. `require` (default) keeps a claim
that fits inside one shard on the pure-local tier and waits, so per-step writes
stay on-device and the P2P route serves only claims that span shards and writers
with no colocated shard; `prefer` falls through to the first free position in
that order. A recycling retention still names its victim by age.

Cross-GPU writes travel through a per-shard P2P copy process fed by a bounded
queue (`NodeConfig.p2p_queue_size`, default 100). A writer waits at most
`NodeConfig.p2p_backpressure_timeout` seconds (default 0.001) for space in a full
queue; past that, or when the copy process has died by the flush that precedes
publication, the write raises instead of publishing a horizon whose rows were
never written. The rollout script exits and its claim is abandoned. Raise the
depth or the timeout only when the P2P status line shows the queue pinned near
full.

Algorithm replay settings live in `algo_cfg.replay`; dex-scale can override
those through `task_args["algo_cfg.replay.<key>"]`. `SharedStorageConfig` and
`BufferConfig` transport the resolved allocation and replay settings to
attachers. They are not a second user-facing source for window semantics.
The existing user and wire key remains `replay_buffer`.

### Window modes

| Mode | Storage and sampling | Main constraint |
| --- | --- | --- |
| `default` | Windows fit inside one physical slot. Collection and storage geometry stay as configured. | Tail rows can be ineligible as loss anchors; recurrent burn-in may systematically exclude rows. |
| `trailing` | The rollout fills selected future rows into the same slot before publication. Reads stay within that slot. | Feed-forward SAC/TD3, retaining replay, per-step declarations and enough capacity for pending tails/intake. Supports multiple learner shards. |
| `logical` | The index resolves history and future across physical fragments, then the reader gathers a window. | One learner shard per node; snapshot alignment for recurrent draws; no per-slot boundary fields. |

For the shipped feed-forward n-step path, default mode requires `n_step + 1`
rows; recurrent draws need `burn_in + seq_length + n_step`. Longer slots reduce
some boundary loss but also change collection cadence and memory use.

Trailing lengths come from the algorithm's `TensorSpec.trailing_steps`.
Bootstrap actor/critic input keys receive `n_step` extra rows; rewards and end
flags receive `n_step - 1`. Unused observations and actions get none. Shared
actor/critic input keys are stored once. The rollout keeps pending claim
identities and offsets, fills them through its normal write path and publishes
only when every declared row is ready. Backpressured trailing writers refresh
pending claims; reclaimed claims are dropped after identity validation.

Logical storage records worker incarnation, environment group and fragment
order. Physical adjacency never implies temporal adjacency. A draw validates
and leases every participating slot atomically; it does not hold partial leases
while waiting for missing context. Subsequent fragments make interior anchors
eligible, but random sampling does not promise every transition is trained
before eviction. Index updates are incremental by allocation block; initial
attachment, reset and journal overflow scan block descriptors. Custom samplers
and heavy contention can still scan candidate starts.

The Ant/Shadow Hand SAC and TD3 configurations inherit logical windows from
their DexRL task YAMLs; explicit trailing variants preserve matching operating
knobs. Override `buffer.window_mode` through `task_args` for a default-layout
comparison. Correctness and FPS checks do not establish reward parity.

## Replay samplers, retention and flow control

Sampling chooses what is read; retention decides whether it remains resident.
`MinibatchPlanner` handles the later, separate task of ordering an acquired
training batch. It does not select data from replay storage.

| Family / config key | Built-ins | Behavior |
| --- | --- | --- |
| `ReplaySampler`, window / `replay.sampling` | `UniformWindows`, `PrioritizedWindows` | Anchors with replacement; uniform or weighted by priority raised to `alpha`. |
| `ReplaySampler`, slot / `replay.sampling` | `OldestFirst`, `LeastTrainedFirst`, `UniformReplay`, `Prioritized` | Whole units by age, training count, uniform draw or priority. |
| Gating slot samplers / `replay.sampling` | `VersionWindow`, `MixedFreshReplay` | Restrict version age or require a fresh-data fraction. |
| `Retention` / `replay.retention` | `FreeAfterUse`, `KeepKUses`, `KeepUntilStale`, `RecycleOldest` | Free after consumption, bound read count, expire stale data or retain until recycling. |
| `FlowControl` / `replay.flow_control` | `NoFlowControl`, `ReplayRatio`, `MinFreshFraction` | No pacing, bounded training-to-insertion ratio or a freshness gate. |
| `MinibatchPlanner` / `algo_cfg.planner` | `EpochPermutation`, `VersionStratifiedBatchSampler` | Permute each epoch or distribute the batch's version mixture across minibatches. |

`VersionStratifiedBatchSampler` keeps each minibatch's count per version within
`1 + G × share` of its proportional count, where `G` is the number of distinct
versions. This changes minibatch composition, not the loss's staleness correction.

Plugin configuration accepts a bare built-in name, a mapping such as
`{type: KeepKUses, k: 2}`, or `KeepKUses(k=2)` with literal keyword arguments.
Parameterized plugins still require their constructor arguments. Third-party
plugins use a dotted path in a mapping. Unknown names, keys and incompatible
combinations fail explicitly.

### Retention and composition

- Sampler granularity must match the consumer (`slot` or `window`), and the
  retention rule must support the selected read mode.
- A sampler that needs a retained pool cannot use `FreeAfterUse`. A retaining
  pool needs a sampler that rotates over it: `OldestFirst` would repeatedly
  select the same oldest data. `LeastTrainedFirst` is the whole-horizon default
  when retention is enabled.
- `RecycleOldest` with `zero_copy` recycles the oldest unleased block that was
  read or is no longer selectable. With `copy_out`, its physical ring can recycle
  an unleased unread block; discarded unread data is counted. Logical retention
  uses the logical index's fragment ordering and shared state/lease checks.
- A gate must have a way to make progress: declared writer backpressure,
  retention that frees without a learner read, or a victim rule paired with a
  sampler that expires old units. Otherwise both sides could wait for the read
  that the gate prevents. `ReplaySampler.selectable()` distinguishes still-needed
  unread data from expired data.
- Whole-horizon training over retained data requires bounded replay or a loss
  that declares staleness tolerance, such as target-anchored/decoupled PPO or
  DAgger's pure behavior cloning. A tolerant loss does not bound compute use.
- Retention that only frees at whole-horizon consumption is refused for a window
  consumer unless it also supports draw-time freeing. In particular,
  `KeepKUses`/`KeepUntilStale` are not interchangeable with `RecycleOldest` for
  SAC/TD3. Custom retention must explicitly support logical fragments to run in
  logical mode.
- Every window consumer requires retaining storage, including custom samplers
  that do not declare `needs_retained_pool`: a window draw never consumes a slot.
- Window consumers require `min_complete_slots` and forbid `batch_slots`;
  whole-horizon consumers require the reverse. Schema, context capacity and
  startup geometry are validated at binding before collection starts.
  Intake cannot exceed one learner shard's capacity. Trailing capacity accounts
  for the longest declared TensorSpec tail, not just the requested window span.

Useful pairings are `OldestFirst + FreeAfterUse` for FIFO whole-horizon reads,
`LeastTrainedFirst + RecycleOldest` for repeated whole-horizon coverage (with
an appropriate loss/flow), and `UniformWindows + RecycleOldest` for off-policy
replay. `NoFlowControl` removes flow gates; capacity, leases and retention can
still prevent a claim.

### ReplayRatio math and startup

Let `I` be inserted transitions, `D` drawn training transitions, `r` the target
ratio and `S = tolerance_rounds × round_slots × T` the slack. After seeding:

```text
writer may claim: I × r − D <= S
learner may draw q transitions: D + q <= I × r + S
```

The writer gate checks current debt before reserving the new claim under the
same lock. A draw must fit within `2 × S` for the two pacing gates to overlap.
A whole-horizon consumer that frees each round after one read cannot satisfy
`r > 1`; that configuration requires retaining replay.

The guaranteed seed is `ceil(r) × round_slots` slots. At bind, dex-scale checks
that this can reach intake on every learner shard, including trailing
publication delay or logical context. Increasing steady-state tolerance does
not extend that seed. Slot availability and data coverage are additional
conditions; ratio arithmetic alone does not establish runtime progress.

Standalone collection and learning are serial, so its `SlotBuffer` rejects
learner-gating samplers and gated/backpressured flow control. It cannot wait on
its own future collection or training. Distributed clients can poll while the
other side runs; timeout and shutdown remain explicit outcomes.

## Runtime APIs and data invariants

`Buffer.metadata()` returns a detached CPU snapshot; the shared host copies its
columns under the allocator lock. Internal sampling uses the live table while
holding that lock. Full snapshots cost memory proportional to slot capacity and
are for explicit inspection, not a prerequisite for each draw. Window draws use
the already-bound retention and flow plugins. GPU gathers and copy-completion
fences remain outside the allocator lock.

Closing a reader is idempotent and rejects subsequent reads. Whole-horizon
acquisitions must exit before close; pending window reads finish before their
leases are released. Closing the reader does not close the owner's GPU storage.

Local collectors use handles returned by `begin_rollout(policy_version)`, write
declared fields with `add_timestep`/`write_timestep`, store recurrent snapshots
and boundary fields when declared, then complete or abandon the rollout.
Distributed rollouts use `SharedGPUStorage.claim_slots`, its write methods and
`mark_complete`; they do not write through the learner's `SharedSlotBuffer`.
Dex-scale learners and rollouts name this payload owner `self.storage`. `DexRLLearner.buffer`
is the typed shared reader; `algo.buffer` remains the algorithm's core `Buffer`
read interface.

Whole-horizon algorithms use the common read API:

```python
with buffer.acquire() as batch:
    flat = batch.flat()
    # Or batch.windows(seq_length), with batch.meta for per-sample metadata.
```

SFZ use `SharedSlotBuffer.acquire_horizons()` for the raw storage
field dictionary. Exiting the context settles accounting and read lifetime;
callers do not separately wait/consume through storage. If assembly fails before
a batch is delivered, sources are released without counting a training read.

Off-policy return assembly lives in `dex_rl.algos.off_policy.replay`. It uses
`draw_anchors`, `gather`, optional boundary/snapshot reads and `end_draw` over
one active draw. The buffer has no algorithm-specific `sample(..., gamma, ...)`
API and does not compute n-step targets. Shared reads keep leases until CUDA
completion; local default/trailing draws do not need those process leases.

The shared table enforces legal state transitions and derives status counts from
its columns. Claims cannot rewrite leased slots. Logical index mutations follow
table mutations; claim generations reject stale publication/cleanup. These
checks do not fence a still-running old process's GPU writes, so orderly detach
or external fencing is required before replacing an active writer.

`done[t]` marks episode start for `obs_t`; `terminated[t]` and `truncated[t]`
describe the transition out of `obs_t`. Storage boundaries do not become episode
boundaries or silently shorten n-step targets. Declared boundary fields remain
associated with their retained round. Observation normalizers use the core
`Buffer.read_since(cursor, keys)` contract in all three modes (an exploration
module reads `rounds=True`: the same rows folded into whole writer rounds,
`[num_rounds * T, envs_per_rollout, *]`). It snapshots
publication progress with the surviving nominal rows on this learner's shard,
including delayed or out-of-order completions. Claims, replay draws and trailing
context do not count as fresh observations. The algorithm advances its cursor
after processing the returned data; evicted publications are skipped. Sources
are leased until GPU copies finish, without training accounting. Cursors survive
clear within the same storage lifetime and must start at zero for new storage.
See [publication tracking](replay_windows.md#observation-normalizer-progress)
for CPU memory, overflow recovery and temporary gather-memory limits. Reports
distinguish acquired-batch staleness from the oldest data still resident.

Host scalar episode/reporting aggregates use GPU completion fences together
with the CPU lock: writers finish adds before publishing their contribution
count, and readers finish copy/reset before unlocking. Pending stream work is
drained before lock acquisition. These operations run per horizon/report;
slot payload publication and leases have their own completion requirements.
See [data-plane metrics](data_plane_metrics.md) for reporting denominators and
the distinction between claims, draws and unique gradient rows.

GPU tensors hold payloads; allocation, addresses, copies, gathers and training
run there. Ownership decisions stay in CPU shared memory under the process lock.
`SlotView`, slot selection and table bookkeeping use NumPy CPU views; logical
index math uses Torch CPU views. Default/trailing row selection uses the
sampler's Torch device hook. Local replay has private RNGs derived from Torch's
initial seed without drawing from its training stream; the distributed reader
derives its metadata RNG the same way from the process Torch seed (or
`BufferConfig.seed` when set) mixed with the shard index, and uses the process
Torch generator for row draws. Changing layout changes the eligible population,
so identical seeds do not imply identical samples.

## Validation and extension

Run the focused suites from their respective repository roots:

```bash
# DexRL
python -m pytest -m replay_buffer -q -p no:cacheprovider

# dex-scale; GPU commands require the workspace GPU environment
scripts/test_replay_buffer.sh
scripts/test_replay_buffer.sh --gpu
scripts/test_replay_buffer.sh --all
```

Coverage includes local/shared table parity, leases and writer races,
claim-generation cleanup, trailing field contents, logical joins/deaths/restarts,
heterogeneous block claims, plugin composition and configuration round-trips.
The [visualizer](../tools/dex_scale_data_viz/index.html) models the three modes,
logical rings and worker lifecycle; its laws run through `test.cjs`. It is a
schematic with illustrative timing, not a GPU FPS predictor.

To extend sampling, subclass `dex_rl.core.replay_sampler.ReplaySampler`,
declare `Requirements` from the same module, implement `select(view, count, rng)` and override
`selectable(view)` if eligibility differs from completeness. The metadata view
is `dex_rl.buffers.slot_view.SlotView`.

For default/trailing layouts, `window_starts(count, *, max_start, stride, device,
generator=None)` chooses rows within each selected slot. Both hosts call this
hook on the payload device; its default is uniform over the valid stride grid.
Custom implementations return valid int64 indices without reading GPU results
back to the host. Logical mode selects complete eligible `(slot, start)` pairs
through `select`, because continuity and leases can vary by start position.
Standalone row draws now use a private Torch generator: they remain repeatable
and leave the policy RNG untouched, but do not reproduce the prior NumPy replay
sequence exactly.

To extend retention, subclass `dex_rl.core.retention.Retention`, implement
`frees` and the needed allocation/victim hooks, and declare its retention/read
capabilities. Logical support uses `claimable_fragment`; it must be explicit.
Flow plugins subclass `dex_rl.core.flow_control.FlowControl`, declare their gating/backpressure contract
and implement writer/learner admission. Optional `validate_composition` and
`validate_intake` hooks reject plugin-specific combinations and insufficient
startup geometry; hosts do not inspect a concrete flow's attributes. The same plugins run through the shared
table in both hosts, subject to each host's scheduling and layout constraints.
