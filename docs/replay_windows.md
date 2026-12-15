# Replay window modes

Select the layout in the DexRL YAML used by both hosts:

```yaml
buffer:
  window_mode: trailing  # default | logical | trailing
```

To override it for a dex-scale experiment, use the existing `ExperimentConfig`
override section:

```python
task_args={
    "algorithm": "sac",
    "buffer.window_mode": "logical",
}
```

| `window_mode` | Reads | Storage | Host support |
| --- | --- | --- | --- |
| `default` | Windows fit inside one horizon | Existing layout | Existing consumers/shards |
| `logical` | Windows span linked fragments | No duplicated payload | One learner shard per node |
| `trailing` | One completed slot including context | Selective extra rows | Multiple learners/shards |

The YAML is loaded with includes and then `task_args`/CLI overrides are applied.
That resolved mode configures both algorithm TensorSpecs and the shared buffer;
workers receive it through the published buffer configuration. Omission selects
`default`. `NodeConfig.replay_buffer.window_mode` is rejected: move the value to the
YAML or `task_args["buffer.window_mode"]`. Capacity, learner read mode and IPC
settings still come from `NodeConfig`; the YAML's standalone capacity/read settings
do not size the distributed host.

Shared-memory clients attach using the owner's mode. A mode change needs a fresh
buffer and compatible algorithm declarations; it is not a learner-restart override.

Retention and flow control use DexRL's `ReplayRules`, exposed as `replay_rules`
in the buffer/table APIs. `policy` and `policy_version` are reserved for the
trained control policy and its versions.
Sampling plugins inherit `dex_rl.core.replay_sampler.ReplaySampler`; `Requirements`
lives beside this ABC. Concrete samplers and the `SlotView` data schema stay in
`dex_rl.buffers`. Retention and flow contracts live in `core.retention` and
`core.flow_control`, with their concrete rules under `buffers`.
The shared composition check validates mode/consumer compatibility and boundary
declarations. For default/trailing draws, `ReplaySampler.window_starts` chooses
valid row positions on the payload device; neither host hardcodes a uniform row
draw. Logical sampling chooses complete eligible `(slot, start)` candidates.

DexRL standalone reads the same resolved `buffer.window_mode`. Both
repositories' companion changes are required. Canonical `TensorSpec.trailing_steps`, algorithm-specific
field declarations, return computation and `LogicalWindowIndex` belong in
DexRL. Its SlotBuffer implementation is `dex_rl/buffers/slot_buffer.py`.

This integration requires dex-rl's `LogicalStorage`, `LogicalWindowIndex` and
`PublicationIndex` APIs. Shared metadata layout IDs are 8 for default, 9 for
logical and 10 for trailing. Old clients are rejected because they do not share the current
publication and shard-membership layout; restart the owner and all attached readers/writers
together. Publication tracking must also match between owner and clients.

## Setup and attachment lifetimes

The learner discovers environment information before building networks and
calling `algo.tensor_specs(window_mode)`. Those declarations size shared storage.
Once storage exists, setup constructs `SharedSlotBuffer(storage, specs=..., ...)`
and calls `algo.bind_buffer(reader)`. The algorithm sees the core `Buffer`
contract, not the storage object. Composition checks finish before the learner
advertises readiness. The reader has no placeholder or deferred attachment phase.
Standalone callers can still pass a real `SlotBuffer` to an algorithm constructor;
that path uses the same declaration and binding methods.

`SharedGPUStorage` owns GPU allocation, IPC attachments, writes and client
lifetimes. `SharedSlotBuffer` owns learner reads over that storage. Both use
DexRL's `SlotTable` for claims, selection, accounting, priorities and reset;
table mutations update the logical index under the allocator lock. Hosts do not
send separate index notifications.

The allocator lock is a POSIX semaphore with no robust-holder recovery, so a
process that dies inside a critical section would otherwise hang every attached
writer and learner silently. Each process bounds its blocking acquire with
`NodeConfig.replay_buffer["metadata_lock_timeout_s"]` (default 30 s, three orders
of magnitude above the microsecond critical sections) and raises
`MetadataLockTimeout` past it. The slot table may be half-mutated by then, so
the error propagates instead of being retried.

The storage owner, learner view and writer clients have separate lifetimes.
Joining or replacing a writer does not recreate the learner or resize storage.
Writers must use the owner's schema, horizon and mode, and their environment
counts must fit its allocation blocks. The logical index already represents
1/2/4-block claims independently.

For a sequential detach, finish queued GPU writes, abandon the client's remaining
FILLING claims and close its IPC attachment. COMPLETE slots remain available to
learners. Reattach with a fresh client: its logical index allocates a new
incarnation, so a reused worker ID cannot connect two separate trajectories.
The GPU test repeats this cycle in one persistent subprocess while the owner and
a learner lease remain alive. This establishes the client lifecycle; a scheduler
API for arbitrary worker migration remains separate work. Concurrent replacement
of a still-writing client requires fencing its old writes before slot reuse.

Every learner rank owns its local CUDA shard. On shutdown, each owner signals
the shared clients and drains the global reader/writer connection counts before
closing its own allocation. Writers attach to all node shards and count once;
waiting only on rank 0 cannot protect another rank's allocation. Shutdown uses
no DDP barrier, so a healthy owner can drain clients even if a peer has failed.
The existing forced-cleanup path still closes after a drain timeout or error;
that fallback is not proof that all IPC clients detached safely.

Window gathers share one active read record in `SharedSlotBuffer`. It keeps
source leases until the payload device completes its copies because writers run
independently. Local DexRL `SlotBuffer` combines collection and reads on one
thread, so its default/trailing draws need no cross-process leases. Fresh
normalizer reads use the shared reader's lease lifetime without incrementing
training counters; only nominal horizon rows advance statistics. CPU locks and
metadata protect ownership, while payload copies and addresses run on GPU.

Python callers import `SharedGPUStorage` and `SharedSlotBuffer` from
`dex_scale.replay_buffers`; `GPUReplayBuffer` was removed.

### Observation-normalizer progress

Both hosts implement `Buffer.read_since(cursor, keys)`, returning a publication
cursor and private `[num_transitions, *field_shape]` tensors for new surviving
nominal rows. `SlotTable.complete()` stamps publications independently of claim
order. Claims, replay draws, foreign-shard payloads and duplicated trailing
context are excluded. The reader snapshots the cursor and leases its selected
slots under one lock, then gathers on GPU and releases after copy completion.
Already-leased COMPLETE slots may take an additional read lease. `rounds=True`
folds the shard's publications into whole writer rounds,
`[num_rounds * T, envs_per_rollout, *field_shape]` in time-major per-env order
(the exploration module's per-env statistics); a shard boundary inside a round
or a partly reclaimed round is refused under the lock, before any lease -- one
rank's refusal stops the node, whose other ranks wait in the update's
collectives, so the learner checks `slots_per_shard % envs_per_rollout == 0` at
boot for a run with an exploration module. Consecutive rounds may come from
different writers. The algorithm
advances its cursor after processing the data; publications evicted before the
read are skipped. Clear preserves the publication clock, but a cursor must not
be restored onto a new storage lifetime.

Window consumers allocate a CPU Torch `PublicationIndex`: one ordinal and one
journal entry per slot plus a clock, `16 * capacity_slots + 8` bytes (128 MiB at
8,388,608 slots). Whole-horizon consumers do not allocate it. The capacity-sized
journal keeps normal reads proportional to new publications, including rounds
larger than 64K slots. Only a reader more than one capacity of publications
behind requires recovery by scanning its slot range and ordering survivors.

CPU metadata measurements read 8,192 new publications in about 0.10 ms at 64K,
1M and 8.4M slots. Reading 131K new publications at 8.4M capacity took 0.38 ms
with the capacity-sized journal versus 3.00 ms with a 64K journal (23 CPU
threads), or 1.31 versus 14.60 ms with one thread. These exclude GPU gathers and
training, so they are not end-to-end FPS results. A lagged or newly attached
reader can still allocate a private gather of all unseen retained payloads;
the CPU journal does not bound that temporary GPU memory.
Rollout workers write through storage. DexRL learners bind `SharedSlotBuffer`,
and SFZ obtain raw whole-horizon data through its `acquire_horizons()`
context. Exiting the context settles the read, replacing separate wait/consume
calls on storage.

The [replay package map](../src/dex_scale/replay_buffers/README.md) lists the
implementation files and import migration. `SharedStorageConfig` describes
allocation geometry and IPC; `BufferConfig` describes resolved replay/read
settings. Both live in `replay_buffers/config.py`. `SharedGPUStorage.tensor_store`
is a `TensorStore`, whose physical fields use `StorageTensorSpec`. Algorithms
continue to declare `dex_rl.core.types.TensorSpec`, including `trailing_steps`;
the learner translates those declarations into the storage schema.
`SharedMetadata` and `SlotManager` retain their CPU shared-memory coordination.
The naming changes do not migrate NumPy metadata or alter the IPC layout.

## Rollout-filled tails

For feed-forward SAC/TD3, the algorithm derives tail lengths from `n_step`:
bootstrap actor/critic inputs get `n_step` rows; rewards and end flags get
`n_step - 1`. Required stored entropy fields follow the latter rule. Actions and
unused observations get none. Shared input keys are deduplicated; no component
slicing is inferred inside a packed vector.

The existing `fill_buffer` writes each normal step and the selected fields for
older pending slots. The rollout holds only pending claim identity and row
offsets. After all declared rows arrive, normal `mark_complete` flushes the
copies and publishes the slot. Reset/shutdown abandon unfinished handles.
There is no generic trailing queue class, second buffer, learner cache or
cross-slot read in this path.

If the next claim blocks under backpressure, its polling loop refreshes the
writer's current-generation FILLING slots at half `stale_timeout` intervals.
Only blocked trailing-mode claims do this work. A writer that stops polling or
writing can still be reclaimed. If reclamation or a buffer clear already
invalidated a pending tail, the rollout logs and drops that horizon, then
continues; publication and cleanup validate the saved claim sequence and
generation under the metadata lock so a replacement claim is not completed or
abandoned by the old writer.

Dex-scale maps canonical field names to its physical tensors, allocates
`H + trailing_steps` per field, and routes Torch copies over every touched shard.
Claims spanning shard boundaries split the source along the environment axis.
All P2P helpers/direct streams finish before publication or abandonment.
Generation/ownership checks reject claims already known to be reclaimed and
prevent stale publication or cleanup. They do not fence GPU writes from a
concurrently replaced client; stop or fence that client before reusing its
claims. Payloads stay on GPU. Rollout bookkeeping and process locks remain on
CPU. The slot table and metadata selection API use NumPy shared-memory views.
Logical index math uses Torch CPU views; default/trailing row selection,
payload copies and gathers use Torch on GPU.

Trailing mode requires retaining replay, feed-forward SAC/TD3, per-step fields
and enough capacity for intake plus pending/active horizons. It does not solve
recurrent history coverage. DDP SAC/TD3 permits eager execution and compile modes
`default` and `max-autotune-no-cudagraphs`; cudagraph-tree modes
`reduce-overhead` and `max-autotune` are refused. `algo_cfg.cuda_graph` separately
controls recorded gradient steps. Setting `compile_mode=null` disables forward
compilation, not CUDA-graph recording.
The `shadow_hand_sac_trailing_ddp.py` example disables forward compilation by
choice; distributed off-policy updates do not require all forward execution to
remain eager.

## Logical windows

The shared index resolves temporal fragments independently of physical slot
order. Dex-scale supplies shared-memory columns, locking and CUDA IPC gathering.
It atomically validates and leases all source slots, uploads packed addresses
asynchronously, and releases leases after completion events. Worker restarts,
abandoned claims and slot reuse break continuity. Missing context waits; targets
are never shortened at storage boundaries.

The logical path still has CPU index work and no batch-prefetch pipeline.
Recurrent snapshot alignment remains required, and per-slot bootstrap fields
are unsupported. Its shard limit is independent of trailing mode's support.

All modes share storage and the learner reader. Logical mode composes dex-rl's
index; trailing mode uses TensorSpec declarations in the rollout write path.
There are no per-mode buffer subclasses. Algorithms own bootstrap and return
assembly.

The owner derives `SharedStorageConfig.logical_block_slots` from the node's
`envs_per_rollout`. This is the allocation unit, not a required size for every
writer: `claim_slots` can request one, two or four such blocks. Claim sizes must
tile capacity, as in the existing allocator. Low-level owners specify the base
size explicitly; attached processes inherit it from shared metadata and reject
a conflicting value. The normal `NodeConfig` launcher still creates equally sized
workers; heterogeneous workers can use the host claim API without a new layout.

DexRL stores one descriptor per allocation block, with a distinct stream for
each writer incarnation and environment group. Logical retention selects
recycling groups by their claim age; the physical table applies the lease and
state checks. Joining workers receive new stream identities, while a new reader
reconstructs the existing rings without moving GPU data. A worker changing its
environment batch starts new streams rather than assuming environment identity.

Claims and publications append block IDs to a bounded shared journal. Readers
update the affected ring entries and predecessor candidates. Leases filter
draws without invalidating the structural cache. Metadata math uses Torch CPU
operations under the allocator lock, avoiding CUDA synchronization there. Heavy
contention can require a streaming scan of candidate starts with bounded memory.

Initialization, reset, journal overflow and new layouts cost O(allocation
blocks). Shared descriptors use 56 bytes per block plus the journal; at
8,388,608 slots and 4,096 environments per block, shared logical storage is
about 144 KiB. Reader arrays, Python ring entries and two candidate caches scale
with block count too. Custom sampling plugins retain their full-metadata API
and may cost O(eligible starts) per draw. Measure end-to-end FPS and writer
contention separately from metadata preparation.

### Earlier measured comparison

An earlier implementation comparison against dex-scale `d5647d5` / DexRL
`a816a5dc` on an RTX A6000 measured 14.0 → 5.2 ms for logical readiness, draw, gather and
release: about 128k → 346k replay windows/s. The pool held 2,097,152 slots with
H=6, span=5, stride=2, batch=1,787, 128 observation values and 24 action values.
This was the median of 50 cycles after ten warm-up draws, with 23 Torch CPU
threads. GPU allocation stayed at 8,406 MiB resident / 8,416.7 MiB peak. The
matched default path measured 6.02 versus 5.93 ms. These measurements exclude
simulation and gradient updates and do not establish training FPS or the
performance of later architecture changes.

The existing `test_slot_host_fuzz.py::_race` harness also ran three five-second
trials per version: three concurrent writers, 32 slots, four slots per claim,
H=4, span=6 and recency-biased sampling. Median writer throughput rose from
1,861 to 3,604 transitions/s; p95 claim latency fell from 14.2 to 2.4 ms.
Reader throughput rose from 87 to 457 batches/s. Refused polls increased
from 307 to 1,132/s as lock turnover and reader throughput increased; poll
count alone is not a stall-time metric. All trials checked that leased payloads
were unchanged and temporal windows stayed contiguous. These are synthetic
contention measurements on a shared host, not simulator FPS.

## Flow-control intake

ReplayRatio bounds steady-state reads/writes only after startup is possible.
At binding, the host checks its guaranteed seed (`ceil(target) * round_slots`)
against the slots needed for all learners to start: `learner_batch_slots` for
whole-horizon consumers or `min_complete_slots` for window consumers. This
includes trailing publication delay, logical contiguous context and
locality-first shard filling.
An incompatible intake raises before collection; use `NoFlowControl` or lower
the intake/context requirement. The shard check is conservative because slot
allocation does not promise an even distribution of initial claims.

For whole-horizon consumers, the host also calls DexRL's `validate_refill` with
that geometry. When retention retires slots at consume, it conservatively
requires `tolerance_rounds * round_slots >= target * required_slots`. Otherwise,
writers claiming smaller blocks can be gated after retirement before a new
batch exists. With 4096 slots per round, an 8192-slot batch and `KeepKUses(2)`,
target 2 needs tolerance of at least 4. Tolerance 2 now raises at bind with the
required value. ReplayRatio also rejects targets above a retention's declared
read limit (`KeepKUses(k)` allows at most `k`). The configured pacing gates and
GPU path are unchanged; larger tolerance is an explicit configuration choice.
Arbitrary sampler gates and expiry policies still require their own progress
guarantees.

The standalone DexRL host runs collection and learning serially and refuses
gated flow/sampling plugins entirely. Its API and plugin schema are shared, but
its scheduling capabilities differ from this concurrent host.

## Examples and validation

Run examples sequentially with matching horizon, capacity, batch and gradient
settings when comparing layouts. Each mode changes the eligible sample
population, so same-seed batches/rewards need not match.

Ant and Shadow Hand FF each provide SAC and TD3 pairs: `<task>_<algo>.py`,
`<task>_<algo>_trailing.py`. The DexRL YAML's default mode is `logical`, so the base configs already run logical windows; variants derive from
the default and change only the experiment name and
`task_args["buffer.window_mode"]`. The separate
`shadow_hand_sac_trailing_ddp.py` example also changes learner topology, so it
is not a mode-only comparison. Standalone variants live in DexRL's `configs/`
and are selected with `--config_path`; its replay-windows doc lists them.

Logical mode can gather across horizons; trailing mode exposes all nominal rows
of a completed slot by collecting the declared future rows. For horizon `H` and
`n_step=N`, a bootstrap observation field stores `H + N` rows, a multiplier of
`1 + N/H`. Per-step transition fields (`reward`, `terminated`, `truncated`, and
`log_prob`/`final_<obs>` when enabled) store `H + N - 1` rows. Other fields keep
their declared lengths; the entire payload is not multiplied. Read `H` and `N`
from the resolved task YAML: the tuned SAC recipes now use shorter horizons than
the earlier measurements. These
mode-only variants preserve horizon and gradient steps, but their reward
performance has not been established by the historical replay checks.

Before running these examples, set `WandbConfig.entity` in the chosen experiment
config to your W&B username or team. Alternatively, append
`--set wandb.entity=YOUR_ENTITY` to each launch command, replacing `YOUR_ENTITY`,
or append `--set wandb=null` to disable logging. The shipped placeholder is refused.

```bash
dex_scale launch experiments/configs/ant_sac.py --servers localhost:9000
dex_scale launch experiments/configs/ant_sac_trailing.py --servers localhost:9000
dex_scale launch experiments/configs/shadow_hand_sac.py --servers localhost:9000
dex_scale launch experiments/configs/shadow_hand_sac_trailing.py --servers localhost:9000
dex_scale launch experiments/configs/shadow_hand_sac_trailing_ddp.py --servers localhost:9000

python -m pytest tests -m replay_buffer -q -o addopts=''
```

## Interactive model

Open [the data-plane visualizer](../tools/dex_scale_data_viz/index.html) locally.
It shows the YAML `buffer.window_mode` and dex-scale override path, derives
window lengths from `n_step` and recurrent settings, and separates loss rows
from fetched context. Logical mode displays stream rings referencing physical
blocks and claim sequences. Trailing mode shows selective field lengths and
delayed publication. Worker controls model joins, drops and restarts with one,
two or four blocks. Writer claims are contiguous ranges; learner copy-out draws
can gather noncontiguous blocks. Logical copy-out reclamation waits on the oldest
resident group when it is leased or FILLING. Its timings are illustrative; it
does not predict GPU FPS. See [config mapping and model limits](../tools/dex_scale_data_viz/README.md)
for the distinction between replay sampling, minibatch planning and publication-
based normalization, and the runtime parity tests.

The model's laws run with `node tools/dex_scale_data_viz/test.cjs`. Production
join/death/restart coverage lives in `tests/test_logical_worker_lifecycle.py`:
spawned processes attach to shared metadata, a worker is killed with an
unfinished claim, a reader keeps its leases, and surviving/restarted streams
continue through physical-slot recycling. These are allocator/process tests;
they do not hot-restart Isaac Sim during a training run.

## Polling intervals

These settings control separate waits. All intervals are in seconds.

| Setting | Default | Controls |
| --- | --- | --- |
| `NodeConfig.replay_buffer["learner_batch_poll_interval_s"]` | `0.1` | Each learner rank retries whole-horizon batch selection on its own shard when no batch is available. |
| Worker `--polling_interval` | `1.0` | Queued-script discovery scans in an idle persistent worker. |
| `dex_scale wait_ready --poll_interval` | `5.0` | Client checks that server worker pools have booted. |

For a short-horizon workload, set the learner wait in the experiment's existing
`NodeConfig.replay_buffer` dictionary:

```python
replay_buffer=dict(
    capacity_slots=192,
    learner_read="zero_copy",
    learner_batch_poll_interval_s=0.001,
)
```

The learner interval must be finite and strictly positive. It applies to both
zero-copy and copy-out whole-horizon reads, including DAgger and PPO, on every
learner rank of that node. Window draws keep their separate existing 1 ms wait.
It changes neither writer claim polling nor synchronization, leases, batch size,
or replay rules. The 100 ms default limits CPU wake-ups and metadata-lock
contention with colocated simulation. A smaller interval can improve horizon-1
latency but should be measured for the actual rollout/learner topology;
tighter polling has regressed throughput on other workloads.


### Collector reward normalization

DexRL off-policy learners support `algo_cfg.normalization.reward` with
`enabled: true, mode: return_std, g_max: 10.0` (or `mode: reward_std` without
`g_max`). The algorithm's `gamma` determines the return filter. No new transport
knob is needed. PPO and DAgger do not gain running reward normalization here.

Each collector updates its own per-environment discounted returns on every step,
including the terminal reward before resetting that environment's accumulator.
It publishes cumulative count, mean, M2 and maximum absolute return before its
horizon becomes drawable. Replay eviction, resampling, shard splits and learner
batch size cannot lose or duplicate these contributions. Stored rewards remain
raw. The learner owns and checkpoints the authoritative merged distribution and
applies normalization when training.

Each node's local learner rank zero contributes that node's collector snapshots;
all learner ranks participate in the global merge, including ranks with no local
contribution. Two collectors can therefore feed three learners without assigning
return streams to training shards. The channel uses the existing node-local
collector/learner deployment: colocated and separate GPUs work identically, and
DDP combines node populations. It does not add transport for collector-only hosts
with no local learner. Tasks share one sample-weighted distribution; this is not
per-task normalization or an equal-weight average of task variances. Collector
and learner mode/gamma declarations must agree.

Snapshots live under `<logdir>/<run_name>/collector_reward_statistics/`, scoped by
host and buffer name. Atomic replacement keeps one small file per collector
incarnation, not per horizon; retired collectors' snapshots remain part of the
experiment population. Use a local artifact filesystem for this path. The active
collector's return accumulators survive learner detach/reattach. On same-session
checkpoint resume, the learner combines the saved baseline with cumulative
snapshots rather than recounting them. Preserve the snapshot directory when
restarting that experiment. A checkpoint loaded into a new experiment uses its
complete saved statistics as the baseline for new collection. Fresh-starting a
learner in the same experiment retains that experiment's statistics history.

This is graceful-restart continuity, not recovery of unpublished steps after a
collector crash or durable simulator state after a node failure. Snapshot writes
are atomic but not fsynced. Abrupt termination can lose the partial unpublished
horizon. Reusing a run name for an unrelated job also reuses its statistics:
use a new run name for a new population.

Costs apply only to running reward modes: per-step collector reductions, one
four-value CPU transfer and atomic file publication per horizon, node-local file
reads and a four-value-per-rank collective per learner update. Collective validity
checking synchronizes with the learner device. Scalar/disabled rewards have no
new channel or collective. End-to-end GPU throughput still needs measurement.

Observation normalization remains learner-side over surviving fresh publication
rows. RND's intrinsic return statistics also retain their existing learner-side
whole-round path. Neither has this collector-stream continuity guarantee; they
are separate follow-up work, not silently migrated by enabling reward statistics.
