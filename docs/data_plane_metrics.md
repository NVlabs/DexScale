# Data-plane metrics (`Perf/*`)

The learner logs these to W&B every update. They describe the **data plane** —
how the replay pool is filling, how stale the data the learner trains on is, and
where the update's wall-clock goes — not the learning itself (reward/loss).

They are emitted from **two** learner loops that share most keys:

- **whole-round** (`run`, PPO/DAgger): the learner consumes whole
  rounds via `acquire()`.
- **per-draw / window** (`_run_per_draw`, SAC/TD3): the learner draws
  `batch_size` transitions per gradient step from a retained pool.

A run uses one loop, so only one set is populated. Path-specific keys are noted
below. Version gaps are clamped to zero and need a valid published-policy
reference; the clamp does not prove that every producer used an older version.
These counters measure storage activity, not unique samples receiving gradients.

## Throughput

| Metric | Formula | Meaning |
| --- | --- | --- |
| `Perf/learner_fps` | transitions acquired/drawn per s | Read throughput, including repeated draws. This is not simulator FPS or a unique gradient-row count. |
| `Perf/fresh_transitions_per_s` | Δ`inserted_transitions` / Δt | Nominal transitions reserved by successful writer claims, before publication. Pending tails and abandoned fills are included in the claim count. |
| `Perf/replayed_transitions_per_s` | max(Δ`trained` − Δ`inserted`, 0) / Δt | Excess draw rate over claim rate. An aggregate estimate, not an exact count of repeated transitions. |

The fresh/excess rates use an elapsed counter interval restarted when it reaches
30 seconds; startup uses the shorter interval available. `inserted` and `trained`
reset when the owner clears its accounting. Training counts advance monotonically;
intake can decrease when abandoned claims return their reserved transitions.
Fresh/excess rates and replay ratios sum each node's shared counters once across
the job, rather than once per local learner. Fixed-topology whole-round read
throughput counts each acquired batch across all learner ranks; window throughput
uses the summed draw counters. Fixed-cohort accounting shares the existing
episode-metrics reduction and host readback (NCCL for GPU learners). Integer
limbs preserve exact counter increments in the float32 metric payload. The
post-read barrier remains separate, after leases are released; accounting adds
no collective or device-to-host synchronization. Elastic jobs additionally
preserve final counters from retired allocations; changing membership never
rescales earlier work. Capacity and occupancy count active shards only.
See [elastic learners](elastic_learners.md).

For action chunks, a storage transition is one policy decision. The rates above
stay in decision rows per second. In the whole-round loop, `Perf/env_steps`
counts acquired decision rows multiplied by the action chunk size, including
physical controls used for reset padding. Under retaining storage, reacquired
rows are counted again; this is not a unique simulator-step counter. The
rollout console's `env-steps/s` uses the physical control horizon and excludes
the slot-claim wait. SAC/TD3 retain single-action storage and accounting.
The per-draw loop reports inserted decision rows; its supported SAC/TD3 policies
are single-action, so these are also physical controls.

## Environment diagnostics

For multi-action policies, the dex-rl adapter reports ordinary per-environment
diagnostics as sums divided by valid control contribution counts, rather than the last control in a chunk
or an equally weighted mean of chunk means. Terminal controls contribute;
later reset-padding controls do not. Sums and counts use floating point storage,
including when the environment reports integer or Boolean values. Episode
metrics retain their declared episode-count denominators.

Global scalars remain supported, including zero-dimensional and singleton
tensors. They include every control step because an environment-wide reduction
cannot be decomposed to remove reset padding. Each worker contributes one scalar
sample per reported physical control, regardless of its environment count or
how many environments are padding. Scalars are averaged over those reported
controls; per-environment fields use valid environment/control contributions.
An explicit environment vector
uses reset masking, including a length-one vector when there is one environment.
Use zero-dimensional tensors or Python scalars for global metrics in that case.
Ordinary info keys retain the host's historical `Info/` prefix, including
sectioned keys: `log/Episode_Reward/x` reports as `Info/log/Episode_Reward/x`.
Task reports use `Info/<configured task name>/` followed by the original key;
unnamed slots retain `Info/task_<index>/`. Storage columns remain task-indexed.
See [task metric names](task_metrics_reporting.md#current-task-metric-names).
Episode ratios keep their explicitly declared report names.
For multi-action policies these ordinary info fields are scalar reporting aggregates;
they are not per-slot payloads for algorithm training. Single-action policies retain
per-environment vector storage and scalar presence counts uploaded once per horizon,
using their existing reduction and precision.

## Concurrent reporting limits

Slot status, claim counters and lease changes are serialized under the shared
CPU lock. Scalar episode/reporting aggregates use GPU tensors: writer adds and
learner clones/resets can be enqueued on different process streams. The CPU
lock alone does not wait for those GPU operations. Writers finish aggregate adds
before publishing their contribution count; readers finish copy/reset before
unlocking. Pending stream work is drained before lock acquisition. These fences
run per horizon/report, not per environment step. Slot payload publication and read leases
have their own CUDA completion discipline and are a separate contract.

## Replay & staleness

| Metric | Formula | Meaning |
| --- | --- | --- |
| `Perf/replay_ratio` | `trained_transitions / inserted_transitions` | Accounted draws per claimed nominal transition. Pending or abandoned claims, fetched context and eviction mean this is not an exact number of gradient uses per unique transition. |
| `Perf/policy_version` | `ref_version` | The current (frozen/published) policy version the learner is training. |
| `Perf/frozen_publish_skips` | cumulative count | Frozen mode only: `publish` calls that published nothing — `best_effort` found a reader active, or a `blocking` publish gave up after `NodeConfig.frozen_publish_drain_s`. |
| `Perf/version_gap_max` | `max(max(ref_version − v, 0))` | Whole-round: versions of the acquired batch. Per-draw: anchor versions from the last draw in the update, not every gradient step or every context fragment. Units are published-policy versions. |
| `Perf/version_gap_mean` | `mean(max(ref_version − v, 0))` | Mean version gap over the same batch or last-draw anchor record as `version_gap_max`. |
| `Perf/resident_gap_max` | `max(ref_version − oldest_resident_version, 0)` | Age of the oldest COMPLETE data in the reporting pool, read or unread. Some resident data may be leased, excluded by the sampler or lack a complete logical window. |

The `version_gap_*` vs `resident_gap_max` distinction is the subtle one:
**drawn** (this batch) vs **resident** (the whole pool's oldest).

## Pool occupancy

| Metric | Formula | Meaning | Loop |
| --- | --- | --- | --- |
| `Perf/pool_fill` | `complete_slots / min_complete_slots` | Per-shard occupancy relative to intake. `1.0` reaches the slot-count threshold; logical context and flow gates can still prevent a draw. | per-draw |
| `Perf/writers_filling_fraction` | `filling_slots / round_slots` | FILLING slots relative to configured round volume, normally `envs_per_rollout × rollout worker count`. It can exceed one, especially while trailing context delays publication. | both |
| `Perf/backlog_batches` | `min(complete_by_shard) / expected_slots` | Producer-ahead: how many full learner batches are already staged and waiting. | whole-round |
| `Perf/batch_times_trained_mean` | `mean(slot_times_trained)` | Reads each acquired slot had before this acquisition; zero means fresh to training accounting. | whole-round |
| `Perf/learner_idle_ratio` | wait / iteration wall-clock | Fraction of the update spent *waiting for the pool* (rollout-bound if high; overlap is healthy when low). Numerator is the rollout wait (whole-round) or the pool wait (per-draw). | both |
| `Perf/replay_capacity_slots` | sum of active shard capacities | Elastic jobs: one fixed-capacity allocation per admitted learner. | both |
| `Perf/replay_shards` | active shard count | Elastic jobs: increases after admission and decreases after departing-owner drain. | both |

## Per-phase timing (debug only)

Gated behind `DEX_SCALE_DEBUG=1`, off the default W&B Perf tab: `Perf/t_*_ms`
(`t_rollout_wait_ms`, `t_algo_update_ms`, `t_policy_save_ms`, `t_post_ms`,
`t_consume_ms` for whole-round; `t_pool_wait_ms`, `t_algo_update_ms`,
`t_iteration_ms` for per-draw). Millisecond breakdown of one update's phases.
The legacy `t_consume_ms` name currently measures the final post-metrics interval,
including the distributed barrier; buffer consumption already happened when
the acquisition context exited. It is not an isolated lease-release timer.

## Interpreting a run

Read these together with mode, flow settings, simulator FPS and learner update
time. A filled pool does not prove complete logical context or sample coverage.
`NoFlowControl` has no target replay ratio; a high read rate can reflect repeated
training on old data.
