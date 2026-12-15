# Data-plane visualizer

Open [index.html](index.html) in a browser. This is a discrete-tick schematic of
collection, replay and reads on one node. It helps explain configuration and
ownership; it does not run DexRL, predict GPU FPS, or export a runnable config.

## Controls and their config owners

| Control | Runtime setting or meaning |
| --- | --- |
| `window_mode` | dex-rl YAML `buffer.window_mode`: `default`, `logical`, `trailing`; dex-scale overrides through `task_args["buffer.window_mode"]`. |
| Environment count | `NodeConfig.envs_per_rollout`, the base writer allocation size. |
| Rollout/learner GPU counts | Lengths of `NodeConfig.rollout_gpus` / `NodeConfig.learner_gpus`; real configs contain device lists. The model uses synthetic local shard preferences. |
| `capacity_slots`, `learner_read`, `claim_locality`, `stale_timeout_s` | `NodeConfig.replay_buffer` storage settings. Timeout seconds are modeled as ticks here; `claim_locality` acts on the synthetic writer-to-shard colocation (worker *i* prefers shard *i* mod learner count). |
| `learner_batch_slots` | A `NodeConfig` field for whole-horizon reads, per learner rank. |
| Consumer | Derived from the algorithm, not a replay config key. This page models PPO horizons and SAC/TD3 windows. |
| `policy_surrogate` | `algo_cfg.policy_surrogate`: `ppo`, `ppo_with_target`, `decoupled`. It affects PPO/replay composition; surrogate losses and target updates are not simulated. |
| Sampling, retention, flow control | `algo_cfg.replay.sampling`, `.retention`, `.flow_control`; displayed constructor arguments use the current plugin names. |
| `min_complete_slots` | `algo_cfg.replay.min_complete_slots`, local learner-shard intake for window consumers. |
| `rollout_horizon` | Nominal timesteps in one slot. |
| `n_step`, `batch_size` | `algo_cfg.n_step` and `.batch_size`; the latter counts feed-forward anchors or recurrent sequence windows per draw. |
| Recurrent settings | `algo_cfg.recurrent.seq_length`, `.burn_in`, `.stride`, `.state_init`; actor state initialization is explicit. The page uses `critic_state_init: zero`. |
| Worker width | A scenario with a worker collecting 1, 2 or 4 base allocation blocks per claim. Width must tile capacity. It is not a `worker_blocks` runtime config knob. |
| Fill/update/copy ticks, seed, playback speed | Model-only timing and deterministic replay controls. One simulated window update contains one draw; this does not model `gradient_steps` or optimizer timing. |

Example timings are illustrative. Named current-config examples use their stated
topology and replay settings; historical/synthetic examples are labeled separately.
Even a matching example omits policy sharing, transport and algorithm settings.

## Allocation and reads

One writer claim reserves an aligned **contiguous** range, represented by the
runtime's `(start, count)` handle. Successive claims can land at different physical
addresses. A worker with a four-block claim cannot combine two separate two-block
holes into one claim in the current host.

Learner selection is independent of that allocation rule. **Copy-out supports
noncontiguous source blocks** and gathers them into private tensors. The model
leases those sources through copy completion. Whole-horizon `zero_copy` retains
the source lease through training; window draws gather privately in either read
mode. Read mode also affects retention's choice of what can be recycled.

- `default` draws windows inside nominal slot rows; missing boundary context
  excludes otherwise useful anchors.
- `trailing` keeps a slot FILLING until its declared future rows have been
  written. Actor/critic bootstrap keys get `n_step` extra rows; reward and done
  fields get `n_step - 1`. Shared observation keys are stored once. Pending tails
  remain alive while a writer waits. Recurrent trailing windows are unsupported.
- `logical` follows worker-incarnation/environment-group references across
  physical slots. Missing fragments break continuity. All participating source
  blocks are leased together. Logical copy-out retention waits for the oldest
  resident group when that group is FILLING or leased; it does not skip to a newer
  group to avoid the wait. The current host supports one logical learner shard
  per node.

The ring panel displays references and claim identities, not duplicate payloads.
Dropping a worker models death and eventual stale-fill cleanup. Restarting uses
a new incarnation; old COMPLETE data remains resident until retention removes it.
This does not exercise actual CUDA IPC detach/reattach or fence a still-running
old process. Sampling eligibility does not guarantee selection before eviction.

## Sampling versus minibatch planning

Replay samplers choose resident data through `dex_rl.core.replay_sampler.ReplaySampler`.
`algo_cfg.planner` separately orders samples within an acquired PPO/DAgger batch:
`EpochPermutation` (default, `shuffle_data`) or
`VersionStratifiedBatchSampler` (`shuffle`), or
`SapgMinibatchPlanner` (SAPG-conditioned minibatches). The visualizer lists this boundary
but does not simulate minibatch order. Off-policy algorithms do not expose a
planner knob. Priorities stay at their initial values unless the model caller
changes them; there are no simulated losses or automatic priority decay.

Off-policy observation statistics use `Buffer.read_since` publication progress,
not claims or replay counts. Trailing context is excluded. The visualizer does
not compute normalizer values. See the runtime's
[publication contract](../../docs/replay_windows.md#observation-normalizer-progress).

## What the picture approximates

The model aggregates environments into allocation/minibatch blocks. Uniform
per-environment draws and exact priority distributions within those blocks are
not represented. Highlighted windows and loss heat are a bounded display sample.
`Perf/*` values are schematic counters: replay ratio includes fetched context and
unfinished/abandoned claims; it is not unique gradient coverage. Pool fill uses
the least-filled learner shard. Idle/backlog summaries average simulated ticks.

Multiple learner shards use one lockstep simulated learner; independent rank
scheduling, DDP, CPU locks, GPU kernels, P2P queues, policy synchronization,
normalization, episode resets/masks, learner replacement and operating-system
contention are not executed. Logical references use a JavaScript map rather than
the runtime's incremental shared index. Neither memory costs nor timing of that
map predict the runtime implementation.

## Verification

```bash
node tools/dex_scale_data_viz/test.cjs
node tools/dex_scale_data_viz/window_modes.test.cjs
pytest tests/test_dex_scale_data_viz_names.py -q -m 'not slow'
```

The Python tests compare names, declarations, parameter validation and selected
composition cases against the live DexRL/DexScale classes. Node tests cover
allocation, retention, flow control, window geometry and worker lifecycle,
including noncontiguous copy-out reads. These checks cover selected contracts;
they do not make the JavaScript model an executable replacement for the runtime.
