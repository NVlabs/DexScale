# Troubleshooting

Start with the failing process and its error, then check configuration and
readiness. Keep the exact run name, server list and resolved configurations with
any report.

## Collect the useful evidence

```bash
dex_scale status --servers localhost:9000
dex_scale pool status localhost:9000
dex_scale server errors localhost:9000
dex_scale logs ant_quickstart --servers localhost:9000 --stderr --tail 100
dex_scale learner status ant_quickstart --servers localhost:9000 --json
```

Replace the server and run name. `server state HOST:PORT` provides a fuller JSON
snapshot. Worker startup logs are in the terminal or workflow that started
`serve`; learner logs belong to the experiment's subprocess.

## Server or worker startup

| Symptom | Check | Next action |
| --- | --- | --- |
| Connection refused | Server process and HTTP port; OSMO tunnel status | Start or reconnect the intended server, then query `status` |
| Workers remain unready | Worker stderr, selected interpreter, driver/runtime and assets | Resolve the startup error; use `wait_ready` for normal warmup |
| Native reuse API missing | Isaac Lab source and patch manifest | Install the matching patch/runtime and restart the pool |
| CUDA unavailable | `nvidia-smi`, Torch CUDA availability and active Python | Use the compatible GPU runtime before starting `serve` |
| GPU validation fails | Config device IDs and the pool's discovered slots | Correct the entire `NodeConfig` layout, including capacity/batch geometry |

Increasing `--boot_timeout` only extends the launcher's wait for workers. The
experiment's `startup_timeout` governs environment discovery and learner/rollout
readiness. Neither repairs a failed simulator import or missing asset.

## Imports and task registration

If a learner cannot import a dependency that a worker can, inspect both path
sets: the server and persistent workers are separate Python processes.
[Dependency setup](../tutorials/04_dextrah_local_training.md) and
[path management](../PATH_MANAGEMENT.md) describe both sides.

A "No dex-rl entry point" error can mean the Gym task exists but does not
register the selected algorithm's YAML. Check the task registration and
`algorithm`/distillation modality, not only the environment ID.

An import failure for `dex_rl.buffers.compose` helpers usually means the installed
DexRL lacks an API this host expects. Align companion revisions before retrying.
The rollout and learner also exchange loaded-build fingerprints and refuse a
mismatch. Persistent processes need a coordinated reload or restart after code
changes; a fresh on-disk checkout does not replace loaded classes.

## Replay startup and stalls

| Symptom | Likely configuration to inspect |
| --- | --- |
| `window_mode` rejected in `NodeConfig` | Move it to `task_args["buffer.window_mode"]` |
| Window consumer rejects `learner_batch_slots` | Omit it; set per-shard `algo_cfg.replay.min_complete_slots` |
| Logical mode rejects multiple shards | Use one learner GPU per node or a supported trailing/default layout |
| Batch exceeds shard capacity | Increase per-node capacity or reduce the per-rank batch |
| Flow-control startup refused | Check intake, context delay, seed coverage and slack together |
| Pool is full but draws do not proceed | Check context eligibility, shard placement, retention and gates |
| Writers block with free space on another shard | Check `claim_locality`; `require` can intentionally wait for a local claim |

`Perf/learner_idle_ratio` measures buffer waiting. `Perf/pool_fill` is relative
to intake and does not prove that logical context is complete. `Perf/learner_fps`
counts reads, including repeated draws. Use [the metrics reference](../data_plane_metrics.md)
and [replay composition rules](../replay_buffer.md) together.

A P2P queue timeout means a payload write failed; the rollout abandons its claim
instead of publishing incomplete data. Check the copy-process status and queue
pressure before adjusting `p2p_queue_size` or `p2p_backpressure_timeout`.

`MetadataLockTimeout` means the shared metadata lock could not be acquired within
its bound, possibly because a holder died mid-mutation. Treat the allocation as
failed; increasing the timeout is not recovery of a partially mutated table.
Preserve the logs and shut down the affected experiment before a fresh launch.

## Cameras and stage reuse

An RTX request on a worker without camera capability requires restarting the
worker with `serve --enable_cameras`. `launch --enable_cameras` takes a renderer
name; `serve --enable_cameras` takes no value. Use the
[physics/camera guide](physics-cameras.md) for worker slot maps and precedence.

Reuse is allowed only when the resolved environment build is compatible.
Changed environment count, device, observation groups, task overrides or
physics/render selections can force fresh construction. Generated terrain needs
an explicit unchanged seed. Failed construction taints the retained context.
See [native support limits](../learner_lifecycle_design.md#environment-support-and-limitations).

Idle GPU memory is expected in persistent workers: simulation-owned physics and
renderer allocations remain resident. Ending an experiment and stopping the
worker pool have different memory effects. Do not resize borrowed tensor storage
or run recursive cleanup against a retained simulation.

## Distributed rendezvous or restart

Check that the server list and `per_node` list describe the same node cohort,
that local learner counts are compatible and that the master endpoint is
reachable from each node. OSMO tunnels used by your CLI are not a replacement
for node-to-node network reachability.

For learner controls, supply every server and inspect the operation ID after a
transport failure. Checkpoint and overlay paths must exist on every learner
node. A failed client drain does not become successful because the owner was
killed. See [learner recovery](learner-lifecycle.md#recover-a-control-operation).

## Stop the smallest affected scope

Use `dex_scale stop NAME --servers ...` to finish an experiment and release its
rollouts. Use `learner stop` only when deliberately preserving loaded rollouts
for replacement. Stop the worker pool when replacing its runtime or releasing
its retained simulator allocations.

For orphaned processes on a machine you administer, inspect
`dex_scale clean --dry_run` before using process cleanup. It is a machine-level
tool, so it can affect work beyond the failing experiment.
