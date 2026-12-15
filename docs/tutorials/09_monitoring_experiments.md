# Monitoring experiments

Follow one run from server discovery through learner progress to a saved
checkpoint. The outcome is a small evidence trail: the exact run name, assigned
workers, learner logs and completion state.

**Prerequisites:** complete [your first Ant run](../getting-started/first-run.md), keep
its DexScaleServer address, and run these commands from an installed DexScale control
environment. Examples use `localhost:9000` and the `ant_quickstart` experiment;
substitute your address and name. Monitoring needs no simulator on the client.

## Quick Reference

```bash
dex_scale status --servers localhost:9000
RUN_NAME='ant_quickstart_ACTUAL_TIMESTAMP'
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
dex_scale server scripts localhost:9000
dex_scale server errors localhost:9000
```

Replace `RUN_NAME` with the timestamped name from the launch output or status.
Use this variable for the remaining commands.

## Cluster Status

Start with the experiment configuration when it is available:

```bash
dex_scale status experiments/configs/ant_quickstart.py \
    --servers localhost:9000
```

Find the experiment's `Job` and timestamped `Run`. Record the full run name when
several runs share an experiment name. A GPU claim can appear before the
orchestrator has published its state; a starting job is not yet a ready learner.
A short quickstart may already have exited by the time you inspect it.

| Evidence | What to check |
| --- | --- |
| Server reachability | The intended server responds; an unreachable server does not prove its job stopped |
| Worker readiness | Workers have finished startup and the expected GPU slots exist |
| GPU claims | The job owns the GPUs in its `NodeConfig` layout |
| Rollout assignments | Tasks and environment counts match the launched configuration |
| Run name | Use this exact identifier to disambiguate logs and lifecycle operations |

### With Config Match Indicators

Passing a config lets status compare reported dependency branches with its
`deps`. The comparison matches repository basenames and branch names; it does
not compare commits, dirty files or loaded Python objects. Inspect the reported
commit separately. See [dependency updates](14_hot_reload_deps.md) for the
persistent-process boundary.

For the underlying structured state:

```bash
dex_scale server state localhost:9000
```

## Training Logs

```bash
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 200
dex_scale logs "$RUN_NAME" --servers localhost:9000 --stderr
```

The default view includes the selected script's stdout, up to 20 lines of
filtered stderr and reported rollout errors. `--tail` controls the requested
stream; it does not enlarge that appended stderr tail. `--stderr` selects only
the script's stderr stream. Appended rollout errors are filtered to the selected
run. Optional `--workers` output reads shared worker-slot logs and can include
other jobs, so match those lines to the run before attributing them. Warnings on
stderr alone are not a failed run; inspect the exception, exit status and
progress together.

Look for environment discovery, learner readiness, advancing updates and
checkpoint saves. Compare these with the configured positive update budget.
A running process, increasing throughput or a saved recovery checkpoint alone
does not establish successful completion.

### Multiple Concurrent Jobs

Logs belong to a server script. Copy its name from `server scripts`, including
the `_rankN` suffix for a multi-node orchestrator, and inspect it with
`dex_scale server scripts localhost:9000 SCRIPT_NAME`. A timestamped run name,
an experiment name and a rank-specific script name are different identifiers.
The `script.running` and `script.return_code` fields in that detail response
identify process exit.

`dex_scale logs` prefers an exact run or script name. An experiment name (or its
config `.py`) selects its newest active run, or its newest completed run when
none is active; names such as `ant` never match `ant_sac`. A full run name includes
all of its `_rankN` scripts. Custom CI names use live learner identity; after
those controls disappear, address historical CI logs by their exact run name.
Missing logs or an unreachable server return nonzero. For direct HTTP access:

```bash
curl --silent --show-error \
    'http://localhost:9000/scripts/ACTUAL_SCRIPT_NAME/logs?tail=200&stream=stdout'
```

Replace `ACTUAL_SCRIPT_NAME` with the registered name. Check the JSON response's
`status`, `script` and `lines`; an HTTP response alone does not establish that
the file was found. Use `stream=stderr` for the other stream. This endpoint does
not append other jobs' errors. Server-script logs live under `logs/scripts/`;
experiment artifacts normally live under `logs/experiments/`. These paths are
on the server, not automatically on the client.

`stop` uses the same exact identity rules, but refuses an experiment name with
multiple active runs. It confirms cleanup on reachable servers and reports an
incomplete stop if another server is unreachable; a failed query never proves
that peer stopped. Use an exact run name to disambiguate before retrying.

## Diagnosing Failures

### Common Error Patterns

| Symptom | Next evidence to inspect |
| --- | --- |
| Task or algorithm YAML cannot be resolved | Task registration, `rollout_setup_scripts`, and the task's DexRL configuration entry point |
| Learner waits for replay | Rollout errors, worker heartbeats, collection progress, replay geometry and flow-control intake; a wait does not uniquely identify failed rollouts |
| Missing package | The interpreter and import paths on both learner and rollout processes; compare with the [installation guide](../getting-started/installation.md) |
| CUDA out of memory | Which process failed, its simulator size, replay allocation and learner batch; revise the owning setting and revalidate geometry |
| Invalid CUDA device ordinal | The GPU visibility and `NodeConfig` learner/rollout device lists on that server |
| GPUs already claimed | The owning run in server state; select available GPUs or deliberately stop the owner |
| Updates stop advancing | Learner and rollout logs on every participating node, followed by [data-plane metrics](../data_plane_metrics.md) |

### Inspecting Orchestrator State

On the server, inspect the `orchestrator.json` in the exact run directory you
recorded. It contains rollout assignments and reported errors. Avoid combining
several timestamped files into one JSON document. Use `server state` when you do
not have filesystem access.

## Check completion and preserve evidence

When the DexScale DexRL training loop exits normally after exhausting a positive
iteration budget, rank zero writes `nn/final_checkpoint.txt` in that run's
directory. Interrupted, failed or early-stopped runs may save a recovery
checkpoint without this marker. The marker is written before the remaining
shutdown work, so verify the script exit status and released GPU claims as well.
Check the checkpoint named by the marker and its sibling
`configs/dex_rl_exp.yaml`. The marker is a training-loop completion signal,
not an evaluation score or proof that W&B uploaded the files.

For a run launched from this terminal, `dex_scale launch ... --wait` checks the
accepted script names until they exit and returns a nonzero result if completion
cannot be verified. `status`, `logs` and `server errors` are diagnostic displays:
do not use their successful CLI exit as a training-success assertion.

Save the exact run name and relevant logs with your experiment notes. Then use
[playing and evaluating policies](03_playing_policies.md) to check behavior with
the recorded task, configuration and checkpoint.

## Managing Running Jobs

### Stop and Start the Learner

For a longer run that is still active, inspect the complete learner cohort:

```bash
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
```

To intentionally stop learning while keeping rollout scripts and environments
loaded, then restore a known checkpoint:

```bash
dex_scale learner stop "$RUN_NAME" --servers localhost:9000
dex_scale learner start "$RUN_NAME" --checkpoint /checkpoints/latest.pth \
    --servers localhost:9000
```

Replace the checkpoint path with a real file present on every learner node.
Include every participating server for multi-node DDP. `start` requires the whole
cohort to be stopped and drained; `restart` combines both phases. Use
`--fresh_start` in place of `--checkpoint` only to intentionally reset training.

These operations recreate learner processes, replay and policy allocations.
Replay data is discarded; topology and the loaded rollout schema remain fixed.
They are distinct from a consumption-only pause, which is not implemented, and
from persistent-stage reuse between separate rollout scripts. A timeout leaves
the server-side outcome uncertain: inspect status before another operation.
Follow [learner lifecycle and recovery](../guides/learner-lifecycle.md) for the
full procedure.

### Stop an Experiment

```bash
dex_scale stop "$RUN_NAME" --servers localhost:9000
```

This ends the experiment, including its rollouts. Stopping early is not evidence
that the update budget completed. `stop` accepts an exact run or experiment
name, refuses multiple active runs for an experiment, and never expands a name
prefix. Verify that script activity and GPU claims clear on every server.

## W&B Integration

W&B is optional; `ant_quickstart.py` disables it. When configured, use the run's
logged metrics, configuration and uploaded files alongside local evidence.
Verify that the checkpoint you intend to keep is actually present in the run's
files. A W&B run existing does not guarantee a successful upload or clean finish.

## Working with OSMO

The same status and logs commands work through forwarded DexScaleServer ports.
Connect using [training on OSMO](07_training_on_osmo.md), then pass those exact
addresses to monitoring commands. If a tunnel fails, restore reachability before
concluding that remote training stopped.

For checkpoint transfer and playback, follow the explicit checkpoint-path
procedure in [playing policies](03_playing_policies.md). The per-server pull
command has its own default filename; do not assume it automatically selects a
DexRL checkpoint.

## Next steps

Use the [dashboards](11_dashboards.md) for a continuous view, the
[metrics reference](../data_plane_metrics.md) to interpret collection and learner
rates, and [policy library](15_policy_library.md) after evaluating a checkpoint.
