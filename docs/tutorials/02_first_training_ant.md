# Train Ant with separate rollout and learner GPUs

Use the shipped Ant experiment to collect on one GPU and learn on another,
inspect the run, then evaluate its checkpoint. This extends the
[single-GPU first experiment](../getting-started/first-run.md).

| You will build | Resources | Success evidence |
| --- | --- | --- |
| One Ant worker on GPU 0, one PPO learner on GPU 1 | Two GPUs; 8,192 environments; 50 updates | Confirmed learner startup, a terminal checkpoint and bounded playback |

## Prerequisites

- Complete [runtime installation](../getting-started/installation.md) and the
  first experiment before increasing the workload.
- Use two NVIDIA GPUs with capacity for 8,192 Ant environments on GPU 0 and the
  learner plus replay storage on GPU 1.
- Activate the compatible GPU runtime in both terminals and work from the
  DexScale checkout. No custom task package is required for Ant.

The initial command below limits training to 50 updates and disables W&B. It
checks this larger process layout; it does not establish policy convergence.

## 1. Read the experiment

Open [`experiments/configs/ant.py`](../../experiments/configs/ant.py). Its current
layout is:

| Configuration | Value and role |
| --- | --- |
| `name` | `ant_training`, used to identify jobs and timestamped run directories |
| `tasks` | `Isaac-Ant-Direct` |
| `learner` / `rollout` | Both `dex_rl`; `task_args["algorithm"]` selects PPO |
| `per_node` | A list with one node layout |
| `rollout_gpus` | `cuda:0`, one persistent simulation worker |
| `learner_gpus` | `cuda:1`, one learner process |
| `envs_per_rollout` | 8,192 parallel environments |
| `replay_buffer.capacity_slots` | 81,920 environment-horizon slots |
| `learner_batch_slots` | 8,192 slots per whole-horizon learner batch |
| Policy transport | Frozen inference policy with copied rollout snapshots |
| `wandb` | A team-specific project/entity; disabled in this walkthrough |

A slot is one environment's horizon, not one transition. The source config also
sets PPO surrogate and scheduler options; the task's DexRL YAML supplies settings
that are not overridden there, including the training budget. See
[configuration ownership](../guides/configuration.md) and
[policy sharing](../policy_sharing.md) before changing those settings.

The current Ant PPO YAML uses a 16-step horizon and 32,768-row minibatches.
This layout therefore trains on 8,192 × 16 = 131,072 nominal transitions per
update, with four minibatches per epoch. Its 81,920-slot capacity holds ten
worker fills; it is not an 81,920-transition buffer. The experiment selects `physics="isaacsim_physx"`; camera rendering uses the
task default. Inspect the resolved backend in the rollout log.

## 2. Start the rollout worker

In **terminal 1**:

```bash
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

Only GPU 0 needs a simulator worker. The launcher starts the learner subprocess
on GPU 1. Keep this terminal running.

In **terminal 2**:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale status --servers localhost:9000
```

**Check:** readiness returns successfully and the pool has one healthy, idle
worker. If it fails, inspect the service terminal before launching.

## 3. Launch a bounded run

```bash
dex_scale launch experiments/configs/ant.py --servers localhost:9000 \
    --set wandb=null 'task_args={"algo_cfg.num_updates":50}'
```

The CLI loads the experiment locally, validates and claims the requested worker,
prepares declared dependencies, then submits the orchestrator. By default it
returns successfully after confirming the first completed learner update on every
requested node. The remaining updates continue in the background. Append `--wait`
to wait for the full run and propagate its exit status; verify the completion
artifact separately below. `--submit_only` opts out of the training-start check.

The flat JSON mapping preserves the dotted DexRL key and merges it with the
other authored `task_args`. `wandb=null` disables logging explicitly. To enable
W&B, set a project and entity you can access in your config and authenticate the
server environment; omitting credentials does not disable a configured logger.

## 4. Inspect learning and errors

Copy the exact timestamped run name from the launch output or the `Run` field of
status. Set it once in terminal 2 and use it for the remaining commands:

```bash
dex_scale status --servers localhost:9000
RUN_NAME='ant_training_ACTUAL_TIMESTAMP'
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
```

**Check:** logs advance from environment discovery through shared-buffer
readiness into learner updates. Learner status reports the selected run's
`state`, `learner_alive` and `generation`. The log command returns a snapshot;
rerun it for new lines. If this short run has already finished, continue to its
saved artifacts; it no longer needs a live learner.

If startup or training fails:

```bash
dex_scale logs "$RUN_NAME" --servers localhost:9000 --stderr --tail 200
dex_scale server errors localhost:9000
```

Inspect reward, episode length and losses over multiple updates. Compare runs
with matching environment counts, horizons, gradient budgets and replay modes.
[Data-plane metrics](../data_plane_metrics.md) separate collection, learner reads
and sample coverage. Throughput alone does not establish learning quality.

## 5. Verify completion and evaluate

On the server, inspect the run artifacts:

```bash
ls "logs/experiments/$RUN_NAME/"
ls "logs/experiments/$RUN_NAME/nn/"
```

A clean DexRL exit after the configured positive budget writes
`nn/final_checkpoint.txt`, containing the terminal checkpoint's filename. An
interrupted run may save recovery weights without that marker. Keep
`configs/dex_rl_exp.yaml`, `dex_scale_launch_config.yaml` and `orchestrator.json`
with the weights; checkpoint filenames depend on the algorithm's checkpoint policy.

On a machine with the matching runtime and artifacts, evaluate the terminal
checkpoint with DexRL's player (assuming a sibling DexRL checkout):

```bash
CHECKPOINT_NAME=$(cat "logs/experiments/$RUN_NAME/nn/final_checkpoint.txt")
python ../dex-rl/scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "logs/experiments/$RUN_NAME/nn/$CHECKPOINT_NAME" \
    --gpu 1 --num_envs 4 --num_episodes 5 --max_steps 5000 \
    physics=isaacsim_physx
```

**Check:** the player loads that exact checkpoint and completes bounded playback.
GPU 1 is available after the learner exits; GPU 0's idle persistent worker can
still retain simulator allocations. See [playing policies](03_playing_policies.md)
for checkpoint selection, visualization and remote artifact retrieval.

## 6. Stop or extend the experiment

The bounded run normally ends after 50 updates. To end an active run early:

```bash
dex_scale stop "$RUN_NAME" --servers localhost:9000
dex_scale status --servers localhost:9000
```

Confirm the job has ended and the worker is idle. `stop` matches the exact run
and its rank scripts; the bare experiment name is not a prefix selector. The
server remains available.
After the worker is idle, start a new run with a larger budget:

```bash
dex_scale launch experiments/configs/ant.py --servers localhost:9000 \
    --set wandb=null 'task_args={"algo_cfg.num_updates":500}' --wait
```

This starts a new experiment; it does not resume the previous checkpoint. Use
[learner lifecycle controls](../guides/learner-lifecycle.md) for replacement
inside an active experiment. Press Ctrl+C in terminal 1 when finished with the
worker pool. A global process cleanup command is not required for normal shutdown.

## Next steps

Try [changing PPO settings in a running experiment](16_live_experiment.md),
continue with [custom Dextrah tasks](04_dextrah_local_training.md), or inspect
[playback and evaluation](03_playing_policies.md) more closely. The
[tutorial map](README.md) and [cheat sheet](../reference/cheat-sheet.md) connect
these steps to distributed training and routine operations.
