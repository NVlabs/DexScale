# Your first experiment

**From a ready worker to your first evaluated checkpoint.** Run a small Ant PPO
job on one GPU, follow the learner's progress and play the saved policy. You will
use the same experiment, status and playback tools that support larger runs.

| Hardware | Task | Training budget | Result |
| --- | --- | --- | --- |
| One NVIDIA GPU | Ant, 1,024 environments | 20 PPO updates | A run directory and checkpoint |

Complete [runtime installation](installation.md), including the native Isaac Lab
patch, first. Use two terminals in the same activated runtime and run all commands
from the DexScale checkout. GPU 0 must have room for the simulator and learner
together. This example needs no W&B account or custom robot task package.

## What success looks like

| Milestone | Evidence |
| --- | --- |
| Worker ready | `wait_ready` returns successfully and `status` shows an idle worker |
| Training started | `launch` confirms the first completed learner update |
| Budget completed | The run has a checkpoint and `nn/final_checkpoint.txt` after its 20 updates |
| Policy evaluated | The player loads the selected checkpoint and runs the bounded evaluation |

These milestones establish a working pipeline. The 20-update run is a setup
check, not a convergence benchmark. The
[architecture overview](/overview/architecture.md) shows which process owns each
part of this path.

## 1. Inspect the experiment

The runnable example is
[`experiments/configs/ant_quickstart.py`](../../experiments/configs/ant_quickstart.py):

It uses 1,024 environments, a horizon of 16 and 20 learner updates. Each learner
batch contains 16,384 nominal transitions; the minibatch size is 8,192. Replay
capacity holds two worker fills. W&B is explicitly disabled, so no account or
API key is needed. Frozen policy sharing gives each rollout a stable copied
snapshot while collection remains asynchronous.

The config explicitly selects `learner="dex_rl", rollout="dex_rl"`; this is the DexRL integration
used throughout this manual. `ExperimentConfig` owns the run and process layout,
while `task_args` overrides DexRL's task and algorithm configuration.

::::{dropdown} View the complete experiment configuration
```{literalinclude} /downloads/ant_quickstart.py
:language: python
```
::::

## 2. Start one persistent worker

In **terminal 1**:

```bash
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

`0:1` means one simulator worker on GPU 0. The learner is a separate subprocess
started at launch; it does not need a simulator worker of its own. Leave this
terminal running.

In **terminal 2**:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale status --servers localhost:9000
```

The server should be reachable with one healthy, idle worker. First startup and
asset loading can take several minutes. If readiness times out, inspect terminal
1 before launching another pool.

## 3. Launch and follow the run

```bash
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000
```

By default, `launch` returns successfully after confirming the first completed
learner update on every requested node. The remaining updates continue in the
background. Copy the exact timestamped run name from the launch output or the
`Run` field in status, then use it throughout this walkthrough:

```bash
dex_scale status --servers localhost:9000
RUN_NAME='ant_quickstart_ACTUAL_TIMESTAMP'
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
```

This 20-update run may finish before you query it. `learner status` only finds
live orchestrators; a completed run is no longer available there. Use the saved
completion marker and checkpoint in step 4 to check a finished job.

Successful startup progresses through environment discovery, algorithm creation,
shared buffer readiness and learner updates.

A brief `Startup status temporarily unavailable` HTTP 503 during process startup
means the orchestrator's control socket is not ready yet. Launch retries this
read-only status check; it has not submitted another job. If the error persists,
inspect logs rather than launching a duplicate:

```bash
dex_scale logs "$RUN_NAME" --servers localhost:9000 --stderr --tail 100
dex_scale server errors localhost:9000
```

For a later run that should block until completion and return its exit status,
add `--wait` to the launch command. `--submit_only` instead returns after
submission, before training is confirmed. Wait for the current job to finish
before submitting another job to the same worker.

## 4. Find the result

The server writes timestamped run directories under its checkout's
`logs/experiments/`. On the server:

```bash
ls "logs/experiments/$RUN_NAME/"
ls "logs/experiments/$RUN_NAME/nn/"
```

Use the timestamped run selected above. The `nn/` directory holds checkpoints.
A DexRL learner writes
`nn/final_checkpoint.txt` only after a clean exit that exhausts the positive
configured budget. An interrupted run may save a recovery checkpoint without
that completion marker. Rank zero owns checkpoint files.

Keep the result as a reproducible run, including these artifacts:

| Artifact | Why keep it |
| --- | --- |
| `nn/` checkpoint and its attachments | Policy weights and the saved state used for evaluation or continuation |
| `nn/final_checkpoint.txt` | Identifies the checkpoint from clean budget completion |
| `configs/` | Records the resolved learning and launch settings |
| `orchestrator.json` | Records the runtime's experiment metadata |

Use the exact timestamped run name for playback when several runs match.
`learner` and `stop` accept an exact experiment or run name; `stop` refuses an
experiment name with multiple active runs. `logs` prefers the newest active run
of that exact experiment, or its latest completed run. Both `stop` and `logs`
also accept the experiment config path. See
the [command cheat sheet](../reference/cheat-sheet.md#targets-and-paths).

## 5. Evaluate the checkpoint

Use DexRL's native player from a machine with the runtime and saved artifacts.
These commands assume a sibling DexRL checkout. Replace the run name with the
one printed by this launch:

```bash
CHECKPOINT_NAME=$(cat "logs/experiments/$RUN_NAME/nn/final_checkpoint.txt")
python ../dex-rl/scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "logs/experiments/$RUN_NAME/nn/$CHECKPOINT_NAME" \
    --num_envs 4 --num_episodes 5 --max_steps 20000 \
    physics=isaacsim_physx
```

The player loads the exact checkpoint and its saved learning configuration.
`--max_steps` counts transitions across all four environments, not vector steps.
It is a safety limit: reaching it may return fewer than five completed episodes.
Check the reported episode count before comparing results.
Add `--viz kit` in a runtime with a display to inspect the policy interactively.
Isaac Lab 3 selects viewers through `--viz` and has no `--headless` CLI flag.
The short example's policy may still perform poorly; increase the
training budget before judging task learning. See
[playing policies](../tutorials/03_playing_policies.md) for evaluation settings,
remote artifacts and task-conditioned checkpoints.

## 6. Stop or train longer

The run normally stops after 20 updates. To end it early:

```bash
dex_scale stop "$RUN_NAME" --servers localhost:9000
```

The server and worker remain available. Once idle, submit a longer run:

```bash
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000 \
    --set 'task_args={"algo_cfg.num_updates":500}' --wait
```

The JSON mapping merges into `task_args`, preserving `algo_cfg.num_updates` as
one dotted DexRL key. This starts a new run. Use
[learner lifecycle controls](../guides/learner-lifecycle.md) when replacing a
learner inside an existing experiment.

To release the worker pool, press Ctrl+C in terminal 1. Simulator allocations
remaining while a persistent worker is idle are expected.

## Build on your first checkpoint

Choose the next experiment you want to run:

::::{grid} 1 1 2 2
:gutter: 3
:class-container: dex-paths

:::{grid-item-card} Understand the behavior
:link: ../tutorials/03_playing_policies
:link-type: doc

Control evaluation conditions, inspect the policy and keep the checkpoint that
produced the behavior you saw.
+++
Evaluate a checkpoint →
:::

:::{grid-item-card} Change the experiment
:link: ../guides/configuration
:link-type: doc

Learn which settings belong to the runtime, the task and DexRL before changing
the training budget or process layout.
+++
Configure an experiment →
:::

:::{grid-item-card} Separate collection and learning
:link: ../tutorials/02_first_training_ant
:link-type: doc

With two GPUs, place the Ant worker and learner on different devices and inspect
the larger experiment's configuration.
+++
Train Ant on two GPUs →
:::

:::{grid-item-card} Train on a cluster
:link: ../tutorials/README
:link-type: doc

Build the RDMA runtime image, start remote servers, connect and launch your
experiment on the cluster.
+++
Follow the cluster steps →
:::

:::{grid-item-card} Automate the experiment loop
:link: ../guides/agent-workflows
:link-type: doc

Give a researcher or LLM agent a bounded trial, observable results and an explicit
decision about what to try next.
+++
Follow the agent workflow →
:::

::::

The [tutorial progression](../tutorials/README.md) also covers custom robot tasks,
multi-task learning, live changes and cluster deployment.

Keep the [cheat sheet](../reference/cheat-sheet.md) for routine commands. For
failures, start with [troubleshooting](../guides/troubleshooting.md).
