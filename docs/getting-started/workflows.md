# Choose a workflow

Start with the smallest deployment that exercises your task, then choose how
the experiment will evolve. DexRL provides algorithms, models and replay rules.
DexScale disaggregates simulation, GPU experience storage and learning so
researchers and LLM agents can manage their work through a shared CLI and API.
Both use Isaac Lab environments, with different collection schedules and
process lifetimes.

| Workflow | Collection and training | Use it for |
| --- | --- | --- |
| Standalone DexRL | A local collector and learner in each process; `SlotBuffer` stores data locally | Algorithm development and a task running directly on one GPU |
| Standalone DexRL with `torchrun` | One process per GPU, each with its own simulator and buffer; gradients synchronize | Synchronous distributed training without a persistent worker service |
| DexScale on one node | Persistent simulator workers and learner subprocesses; CUDA IPC connects them | Separating rollout and learner workloads, persistent workers, shared replay |
| DexScale across nodes | Each node owns local storage and rollout workers; learner ranks synchronize gradients | Distributed training with explicit placement; [elastic cohorts](/dex-scale/elastic_learners.md) support qualified membership changes |

The [architecture overview](/overview/architecture.md) shows these boundaries
and the data paths between them. For the evaluate → revise → retain loop, follow
the [agent workflow](/dex-scale/guides/agent-workflows.md), which can also be run
directly by a researcher. It connects the project's live-editable, continual
learning workflow to the operations supported in this checkout, including their
state-preservation limits.

<div id="train-with-dex-rl"></div>

## Train with DexRL

Follow the [DexRL quickstart](/dex-rl/quickstart.md) for installation, a local
training run and bounded evaluation. The same guide covers `torchrun` for
synchronous training with one simulator, collector and learner per GPU.
Continue with [configuration and models](/dex-rl/configuration.md) and
[replay and checkpoints](/dex-rl/replay-and-checkpoints.md) to customize learning.

Standalone runs write beneath `logs/dex_rl`. They do not require a DexScaleServer or
persistent worker pool. Their simulator runs for the lifetime of the training
process.

## Run a distributed experiment with DexScale

Follow [runtime installation](/dex-scale/getting-started/installation.md), then
[your first experiment](/dex-scale/getting-started/first-run.md).
The first-run config places one worker and one learner on GPU 0 and disables
W&B. The separate [Ant training tutorial](/dex-scale/tutorials/02_first_training_ant.md)
uses the larger shipped experiment.

The CLI runs on your control machine. A DexScaleServer runs on each GPU machine.
Config files describe the work; `--servers` identifies the machines that execute it.
You can use the same machine for both roles. Runs write beneath
`logs/experiments` on their server. See the
[CLI reference](/dex-scale/cli_reference.md) for experiment control and the
[compatibility notes](/dex-scale/reference/compatibility.md) for runtime requirements.

## Move an experiment to DexScale

Keep the task, algorithm and model declarations in DexRL. In DexScale, set
`learner="dex_rl", rollout="dex_rl"`, pass the algorithm through `task_args`, and choose rollout GPUs,
learner GPUs and capacity in `NodeConfig`.

| Standalone DexRL | DexScale equivalent |
| --- | --- |
| `--task Isaac-Ant-Direct` | `tasks=["Isaac-Ant-Direct"]` |
| `--algorithm ppo` | `task_args={"algorithm": "ppo"}` |
| `--num_envs 1024` | `NodeConfig.envs_per_rollout=1024` per rollout worker |
| `algo_cfg.num_updates=20` | `task_args["algo_cfg.num_updates"]=20` |
| `buffer.capacity_slots` | `NodeConfig.replay_buffer["capacity_slots"]` |
| `buffer.batch_slots` | `NodeConfig.learner_batch_slots` for whole-horizon algorithms |
| `buffer.window_mode` | Same DexRL setting, overridden through `task_args` |
| Local checkpoint resume | [Learner lifecycle commands](/dex-scale/guides/learner-lifecycle.md) for a running DexScale experiment |

Preserving the loss and configuration does not make the collection schedule
identical. Independent producers introduce policy lag; retained replay can reuse
observations. Standalone collection cannot wait for its own future learner, so
it rejects flow controls that require such concurrency. Read
[replay storage](/dex-scale/replay_buffer.md) before moving a replay experiment
between hosts. Compare evaluation results after the move; matching the loss
configuration alone does not establish equivalent learning behavior.
