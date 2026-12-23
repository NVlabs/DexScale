# DexScale tutorials

**Run a policy. Inspect its behavior. Build the next experiment.** Start with a
single GPU and a bounded Ant job, then choose the task, live experiment control
or distributed layout you want to explore. Each path below names what you need
and the result to look for.

If you are choosing between local training and distributed execution, use
[Start here](/overview/learning-path.md). Learning methods and local training
have their own [DexRL tutorials](/dex-rl/tutorials.md).

## Before you begin

<div id="1-bring-up-one-worker-and-learner"></div>

Complete [runtime installation](../getting-started/installation.md), including
the native Isaac Lab patch. Start with the first checkpoint if the runtime has
not yet run an experiment. Later tutorials build on that working pipeline;
you can choose them independently once their prerequisites are met.

## Get your first result

<div id="3-configure-a-repeatable-baseline"></div>
<div id="2-observe-and-evaluate-the-result"></div>
<div id="6-iterate-through-measured-interventions"></div>

::::{grid} 1 1 2 2
:gutter: 3
:class-container: dex-paths

:::{grid-item-card} 1. Make your first checkpoint
:link: ../getting-started/first-run
:link-type: doc

**NEEDS · ONE GPU**

Start one worker, run 20 Ant PPO updates and locate the exact saved checkpoint.
No W&B account or custom task package is required.
+++
Done when: a clean run writes its completion marker.
:::

:::{grid-item-card} 2. Evaluate a checkpoint
:link: 03_playing_policies
:link-type: doc

**NEEDS · A SAVED CHECKPOINT**

Load its saved task configuration, choose evaluation conditions and inspect
what the policy actually learned.
+++
Done when: you can reproduce the evaluation command.
:::

::::

A 20-update checkpoint validates the pipeline; it does not establish task
mastery. Keep the resolved configuration, checkpoint attachments and evaluation
conditions with each result.

## Build the experiment you need

<div id="4-add-your-robot-task"></div>
<div id="5-distribute-a-validated-experiment"></div>

::::{grid} 1 1 2 2
:gutter: 3
:class-container: dex-paths

:::{grid-item-card} Separate the worker and learner
:link: 02_first_training_ant
:link-type: doc

**NEEDS · TWO GPUS**

Tour the larger Ant configuration. Place simulation and learning on separate
GPUs and understand environment counts, replay capacity and learner batches.
+++
Train Ant with separate rollout and learner GPUs →
:::

:::{grid-item-card} Bring a robot task
:link: 04_dextrah_local_training
:link-type: doc

**NEEDS · TASK PACKAGE AND ASSETS**

Register a Dex manipulation task, configure its dependencies and connect it
to a runnable experiment.
+++
Train a custom task →
:::

:::{grid-item-card} Learn across compatible tasks
:link: 08_multi_task_training
:link-type: doc

**NEEDS · EACH TASK WORKING ON ITS OWN**

Assign tasks to workers, check the shared observation and action schema, then
evaluate the trained policy on each task.
+++
Set up multi-task training →
:::

:::{grid-item-card} Add nodes and GPUs
:link: 05_multi_node_training
:link-type: doc

**NEEDS · A REPEATABLE SINGLE-NODE RUN**

Place workers and learners across servers. Check rendezvous, node-local replay
and the progress of every learner rank.
+++
Distribute the experiment →
:::

::::

Use the [configuration guide](../guides/configuration.md) alongside these
examples. For camera tasks and backend choices, read
[physics and cameras](../guides/physics-cameras.md). Sharing a robot does not
establish observation/action compatibility. Adding resources can change
collection rate and policy lag, so compare learning behavior and throughput.

## Revise a running experiment

**Try it on one GPU:** [change PPO settings while training](16_live_experiment.md).
Prepare an Ant experiment, apply an entropy-coefficient edit and verify the
recorded change while the same learner and collector continue. The walkthrough
includes its complete configuration, before/after evidence and cleanup.

Use live controls to change the part of the experiment you need to evolve.
Begin with an observable running experiment and read the operation's supported
settings and state guarantees before applying a change.

| You want to… | Follow | Check after the change |
| --- | --- | --- |
| Change supported training settings between updates | [Modify a learner](../live_learner_modification.md) | Every learner rank accepts the same settings and training continues |
| Load revised task code into one collector | [Replace a collector](../collector_replacement.md) | The replacement becomes active and its new episodes reach the existing learner |
| Add or remove learner GPUs | [Resize learners](../elastic_learners.md) | The intended membership is committed and all surviving ranks continue |
| Recreate learner allocations from a checkpoint | [Stop and restart learners](../guides/learner-lifecycle.md) | The new learner generation is ready and loaded rollouts reattach |

For the complete **define → train → inspect → evaluate → revise** loop, follow
[agent experiment workflows](../guides/agent-workflows.md). Researchers and LLM
agents use the same controls and retain the same evidence for the next decision.

## Observe and operate

Use these for a specific task while following a tutorial. They do not need to be
read in sequence.

| Task | Guide |
| --- | --- |
| Find jobs, logs and errors | [Monitor an experiment](09_monitoring_experiments.md) |
| Inspect workers, learners and data flow | [Dashboards](11_dashboards.md) |
| Update dependency checkouts and worker import paths | [Update dependencies](14_hot_reload_deps.md) |
| Record a policy stored in W&B | [Policy library](15_policy_library.md) |
| Look up an everyday command | [Command and configuration cheat sheet](../reference/cheat-sheet.md) |

(deploy-to-a-cluster)=
## Deploy to a cluster

Follow these steps when the experiment is ready for remote infrastructure:

1. [Build the RDMA runtime image](../reference/container-image.md) on the public Isaac Lab image.
2. [Start OSMO servers](06_starting_dex_servers_on_osmo.md#submit-one-server) with that image.
3. [Connect and wait for workers](06_starting_dex_servers_on_osmo.md#connect-and-check-readiness).
4. [Launch training](07_training_on_osmo.md).

These guides require the deployment's credentials, image and storage access. Use
[download OSMO datasets](13_downloading_osmo_datasets.md) when an existing server
needs additional data.

## Understand and extend the runtime

| Question | Read next |
| --- | --- |
| Which process owns each part of the run? | [Architecture overview](/overview/architecture.md) and [interactive data plane](../concepts/data-plane.md) |
| How are experience and learner reads coordinated? | [Replay storage](../replay_buffer.md) and [replay windows](../replay_windows.md) |
| How do I prepare assets or integrate an external service? | [Lifecycle hooks](12_lifecycle_hooks.md) and [Python integration](../reference/python-api.md) |
| How do I integrate another learner? | [Add an algorithm](../tutorial_add_algorithm.md) |
| Which flags and fields are supported? | [CLI reference](../cli_reference.md) and [configuration reference](../reference/configuration.md) |
| What has been validated? | [Compatibility and validation](../reference/compatibility.md) |

If a step fails, use [troubleshooting](../guides/troubleshooting.md) to locate the
failure stage before retrying the run.
