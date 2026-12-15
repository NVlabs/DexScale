# Start here

**Turn a working simulation into an experiment you can inspect and improve.**
Choose your starting point, make a first checkpoint and evaluate it before
adding complexity. Every stage ends with a concrete result to keep.

## Choose your entry point

::::{grid} 1 1 2 2
:gutter: 3
:class-container: dex-paths

:::{grid-item-card} I want to work on learning
:link: /dex-rl/quickstart.md
:link-type: doc

Use DexRL to train and evaluate a local policy, configure learning methods and
models, or implement an algorithm.
+++
Open the separate DexRL manual →
:::

:::{grid-item-card} I want to run and evolve experiments
:link: /dex-scale/getting-started/first-run.md
:link-type: doc

Use DexScale for independent workers and learners, live experiment controls and
distributed training. The first run fits on one GPU.
+++
Start the DexScale quickstart →
:::

::::

Both paths begin with a [compatible installation](/overview/installation.md).
You can start directly with DexScale; a local DexRL baseline is useful when
developing a learning method or comparing behavior across execution layouts.
DexRL has its own manual, linked here at the points where the library and
runtime meet.

```{figure} /assets/diagrams/learning-path.svg
:alt: Install a compatible workspace, train a local DexRL policy, evaluate its exact checkpoint, run a DexScale experiment, then operate and extend it. Each stage has an observable completion check.
:figclass: dex-diagram

An end-to-end path from installation to evaluated policies and distributed
experiments. Start at the first milestone you have not completed.
```

## 1. Install the right layers

Start with [Install the stack](/overview/installation.md). Choose a prepared
workspace, an existing simulator environment, or a control-only installation.
Follow the package guide for the role you will run:

- [DexRL installation](/dex-rl/installation.md): local environment, learning
  library and policy models.
- [DexScale installation](/dex-scale/getting-started/installation.md): worker
  and learner runtime, native Isaac Lab patch, or remote CLI client.

**Keep:** the workspace revisions and environment that passed the runtime checks.
The active Python environment must resolve the intended packages, with GPU
checks passing on the simulation host. A client-only machine needs a reachable,
healthy server. Import checks establish setup; a training run exercises the pipeline.

## 2. Train a local policy with DexRL

Follow [Train with DexRL](/dex-rl/quickstart.md). Run the small Ant PPO example
from the DexRL checkout, inspect its recorded configuration and locate the exact
checkpoint. The initial run disables W&B and uses a bounded update budget.

**Keep:** the checkpoint and `configs/dex_rl_exp.yaml` from a clean, budgeted
run. A short setup run may produce a weak policy; it establishes a working
pipeline, not task mastery.

Read the [DexRL architecture](/dex-rl/architecture.md) to connect the environment,
collector, policy, algorithm and local buffer to what just ran.

## 3. Evaluate, change one setting and compare

Use the [DexRL tutorials](/dex-rl/tutorials.md) to evaluate the exact checkpoint
and run a controlled follow-on experiment. Keep the task, seed and evaluation
conditions explicit. Separate a new training run from continuation of saved
optimizer and algorithm state.

**Keep:** the evaluation command, configuration and checkpoint attachments with
the weights. Record which setting changed and which training state was restored
so the comparison can be repeated.

Use [configuration and models](/dex-rl/configuration.md) when changing learning
definitions, and [replay and checkpoints](/dex-rl/replay-and-checkpoints.md) when
changing how experience or saved state is used.

## 4. Run the same kind of task through DexScale

Read [Choose a workflow](/overview/workflows.md) to map local task and algorithm
settings into an experiment configuration. Complete the additional runtime
installation requirements, then follow
[Your first experiment](/dex-scale/getting-started/first-run.md).

Start with one worker and one learner on one GPU. Inspect readiness, launch the
bounded Ant experiment, follow its logs and find its result on the server.

**Keep:** the exact run name, resolved configuration and checkpoint identified by
the clean run's completion marker. Evaluate that checkpoint before moving to a
larger layout. If you have a local baseline, compare behavior: independent
collection changes scheduling and policy lag, even when the algorithm is the same.

The [shared architecture](/overview/architecture.md) explains process ownership
and the control, experience and policy-weight paths.

## 5. Operate and extend the experiment

Choose a branch of the [DexScale tutorial path](/dex-scale/tutorials/README.md)
after the single-GPU run works:

| Next goal | Follow | Evidence to keep |
| --- | --- | --- |
| Observe and evaluate runs | [Monitoring](/dex-scale/tutorials/09_monitoring_experiments.md) and [dashboards](/dex-scale/tutorials/11_dashboards.md) | Exact run name, metrics scope and checkpoint |
| Add GPU resources | [Multiple nodes and GPUs](/dex-scale/tutorials/05_multi_node_training.md) | Resolved placement, per-worker environment counts and learner cohort |
| Add a task or mix compatible tasks | [Custom tasks](/dex-scale/tutorials/04_dextrah_local_training.md) and [multi-task training](/dex-scale/tutorials/08_multi_task_training.md) | Observation/action schema, task registration and evaluation results |
| Coordinate interventions | [Learner lifecycle](/dex-scale/guides/learner-lifecycle.md) and [agent workflows](/dex-scale/guides/agent-workflows.md) | State preserved or discarded by each operation |
| Revise a running experiment | [Live learner modification](/dex-scale/live_learner_modification.md), [collector replacement](/dex-scale/collector_replacement.md) and [elastic learners](/dex-scale/elastic_learners.md) | The accepted change, resulting process state and evaluation after the intervention |
| Implement a learning method | [Extend DexRL](/dex-rl/extending.md) | Core contracts, checkpoint behavior and host compatibility |

## Find the right kind of documentation

| You need | DexRL | DexScale / shared stack |
| --- | --- | --- |
| Installation instructions | [Install DexRL](/dex-rl/installation.md) | [Install the runtime](/dex-scale/getting-started/installation.md) |
| A sequence to follow | [Learning tutorials](/dex-rl/tutorials.md) | [Runtime tutorials](/dex-scale/tutorials/README.md) |
| A specific task to accomplish | [Configure learning](/dex-rl/configuration.md) · [Restore training](/dex-rl/replay-and-checkpoints.md) | [Configure an experiment](/dex-scale/guides/configuration.md) · [Operate learners](/dex-scale/guides/learner-lifecycle.md) |
| An explanation of how it works | [Local learning architecture](/dex-rl/architecture.md) | [Stack and distributed architecture](/overview/architecture.md) |
| Commands and settings at a glance | [DexRL cheat sheet](/dex-rl/cheat-sheet.md) | [DexScale cheat sheet](/dex-scale/reference/cheat-sheet.md) |
| Complete syntax and contracts | [CLI and Python reference](/dex-rl/reference.md) | [CLI](/dex-scale/cli_reference.md) and [configuration reference](/dex-scale/reference/configuration.md) |

Ready to run? [Install DexScale](/dex-scale/getting-started/installation.md),
then [make your first checkpoint](/dex-scale/getting-started/first-run.md).
During a run, keep the [cheat sheets](/overview/cheat-sheets.md) close by.
