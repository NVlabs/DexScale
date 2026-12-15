# DexScale

**A disaggregated, live-editable framework for continual robot learning at scale.**

DexScale separates simulation, GPU experience storage and learning so researchers
and LLM agents can revise experiments and build on earlier policies. This manual
covers installation, experiment configuration, distributed execution and the
state preserved by each supported operation. For algorithms and local training, use the
[DexRL manual](/dex-rl/index.md).

<div id="build-on-your-first-run"></div>

```{raw} html
<div class="dex-manual-intro">
  <p class="dex-eyebrow">THE DEXSCALE MANUAL</p>
  <p class="dex-manual-promise">Turn a training run into an experiment you can keep improving.</p>
  <div class="dex-actions">
    <a class="dex-button dex-button-primary" href="getting-started/first-run/">Run your first experiment ↗</a>
    <a class="dex-button dex-button-quiet" href="tutorials/README/">Explore tutorials ↗</a>
  </div>
</div>
```

```{raw} html
<section class="dex-manual-media" aria-labelledby="runtime-in-action">
  <span id="runtime-in-action" class="dex-eyebrow">EVALUATE · REVISE · KEEP BUILDING</span>
  <div class="dex-manual-showcase">
    <figure>
      <video controls playsinline preload="none" poster="../_static/media/dashboard.webp" aria-label="DexScale fleet dashboard">
        <source src="../_static/media/dashboard.mp4" type="video/mp4">
        <a href="../_static/media/dashboard.mp4">Watch the fleet dashboard</a>.
      </video>
      <figcaption><strong>Operate the experiment</strong><span>Monitor resources, active jobs and policies.</span><a href="tutorials/11_dashboards/">Monitoring and dashboards ↗</a></figcaption>
    </figure>
    <figure>
      <video controls playsinline preload="none" poster="../_static/media/rizon-newton.webp" aria-label="Rizon–Sharpa lifting teacher in Newton simulation">
        <source src="../_static/media/rizon-newton.mp4" type="video/mp4">
        <a href="../_static/media/rizon-newton.mp4">Watch the Rizon–Sharpa lift</a>.
      </video>
      <figcaption><strong>Evaluate learned behavior</strong><span>A recorded Rizon–Sharpa lifting teacher.</span><a href="tutorials/03_playing_policies/">Play and evaluate ↗</a></figcaption>
    </figure>
  </div>
  <p class="dex-media-note">Recordings from the project; they do not isolate the effect of a particular configuration change.</p>
</section>
```

```{rst-class} dex-doc-section
```

## Get started

Install the runtime and complete a small, bounded experiment.

- [Installation](getting-started/installation.md)
- [Quickstart: your first experiment](getting-started/first-run.md)
- [Where DexScale fits in the stack](/overview/architecture.md)

```{rst-class} dex-doc-section
```

## Tutorials

Follow the experiment loop, then add tasks and resources.

- [Tutorial sequence](tutorials/README.md)
- [Train Ant](tutorials/02_first_training_ant.md) → [evaluate](tutorials/03_playing_policies.md)
- [Custom tasks](tutorials/04_dextrah_local_training.md) · [Multi-task](tutorials/08_multi_task_training.md) · [Multi-node](tutorials/05_multi_node_training.md)

```{rst-class} dex-doc-section
```

## How-to guides

Find a procedure for the experiment you are running.

- [Configure experiments](guides/configuration.md) · [Physics and cameras](guides/physics-cameras.md)
- [Monitor runs](tutorials/09_monitoring_experiments.md) · [Dashboards](tutorials/11_dashboards.md)
- [Restart learners](guides/learner-lifecycle.md) · [Update dependencies](tutorials/14_hot_reload_deps.md)
- [Modify training live](live_learner_modification.md) · [Replace collectors](collector_replacement.md) · [Elastic learners](elastic_learners.md)
- [Agent workflows](guides/agent-workflows.md) · [Troubleshooting](guides/troubleshooting.md)

```{rst-class} dex-doc-section
```

## Concepts

Understand process ownership, data flow and state lifetimes.

- [Architecture overview](/overview/architecture.md) · [Interactive data plane](concepts/data-plane.md)
- [Replay storage](replay_buffer.md) · [Replay windows](replay_windows.md)
- [Policy sharing](policy_sharing.md) · [Simulator and learner lifetimes](learner_lifecycle_design.md)

```{rst-class} dex-doc-section
```

## Deployment

Move from a local experiment to training on a cluster:

1. [Build the RDMA runtime image](reference/container-image.md) on the public Isaac Lab image.
2. [Start OSMO servers](tutorials/06_starting_dex_servers_on_osmo.md#submit-one-server) with that image.
3. [Connect and wait for workers](tutorials/06_starting_dex_servers_on_osmo.md#connect-and-check-readiness).
4. [Launch training](tutorials/07_training_on_osmo.md).

For additional data and dependencies, see [download datasets](tutorials/13_downloading_osmo_datasets.md)
and [Python paths](PATH_MANAGEMENT.md).

```{rst-class} dex-doc-section
```

## Reference

Look up exact commands, fields and supported contracts.

- [Cheat sheet](reference/cheat-sheet.md) · [CLI reference](cli_reference.md)
- [Configuration reference](reference/configuration.md) · [Python APIs](reference/python-api.md)
- [Metrics](data_plane_metrics.md) · [Compatibility and validation](reference/compatibility.md)

```{rst-class} dex-doc-section
```

## Development

Extend the runtime and contribute to the project.

- [Design principles](DESIGN_PRINCIPLES.md)
- [Lifecycle hooks](tutorials/12_lifecycle_hooks.md) · [Add an algorithm](tutorial_add_algorithm.md)
- [Build and publish the docs](development/documentation.md)

## The runtime at a glance

```{figure} /assets/diagrams/node-runtime.svg
:alt: Persistent Isaac Lab workers write experience into learner-owned shared GPU storage. Independent learners read batches and publish policy weights. CLI and API requests coordinate processes; learner gradients synchronize across nodes.
:figclass: dex-diagram

Control requests, experience and policy weights follow separate paths. Each node
owns its replay storage; learner ranks synchronize gradients across nodes.
```

Workers retain their simulator process between jobs. Compatible stage reuse can
retain simulation across rollout scripts. Learners own their replay and policy
allocations; coordinated learner replacement restores training from a checkpoint
and creates fresh replay. The [lifecycle guide](guides/learner-lifecycle.md)
specifies what each operation preserves.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Get started

Install the runtime <getting-started/installation>
Your first experiment <getting-started/first-run>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tutorials

Tutorial progression <tutorials/README>
Configure and train Ant <tutorials/02_first_training_ant>
Evaluate a checkpoint <tutorials/03_playing_policies>
Change PPO settings while training <tutorials/16_live_experiment>
Train a custom robot task <tutorials/04_dextrah_local_training>
Multi-task training <tutorials/08_multi_task_training>
Multiple nodes and GPUs <tutorials/05_multi_node_training>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: How-to guides

Agent experiment workflows <guides/agent-workflows>
Configure an experiment <guides/configuration>
Choose an algorithm <guides/algorithms>
Physics and cameras <guides/physics-cameras>
Monitor an experiment <tutorials/09_monitoring_experiments>
Dashboards <tutorials/11_dashboards>
Stop and restart learners <guides/learner-lifecycle>
Modify training live <live_learner_modification>
Replace collectors <collector_replacement>
Grow and shrink learner cohorts <elastic_learners>
Save a policy reference <tutorials/15_policy_library>
Update dependencies <tutorials/14_hot_reload_deps>
Profile workers <PROFILING_GUIDE>
Troubleshooting <guides/troubleshooting>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Concepts

Replay storage <replay_buffer>
Replay windows <replay_windows>
Policy sharing <policy_sharing>
Simulator and learner lifetimes <learner_lifecycle_design>
Interactive data plane <concepts/data-plane>
Visualizer scope <reference/visualizer>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Deployment

Python paths <PATH_MANAGEMENT>
Start OSMO servers <tutorials/06_starting_dex_servers_on_osmo>
Train on OSMO <tutorials/07_training_on_osmo>
Download OSMO datasets <tutorials/13_downloading_osmo_datasets>
Build a runtime image <reference/container-image>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

Command and configuration cheat sheet <reference/cheat-sheet>
Command line <cli_reference>
Experiment configuration <reference/configuration>
Examples <reference/examples>
Metrics <data_plane_metrics>
Python integration <reference/python-api>
Replay package <reference/replay-package>
Native Isaac Lab patch <reference/runtime-patch>
Glossary <reference/glossary>
Compatibility and validation <reference/compatibility>
Evaluation service <evaluation_service_design>
Task metrics <task_metrics_reporting>
PhysX scene edits <physx_scene_edit>
Relaunch measurements <relaunch_latency>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Development

Design principles <DESIGN_PRINCIPLES>
Lifecycle hooks <tutorials/12_lifecycle_hooks>
Add an algorithm <tutorial_add_algorithm>
Build and publish the docs <development/documentation>
```
