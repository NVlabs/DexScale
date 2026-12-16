<div id="dex-rl-dexscale"></div>

# DexScale

```{raw} html
<section class="dex-home dex-hero" aria-labelledby="hero-heading">
  <div class="dex-hero-copy">
    <p class="dex-eyebrow">AGENTIC DISTRIBUTED ROBOT LEARNING</p>
    <h2 id="hero-heading">Keep the<br>learning <em>on.</em></h2>
    <p class="dex-hero-tagline">A Disaggregated, Live-Editable Framework for Continual Robot Learning at Scale</p>
    <p>Create a task. Train a policy. Refine the experiment while it runs. DexScale gives researchers and LLM agents independent control of simulation, experience and learning.</p>
    <div class="dex-actions">
      <a class="dex-button dex-button-primary" href="overview/learning-path/">Start here <span aria-hidden="true">↗</span></a>
    </div>
  </div>
  <figure class="dex-hero-media">
    <video controls playsinline preload="none" poster="_static/media/rizon-physx-v4.webp" aria-label="Rizon–Sharpa lift policy in PhysX simulation">
      <source src="_static/media/rizon-physx-v4.mp4" type="video/mp4">
      <a href="_static/media/rizon-physx-v4.mp4">Watch the Rizon–Sharpa lift</a>.
    </video>
    <figcaption><span>RIZON–SHARPA / LIFT</span><span>Learned policy · simulation footage</span></figcaption>
  </figure>
</section>
<nav class="dex-package-strip" aria-label="Framework layers">
  <a href="https://isaac-sim.github.io/IsaacLab/"><b>Isaac Lab <span aria-hidden="true">↗</span></b> Simulate the world</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/Fabrics/"><b>Fabrics <span aria-hidden="true">↗</span></b> Shape the motion</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/DexRL/"><b>DexRL <span aria-hidden="true">↗</span></b> Define the learning</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/Dex/"><b>Dex <span aria-hidden="true">↗</span></b> Build, train and deploy the task</a><i aria-hidden="true">→</i>
  <span aria-current="page"><b>DexScale</b> Run it at scale</span>
</nav>
```


```{raw} html
<div class="dex-capabilities" aria-label="What DexScale enables">
  <a href="dex-scale/guides/agent-workflows/"><span class="dex-eyebrow">01 / ITERATE</span><strong>Give agents an experiment loop</strong><span>Create, launch, inspect and evaluate with the same controls researchers use.</span><b>Agent workflows ↗</b></a>
  <a href="dex-scale/live_learner_modification/"><span class="dex-eyebrow">02 / REFINE</span><strong>Change a running experiment</strong><span>Apply supported training edits, replace collectors and keep compatible state.</span><b>Live modification ↗</b></a>
  <a href="dex-scale/elastic_learners/"><span class="dex-eyebrow">03 / SCALE</span><strong>Grow collection and learning</strong><span>Configure tasks, workers and learner cohorts across your GPU resources.</span><b>Elastic learners ↗</b></a>
</div>
```

## See the policies. Follow the workflow.

Dexterous manipulation and fleet operations from the project recordings.
Explore a skill, then follow the guide to the underlying workflow.

```{raw} html
<div class="dex-gallery">
  <figure>
    <video controls playsinline preload="none" poster="_static/media/rizon-physx-v4.webp" aria-label="Rizon arm with a Sharpa hand lifting an object in simulation">
      <source src="_static/media/rizon-physx-v4.mp4" type="video/mp4">
      <a href="_static/media/rizon-physx-v4.mp4">Watch Rizon–Sharpa lift</a>.
    </video>
    <figcaption><span class="dex-eyebrow">DEXTEROUS MANIPULATION</span><strong>Rizon–Sharpa Lift</strong><span>PhysX simulation · geometric fabric.</span><a href="dex-scale/guides/physics-cameras/">Configure physics and cameras ↗</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="_static/media/rizon-newton.webp" aria-label="Rizon–Sharpa lifting teacher in Newton simulation">
      <source src="_static/media/rizon-newton.mp4" type="video/mp4">
      <a href="_static/media/rizon-newton.mp4">Watch the Newton lift</a>.
    </video>
    <figcaption><span class="dex-eyebrow">DEXTEROUS MANIPULATION</span><strong>Rizon–Sharpa Lift · Newton</strong><span>Newton simulation · recorded teacher.</span><a href="dex-scale/tutorials/03_playing_policies/">Evaluate a learned policy ↗</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="_static/media/dashboard.webp" aria-label="DexScale fleet dashboard">
      <source src="_static/media/dashboard.mp4" type="video/mp4">
      <a href="_static/media/dashboard.mp4">Watch the fleet dashboard</a>.
    </video>
    <figcaption><span class="dex-eyebrow">OPERATIONS</span><strong>Fleet Dashboard</strong><span>Resources, jobs and policies.</span><a href="dex-scale/tutorials/11_dashboards/">Explore monitoring ↗</a></figcaption>
  </figure>
</div>
<p class="dex-media-note">Project demonstrations, recorded in simulation. The guides explain the workflows; the Ant quickstart is a separate installation check, not a recipe for reproducing these skills.</p>
```

## Your first result: a saved policy

Start with one GPU, one worker and **20 Ant PPO updates**. The walkthrough takes
you from a verified runtime to a completed run, a checkpoint and policy playback.
No W&B account is needed for this example.

```{raw} html
<nav aria-label="First experiment">
  <ol class="dex-learning-steps">
    <li><a href="dex-scale/getting-started/installation/"><span>01 / PREPARE</span><strong>Install the runtime</strong><small>Isaac Lab, native patch and packages</small></a></li>
    <li><a href="dex-scale/getting-started/first-run/#start-one-persistent-worker"><span>02 / START</span><strong>Bring a worker online</strong><small>Check readiness before launch</small></a></li>
    <li><a href="dex-scale/getting-started/first-run/#launch-and-follow-the-run"><span>03 / TRAIN</span><strong>Launch Ant PPO</strong><small>Watch the first learner update</small></a></li>
    <li><a href="dex-scale/tutorials/03_playing_policies/"><span>04 / EVALUATE</span><strong>Play your checkpoint</strong><small>Inspect behavior and keep the result</small></a></li>
  </ol>
</nav>
```

[Open the complete quickstart](getting-started/first-run.md) ·
[Browse the tutorial progression](tutorials/README.md) ·
[Keep the cheat sheet handy](reference/cheat-sheet.md)

## Independent components. One experiment.

**Isaac Lab** defines the environment. **DexRL** defines the learning.
**DexScale** runs the experiment: independent collectors, shared GPU storage,
learners and lifecycle controls. Each node owns its replay; learners synchronize
gradients across nodes.

```{figure} /assets/diagrams/node-runtime.svg
:alt: Independent simulation workers collect experience into node-local shared GPU storage. Learners read batches and publish policies; control requests coordinate their lifetimes.
:figclass: dex-diagram

Follow experience, policy updates and control requests through the runtime.
```

[Explore the architecture](/overview/architecture.md) ·
[Try the interactive data plane](concepts/data-plane.md) ·
[Understand what survives an intervention](guides/learner-lifecycle.md)

## Build your next experiment

::::{grid} 1 1 2 2
:gutter: 3
:class-container: dex-paths

:::{grid-item-card} Adapt the experiment to your task
:link: /dex-scale/tutorials/04_dextrah_local_training
:link-type: doc

Register a custom environment, select a DexRL recipe and verify a small run
before adding more workers.
+++
Custom-task tutorial →
:::

:::{grid-item-card} Combine tasks and experience sources
:link: /dex-scale/tutorials/08_multi_task_training
:link-type: doc

Configure compatible tasks around one learning policy, then inspect how
experience reaches the learner.
+++
Multi-task tutorial →
:::
::::

```{raw} html
<aside class="dex-contribute" aria-label="Project resources">
  <div><span class="dex-eyebrow">BUILD WITH DEXSCALE</span><h2>Make the next experiment yours.</h2><p>Read the implementation, try a tutorial and bring back a reproducible issue or improvement.</p></div>
  <div class="dex-actions"><a class="dex-button dex-button-primary" href="dex-scale/">Open the manual ↗</a></div>
</aside>
```

[Compatibility and validation](reference/compatibility.md).
Demonstration videos are bundled with this documentation.

```{toctree}
:hidden:
:maxdepth: 2
:caption: DexScale manual

dex-scale/index
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Framework overview

Start here <overview/learning-path>
Install the stack <overview/installation>
Architecture <overview/architecture>
Choose a workflow <overview/workflows>
Cheat sheets <overview/cheat-sheets>
```
