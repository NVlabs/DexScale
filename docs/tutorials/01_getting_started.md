---
orphan: true
---

# Getting started

The first-run walkthrough now lives in the website's **Get started** section.
Use these guides in order:

1. [Choose a workflow](../getting-started/workflows.md): standalone DexRL or
   independent rollout/learner processes under DexScale.
2. [Install the runtime](../getting-started/installation.md): compatible simulator
   environment, the required native Isaac Lab patch and companion packages.
3. [Run your first experiment](../getting-started/first-run.md): a single-GPU Ant
   PPO pipeline check with a small explicit budget and W&B disabled.
4. [Train Ant](02_first_training_ant.md): use the larger shipped experiment,
   logging and checkpoints.
5. [Play and evaluate](03_playing_policies.md): choose checkpoints and evaluate
   with a compatible runtime.

Worker startup and asset loading can take several minutes. The short first-run
budget verifies the pipeline; it does not establish policy convergence or a
hardware-independent runtime.

Use [troubleshooting](../guides/troubleshooting.md) for startup errors and the
[configuration guide](../guides/configuration.md) before changing replay geometry.
