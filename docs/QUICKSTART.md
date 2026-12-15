---
orphan: true
---

# Quick start

Complete [runtime installation](getting-started/installation.md) first. Persistent
workers need the matching native Isaac Lab patch, including for fresh stages.
Run commands from the dex-scale checkout in the activated GPU environment.

## Start a worker pool

In terminal 1, leave one simulator worker running on GPU 0:

```bash
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

## Launch, inspect and stop

In terminal 2:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000
dex_scale logs ant_quickstart --servers localhost:9000 --tail 100
dex_scale status --servers localhost:9000
```

The example uses one GPU for rollout and learning, 1,024 environments, 20 updates
and no W&B account. See [the full walkthrough](getting-started/first-run.md) for
expected progress, checkpoints and evaluation. To stop early:

```bash
dex_scale stop ant_quickstart --servers localhost:9000
```

The worker pool remains available. Stop it with Ctrl+C in terminal 1 when done.

## Continue

| Task | Guide |
| --- | --- |
| Configure algorithms, replay and GPU layout | [Experiment configuration](guides/configuration.md) |
| Select physics and camera rendering | [Physics and cameras](guides/physics-cameras.md) |
| Keep rollout environments loaded while replacing the learner | [Learner lifecycle](guides/learner-lifecycle.md) |
| Reuse a simulator between experiments | [Simulation reuse](learner_lifecycle_design.md#reusing-a-simulation-between-rollout-scripts) |
| Choose replay layout | [Window modes](replay_windows.md) |
| Find runnable variants | [Example catalog](reference/examples.md) |
| Extend the runtime | [Python integration](reference/python-api.md) |
| Diagnose a failure | [Troubleshooting](guides/troubleshooting.md) |

All options are listed in the [CLI reference](cli_reference.md).
