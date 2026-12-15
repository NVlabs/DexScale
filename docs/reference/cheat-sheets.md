# Cheat sheets

Keep the sheet for your current execution host beside the terminal. Each lists
the working directory, commands and settings for that package. Start with
[installation](/overview/installation.md) and the
[tutorial path](/overview/learning-path.md) if this is your first run.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} DexRL cheat sheet
:link: /dex-rl/cheat-sheet
:link-type: doc

Train locally, override learning settings, evaluate an exact checkpoint and
continue saved training. Commands run from the DexRL checkout.
+++
Open the learning cheat sheet →
:::

:::{grid-item-card} DexScale cheat sheet
:link: /dex-scale/reference/cheat-sheet
:link-type: doc

Start workers, launch and inspect experiments, evaluate a policy and operate
the learner cohort. Commands identify the server and experiment explicitly.
+++
Open the runtime cheat sheet →
:::
::::

## Know where a setting belongs

| Change | Owner | Look it up |
| --- | --- | --- |
| Task observations, rewards and actions | Isaac Lab task / task package | [Architecture](/overview/architecture.md) and [custom tasks](/dex-scale/tutorials/04_dextrah_local_training.md) |
| Algorithm, policy graph, optimizer | DexRL configuration | [DexRL configuration](/dex-rl/configuration.md) |
| Replay semantics and window declarations | DexRL algorithms and replay rules | [Replay and checkpoints](/dex-rl/replay-and-checkpoints.md) |
| Worker/learner placement and shared capacity | DexScale experiment / `NodeConfig` | [Experiment configuration](/dex-scale/reference/configuration.md) |
| Physics and camera selection per worker | DexScale routes selections to Isaac Lab's task presets | [Physics and cameras](/dex-scale/guides/physics-cameras.md) |
| Learner replacement or simulation reuse | DexScale lifecycle operations | [Learner lifecycle](/dex-scale/guides/learner-lifecycle.md) |

## Translate a local experiment

[Choose a workflow](/overview/workflows.md#move-an-experiment-to-dexscale) maps
task names, algorithm selection, environment counts, budgets and replay settings
from a local DexRL run to a DexScale experiment. Start from that mapping when
moving a recipe between hosts; worker count and collection schedule can change
batch composition and policy lag.

## Full references

- **DexRL:** [CLI and Python contracts](/dex-rl/reference.md),
  [algorithms](/dex-rl/algorithms.md), [extension guide](/dex-rl/extending.md).
- **DexScale:** [CLI](/dex-scale/cli_reference.md),
  [experiment fields](/dex-scale/reference/configuration.md),
  [Python integration](/dex-scale/reference/python-api.md).

The full references define supported arguments and interfaces. Cheat sheets
collect common procedures without replacing task-specific prerequisites.
