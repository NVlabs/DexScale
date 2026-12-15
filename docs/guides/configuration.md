# Configure an experiment

An experiment is a Python module that exports `config: ExperimentConfig`.
It describes the task and process layout. The CLI's `--servers` selects the
machines. DexRL's task YAML supplies algorithm and model settings.

Start from [the first-run example](../getting-started/first-run.md) or one of the
[shipped configurations](../reference/examples.md). The full
[field reference](../reference/configuration.md) is generated from the schema.

## Put each setting in its owning layer

| Concern | Where to set it | Example |
| --- | --- | --- |
| Experiment identity | `ExperimentConfig` | `name`, `seed`, `tasks`, `learner`, `rollout` |
| GPU layout and worker width | `NodeConfig` | `rollout_gpus`, `learner_gpus`, `envs_per_rollout` |
| Physical replay capacity and read mechanism | `NodeConfig.replay_buffer` | `capacity_slots`, `learner_read`, `claim_locality` |
| Whole-horizon batch size | `NodeConfig.learner_batch_slots` | Slots per learner rank |
| Algorithm and training settings | DexRL YAML, through `task_args` | `algorithm`, `algo_cfg.num_updates`, `algo_cfg.optimizer.lr` |
| Replay sampling, retention and pacing | DexRL `algo_cfg.replay` | `sampling`, `retention`, `flow_control`, `min_complete_slots` |
| Window layout | DexRL `buffer.window_mode` | `default`, `logical`, `trailing` |
| Physics and camera renderer | `NodeConfig` or named launch flags | `physics`, `camera_renderer` |
| Task environment overrides | `task_args` | `env.<field>` |
| Policy transport | `NodeConfig` | `learner_inference_policy`, `rollout_policy_sync_strategy` |

`NodeConfig.replay_buffer["window_mode"]` is rejected. Use
`task_args["buffer.window_mode"]`. Replay rules placed under
`NodeConfig.replay_buffer` are also rejected with their correct location named.

## Select the adapter and algorithm

```python
learner="dex_rl", rollout="dex_rl",
task_args={"algorithm": "ppo", "algo_cfg.num_updates": 500},
```

`learner` and `rollout` select independently registered implementations, both
`dex_rl` by default. `task_args["algorithm"]` selects the DexRL algorithm.
The former `agent` selector is rejected; custom implementations declare each
role explicitly. See [Python integration](../reference/python-api.md).

In a multi-task experiment, the first task names the learner, but the first
rollout to publish environment information supplies its YAML path. Use a shared
learning configuration and compatible observation/action schemas across tasks;
list order does not select a different task's learning recipe. See
[multi-task training](../tutorials/08_multi_task_training.md).
The [algorithm guide](algorithms.md) explains the available paths.

## Size replay in slots

One **slot** is one environment's horizon, not one transition. With `N`
environments per worker and horizon `T`:

```text
one worker fill       = N slots = N × T nominal transitions
one node round        = N × number_of_rollout_workers slots
one learner batch     = learner_batch_slots × T nominal transitions per rank
nominal pool capacity = capacity_slots × T transitions per node
```

Trailing fields add rows; models, snapshots, simulator state and learner copies
add memory beyond nominal replay payloads.

Capacity must be a positive multiple of the worker width. Whole-horizon batch
size must fit a learner shard and be a multiple or whole submultiple of a worker
fill; shard capacity must tile the corresponding miniblocks. Leave sufficient
capacity for concurrent writes and context. A geometry that tiles successfully
can still be incompatible with the selected flow control's startup requirements.

For PPO/DAgger, set `learner_batch_slots`. For window-consuming SAC/TD3, omit it
and set `algo_cfg.replay.min_complete_slots`, the per-shard intake threshold;
`algo_cfg.batch_size` determines each draw. The host validates this distinction
once the algorithm is known.

## Choose a layout

A single `NodeConfig` value supplies one layout. A list provides one entry for each
server, in `--servers` order. `config.world_size` reports the number of nodes
from the list or node-selection settings; it is distinct from the total number
of learner processes. Each node starts one learner rank per listed learner GPU.

An explicit `--servers` list determines the actual launched node count. For a
list-shaped `per_node`, fewer addresses use only the first layouts; more
addresses than layouts raises. Match both lists deliberately before launch:
the CLI does not require their lengths to be equal.

```python
per_node=NodeConfig(
    rollout_gpus=["cuda:0"],
    learner_gpus=["cuda:1"],
    envs_per_rollout=1024,
    replay_buffer={"capacity_slots": 4096, "learner_read": "copy_out"},
    learner_batch_slots=1024,
),
```

Start a simulator worker for each rollout slot; learner-only GPUs do not require
a worker. For multiple rollout workers on one GPU, the pool can create multiple
slots (`serve --gpus 0:2`), and the experiment's rollout list must request the
corresponding worker count. Learner GPU entries must be unique.

## Apply CLI overrides

For ordinary fields, `--set` accepts JSON values and dotted field paths:

```bash
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000 \
    --set seed=7 per_node.learner_gpus='["cuda:1"]' wandb=null
```

`task_args` is a flat mapping whose keys can themselves contain dots. Preserve
those keys by overriding the mapping with JSON:

```bash
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000 \
    --set 'task_args={"algo_cfg.num_updates":100,"algo_cfg.optimizer.lr":0.0003}'
```

Mappings merge recursively. A scalar, list or `null` replaces the previous
value. A dotted `per_node.<field>` override works when `per_node` is one object;
it does not index a list. For list-based layouts, edit the Python config or
replace the entire list. Changing an environment count also requires compatible
capacity, batch and minibatch settings.

Named launch flags `--physics`, `--enable_cameras` and `--rollout_stage` apply
**after** `--set` to every node. Omission preserves authored selections. See
[physics and cameras](physics-cameras.md).

## Seed provenance

`dex_scale_launch_config.yaml` records the authored experiment `seed`. The current
DexRL checkpoint writer omits `seed` from the reusable `configs/dex_rl_exp.yaml`.
When a W&B recovery bundle is written, its `nn/recovery.json` records the effective
learner seed. Preserve the launch record and any recovery metadata with the
checkpoint; do not assume older snapshots used the same metadata layout.

## Dependencies and paths

`deps` declares repositories to prepare on servers. `deps_root` defaults to
`$DEX_SCALE_DEPS_ROOT`, or `/dex_ws` if unset. An authored value replaces that
default; a CLI `--set deps_root=...` replaces the loaded value. An absolute
`Dep.path` bypasses the root.

For a local workspace:

```bash
export DEX_SCALE_DEPS_ROOT="$HOME/Development"
```

Server paths and worker paths are separate. Use the existing dependency setup
and [task registration workflow](../tutorials/04_dextrah_local_training.md)
for custom tasks. `--skip_setup` is appropriate only when the remote workspace
and task registration are already prepared.

## Logging and provenance

`wandb=None` or `--set wandb=null` disables W&B. To enable it, provide your own
`WandbConfig(project=..., entity=...)` and authenticate in the server environment.
The shipped larger experiments may name a team-specific project/entity.

The learner records resolved experiment selections in
`dex_scale_launch_config.yaml`; DexRL records its experiment in
`dex_rl_exp.yaml`. Preserve both. Uniform effective physics and renderer choices
also appear in the DexRL record for playback and evaluation. Mixed per-worker
choices require the dex-scale launch record; the DexRL snapshot does not encode
that placement map. See [compatibility](../reference/compatibility.md) for build identity.
