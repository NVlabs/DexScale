# Train a custom robot task

**Connect a robot task, its dependencies and its assets to an experiment.** This
walkthrough uses Dex's Kuka–Allegro lift task, with simulation on GPU 0 and
learning on GPU 1. The first run is bounded to ten PPO updates with W&B disabled.

## Before you begin

- Complete [the two-GPU Ant tutorial](02_first_training_ant.md) and keep its
  compatible runtime activated in both terminals.
- Install the `dex` and `fabrics-sim` repositories. This tutorial uses the public
  `nvidia/dex-assets` dataset for robot assets beyond the Ant
  quickstart; the launch preparation below fetches their pinned trees.
- Prepare compatible sibling dependency checkouts for the configuration helpers
  on the launcher as well as the GPU server. See [dependency paths](#deps).
- Use two GPUs with capacity for 4,096 robot environments on GPU 0 and the
  learner/replay allocation on GPU 1.

## What You'll Build

You will run a graph-based manipulation task with the DexRL learner and rollout,
inspect task registration and pinned assets, and evaluate the resulting
checkpoint. Ten updates check the integration; they do not establish a learned
lifting skill.

---

## Step 1: Start Worker Pool

```bash
# Terminal 1 — simulator on GPU 0; the learner uses GPU 1 at launch.
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

In terminal 2, wait for the worker and verify readiness:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale status --servers localhost:9000
```

---

## Step 2: Look at the Experiment Config

Use `experiments/configs/dex.py` as a reference. Save this minimal
local example as `experiments/configs/dextrah_tutorial.py`; dependency branches
and training settings in the shipped config may differ:

```python
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"  # in the dex checkout

config = ExperimentConfig(
    name="dex",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,

    deps=[
        Dep(path="dex", branch="release/1.0.0"),
        Dep(path="fabrics-sim", branch="release/1.0.0"),
    ],

    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],

    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=4096,
        replay_buffer=dict(capacity_slots=4096, learner_read="zero_copy", stale_timeout_s=60),
        learner_batch_slots=4096,
    ),

    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(TEACHER, {"algo_cfg.num_updates": 10}),

    wandb=None,
)
```

The first launch fetches those trees from the public `nvidia/dex-assets` Hugging Face
dataset into Hugging Face's cache (`HF_HUB_CACHE` can select its location); no token is required.
fabrics-sim installs the required Hub client. Later launches reuse cached files.

**What each section does:**

| Section | Purpose |
|---------|---------|
| `deps` | Git repos to checkout and add to sys.path |
| `rollout_setup_scripts` | Register tasks on rollout workers before training |
| `per_node` | GPU layout: 1 rollout GPU + 1 learner GPU |
| `asset_trees` | The commit-pinned asset trees the task reads: the recipe's pins plus fabrics-sim's trees (the robot's models and the fabric world's primitives), fetched at launch |
| `task_args` | Training hyperparameters: the dex recipe's settings with this run's overrides on top |

---

## Step 3: Launch Training

```bash
dex_scale launch experiments/configs/dextrah_tutorial.py --servers localhost:9000 --wait
```

Launch prepares the declared dependencies and setup scripts before training.
`--wait` then waits for the bounded run to exit and propagates its status. Use
`--skip_setup` on a later run only when those dependencies and setup are already
ready. Keep the exact timestamped run name printed by launch.

### Train longer after the setup check

Once the first run is complete and its checkpoint plays, start a separate trial
with a larger budget:

```bash
dex_scale launch experiments/configs/dextrah_tutorial.py --servers localhost:9000 \
    --set 'task_args={"algo_cfg.num_updates":500}'
```

This starts new training; it does not restore the first checkpoint. Enable W&B
explicitly with a project and entity you can access if you want remote logging.

---

## Step 4: Monitor

```bash
dex_scale status --servers localhost:9000
```

While active, expect one rollout worker running
`Dextrah-KukaAllegro-Pose-Lift-Program` with 4,096 environments. A completed
ten-update run may already have released that worker; inspect its artifacts
instead of expecting it to remain active.

View training output and errors using the full `Run name:` printed by launch.
The experiment name `dex` selects its newest active run (otherwise its newest
completed run); it does not match other `dex*` or `dextrah_*` experiment names:

```bash
RUN_NAME='dex_ACTUAL_TIMESTAMP'
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
```

---

## Step 5: Evaluate the checkpoint

On the host with the saved run directory and matching runtime, select the
checkpoint from clean budget completion. These commands assume a sibling
DexRL checkout:

```bash
CHECKPOINT_NAME=$(cat "logs/experiments/$RUN_NAME/nn/final_checkpoint.txt")
python ../dex-rl/scripts/play.py --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --task_module dextrah.envs.kuka_allegro.lift.gym_setup \
    --checkpoint "logs/experiments/$RUN_NAME/nn/$CHECKPOINT_NAME" \
    --gpu 1 --num_envs 4 --num_episodes 5 --max_steps 20000
```

Match the recorded physics/backend settings if you changed them. If the completion
marker is absent, inspect the run's logs before selecting a recovery checkpoint.
See [policy evaluation](03_playing_policies.md) for visualization and comparison
conditions.

For an active longer trial that you want to end early, use its exact run name:

```bash
dex_scale stop "$RUN_NAME" --servers localhost:9000
```

Confirm cleanup before using the learner's GPU for evaluation. Ctrl+C in the
service terminal releases the worker pool when finished.

---

## Scaling to Multi-GPU

For multiple nodes, declare one `NodeConfig` entry per server as shown in
[Tutorial 5](05_multi_node_training.md). The shipped DDP config may request more
than two nodes; match its layout list to the selected servers before launch:

```bash
# A two-entry NodeConfig list (see Tutorial 5)
dex_scale launch experiments/configs/dextrah_tutorial_ddp.py \
    --servers localhost:9000 localhost:9001
```

Or scale the single-node config with overrides:

```bash
# 4 GPUs: 3 rollout + 1 learner
dex_scale launch experiments/configs/dextrah_tutorial.py --servers localhost:9000 \
    --set per_node.rollout_gpus='["cuda:0","cuda:1","cuda:2"]' \
          per_node.learner_gpus='["cuda:3"]' \
          per_node.envs_per_rollout=64 \
          per_node.replay_buffer.capacity_slots=192 per_node.learner_batch_slots=192 \
          'task_args={"algo_cfg.minibatch_size":1024,"critic.minibatch_size":1024}'
```

This produces 192 active environments (`3 × 64`). Capacity is in slots, separate
from that active environment count; the example stores one round and reduces
the algorithm/critic minibatches for that smaller training batch. Recheck these
sizes if you change the task's rollout horizon or sequence length.

---

## Understanding the Config

### Deps

```python
deps=[
    Dep(path="dex", branch="release/1.0.0"),
    Dep(path="fabrics-sim", branch="release/1.0.0"),
],
```

The `dex` checkout is the Dex task repository, and `fabrics-sim` is the
fabrics repository.
Keep the checkout directory named `dex`; its Python package remains `dextrah`.

Dep paths are relative to `deps_root`, which defaults to `DEX_SCALE_DEPS_ROOT`
when set, otherwise `/dex_ws`. The paths are resolved on the servers running
the setup. For local workers, select a writable directory if `/dex_ws` is not
available to that user.

**Recommended (one-time setup)** — set the env var in your shell rc:

```bash
echo 'export DEX_SCALE_DEPS_ROOT=$HOME/Development' >> ~/.bashrc
source ~/.bashrc
```

Every `dex_scale launch` then resolves deps under `$HOME/Development/<dep-path>`.

**Per-launch override** (if you don't want to set the env var):

```bash
dex_scale launch config.py --servers localhost:9000 \
    --set deps_root="$HOME/Development"
```


### Setup Scripts

```python
rollout_setup_scripts=[
    "scripts/workflows/register_dex_tasks.py",
],
```

Run on all rollout workers before training starts. Without them, workers can't create Dextrah environments.

### Task Args

```python
task_args={
    "algorithm": "ppo",
    "algo_cfg.minibatch_size": 24576,
    "critic.minibatch_size": 24576,
}
```

Passed as overrides to the dex-rl YAML. Environment args (`env.*`) configure the
simulation; `algo_cfg.*`, `policy.*` and `critic.*` configure learning. To override
a dotted key from `dex_scale`, pass a flat JSON mapping, for example
`--set 'task_args={"algo_cfg.num_updates":20}'`.

---

## Cleanup

```bash
dex_scale cleanup experiments/configs/dextrah_tutorial.py --servers localhost:9000
```

Removes added paths and unloads modules. Workers stay alive for the next experiment.

---

## Common Issues

**"Environment not found"** — Setup scripts didn't run. Run `dex_scale setup` first.

**GPU out of memory** — Reduce `envs_per_rollout` for simulation memory or
`replay_buffer.capacity_slots` for buffer memory. Keep capacity divisible by the
worker size and large enough for each rank's `learner_batch_slots`.

**"No module named dextrah"** — The dex dependency is not installed. Run `dex_scale setup`.

---

## Next Steps

| What you want | Go to |
|---------------|-------|
| Train multiple tasks at once | [Tutorial 6: Multi-Task Training](08_multi_task_training.md) |
| Scale across machines (DDP) | [Tutorial 7: Multi-Node Training](05_multi_node_training.md) |
| Deploy to OSMO cluster | [Tutorial 8: OSMO Deployment](07_training_on_osmo.md) |
