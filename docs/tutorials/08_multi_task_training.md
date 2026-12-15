# Multi-Task Training

**Train a single policy across multiple tasks simultaneously**

- **Duration**: 20 minutes
- **Level**: Intermediate
- **Prerequisites**: [Custom Tasks](04_dextrah_local_training.md), patched Isaac Lab, and the installed dex checkout (Newton workers need the contact fix in its `configs/train/README.md#newton-reposing-prerequisite`)
- **What you'll learn**: The multi-task config shape, per-worker physics, and policy evaluation

## Overview

Multi-task training shares one policy across multiple tasks. Each rollout worker
runs one task, and the learner receives experience from all workers. Tasks must
have compatible observation and action schemas.

No shipped config lists several tasks today; the shape below is the config contract.
A multi-task config lists several tasks in `tasks`; they cycle over workers in the
requested `rollout_gpus` order, `per_task_args` overrides one task's `task_args`, and
W&B reports each task under `Info/<task name>/*` (the learner's own per-task statistics
under `Info/<task name>/learner/*`) with `Info/*` combining them; a reserved task slot
that no task claims reports as `Info/task_N/*`.

The shipped `experiments/configs/dextrah_kuka_allegro_cotrain_ppo.py` uses the same
shared-learner machinery for one task on two physics backends: it trains the Kuka
Allegro lift teacher (`Dextrah-KukaAllegro-Pose-Lift-Program`) with 4,096 Newton
environments and 4,096 PhysX environments. Both workers use the visdex object
catalog and the same table jitter, so the backends differ only in physics. This is
a cotraining example, not a matched physics benchmark.

## Step 1: Start Workers

Start one persistent rollout worker on each GPU:

```bash
dex_scale serve --gpus 0:1 1:1
```

The same two GPUs host the DDP learner. Check worker readiness from another terminal:

```bash
dex_scale status
```

## Step 2: Inspect the Config

The config names one task and selects each worker slot's physics:

```python
tasks = ["Dextrah-KukaAllegro-Pose-Lift-Program"]
per_node = NodeConfig(
    rollout_gpus=["cuda:0", "cuda:1"],
    physics={"0:0": "newton_mjwarp", "1:0": "physx"},
    ...
)
```

The worker on GPU 0 runs Newton MJWarp and the worker on GPU 1 runs PhysX. The
task uses `learner="dex_rl", rollout="dex_rl"` and is registered by
`scripts/workflows/register_dex_tasks.py`.

| Field | Effect in this config |
|---|---|
| `tasks` | Runs the program lift task on every worker |
| `NodeConfig.physics` | Selects Newton MJWarp on slot `0:0` and PhysX on slot `1:0` |
| `task_args` | dex's lift teacher recipe, unchanged (`recipe_task_args(TEACHER)`) |
| `asset_trees` | The asset trees that recipe pins plus fabrics-sim's Kuka-Allegro trees, fetched at launch (`recipe_asset_roots(TEACHER)`, `fabrics_tree_roots(...)`) |
| `NodeConfig.learner_gpus` | Runs one learner rank on each GPU |
| `NodeConfig.replay_buffer` | Holds one 4,096-slot horizon per shard and requires local claims |
| `NodeConfig.learner_batch_slots` | Acquires 4,096 slots per learner rank |

Each shared update requires a horizon from both workers. Repeating a task in a
larger configuration gives it more workers; adjust storage capacity and learner
batches to match that configuration's collection geometry.

Physics and camera-renderer presets belong to worker slots in `NodeConfig`, not to
`per_task_args`. Leave `dex_scale launch --physics` unset: it would replace both
slot selections.

### Observation Schemas and Task Identity

A multi-task orchestrator supplies a one-hot `task_id` observation through the
DexRL rollout wrapper. The policy YAML decides whether to consume it.
`max_num_tasks` reserves the width, and `task_slots` can declare the task-to-slot
mapping used by every node and later collector. Checkpoints preserve that map;
use the [remote evaluation path](03_playing_policies.md) for task-conditioned
policies so playback restores the recorded identity.

A task admitted later with `dex_scale rollout add` can read asset trees the launch did
not declare: pass them as `--asset_trees '{"TREE": "hf://datasets/ORG/REPO@COMMIT/FOLDER"}'`.
They join the run's trees once the collector is admitted, and later checkpoints record
them. A tree the run already reads must keep its root, and multi-node runs accept only
the trees declared at launch.

This backend cotraining example lists one task, so it does not distinguish
physics engines with separate task IDs. Tasks that share training must still
agree on observation/action schemas and the learner configuration.

## Step 3: Launch

The installed sibling repositories must already be ready when using `--skip_setup`.
In the commands below, replace `YOUR_ENTITY` with your W&B username or team. The cotraining config's
entity placeholder is refused; `--set wandb=null` disables logging instead.

```bash
dex_scale launch experiments/configs/dextrah_kuka_allegro_cotrain_ppo.py \
    --servers localhost:9000 --skip_setup --set wandb.entity=YOUR_ENTITY
```

For a ten-update run at the same environment count:

```bash
dex_scale launch experiments/configs/dextrah_kuka_allegro_cotrain_ppo.py \
    --servers localhost:9000 --skip_setup --wait \
    --set wandb.entity=YOUR_ENTITY 'task_args={"algo_cfg.num_updates":10}'
```

## Step 4: Monitor

```bash
dex_scale status
dex_scale logs kuka_allegro_newton_physx_sync_ppo
```

The experiment has two rollout workers and 8,192 environments total. Both workers
run one task, so W&B reports them together under `Info/*`; the backends are not
reported separately.

## Step 5: Stop and Play

```bash
RUN_NAME='kuka_allegro_newton_physx_sync_ppo_ACTUAL_TIMESTAMP'
dex_scale stop "$RUN_NAME" --servers localhost:9000
```

Use the exact timestamped run name printed by launch. A bare experiment name
resolves to its active run, but refuses multiple active matches. If the bounded
run has already finished, continue with its saved checkpoint.

Play the shared policy on PhysX (the task's default physics):

```bash
python ../dex-rl/scripts/play.py --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --task_module dextrah.envs.kuka_allegro.lift.gym_setup \
    --checkpoint wandb:ENTITY/PROJECT/RUN_ID --num_envs 4
```

Playback examples assume a sibling`dex-rl` checkout. Replace `ENTITY/PROJECT/RUN_ID` with your W&B run, or pass a local checkpoint path. See [playback instructions](03_playing_policies.md).

For Newton playback, add the bare `physics=newton_mjwarp` token, which `play.py` forwards
to Isaac Lab's preset selector as at training:

```bash
python ../dex-rl/scripts/play.py --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --task_module dextrah.envs.kuka_allegro.lift.gym_setup \
    --checkpoint wandb:ENTITY/PROJECT/RUN_ID --num_envs 4 physics=newton_mjwarp
```

Keep ADR settings consistent with the evaluation you intend.

## Smaller Stage-Reuse Showcase

`experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py` runs 64 environments
per worker and ten PPO updates, with a 64-slot shard and 64-slot learner batch per
GPU. It runs the same program lift task on Newton (GPU 0) and PhysX (GPU 1).

With the same worker pool running, submit this command twice and wait for both
rollout scripts to finish between submissions:

```bash
dex_scale launch experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py \
    --servers localhost:9000 --skip_setup --wait
```

The first submission builds both simulations. Subsequent compatible submissions
reuse their stages and physics runtimes while constructing fresh environment
wrappers and learners. Add `--rollout_stage fresh` to compare full reconstruction.
Keep the worker pool alive between submissions.

## Next Steps

| What you want | Go to |
|---|---|
| Scale across machines | [Multi-Node Training](05_multi_node_training.md) |
| Deploy to OSMO | [Training on OSMO](07_training_on_osmo.md) |
| Play and evaluate policies | [Playing Policies](03_playing_policies.md) |
