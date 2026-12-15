# Evaluate a trained policy

**Connect a saved checkpoint to behavior you can inspect.** Load the result of an
Ant tutorial, run a bounded evaluation, then keep the checkpoint and evaluation
conditions together. This is the same DexRL player used for local training and
DexScale-trained checkpoints.

| Start with | You will do | Keep at the end |
| --- | --- | --- |
| A saved checkpoint and its run configuration | Select the exact weights, match the task/backend and evaluate | Checkpoint path, playback command and episode summary |

## Before you begin

Complete [your first experiment](../getting-started/first-run.md) or the
[two-GPU Ant tutorial](02_first_training_ant.md). Use the matching installed
runtime and run the commands below from the DexScale checkout, with DexRL
installed from a sibling `../dex-rl` checkout.

Evaluation needs a GPU with room for the simulator and policy. After the two-GPU
Ant run finishes, GPU 1 is available for playback; use `--gpu 1`. For a one-GPU
setup, stop the idle worker pool with Ctrl+C in its service terminal if you need
to release its retained simulator allocations. The saved run remains on disk.

## 1. Select the exact checkpoint

Use the timestamped run name from the training launch. The following example
selects the checkpoint written at clean budget completion:

```bash
RUN_NAME='ant_quickstart_ACTUAL_TIMESTAMP'
CHECKPOINT_NAME=$(cat "logs/experiments/$RUN_NAME/nn/final_checkpoint.txt")
CHECKPOINT="logs/experiments/$RUN_NAME/nn/$CHECKPOINT_NAME"
ls "$CHECKPOINT"
```

For the two-GPU tutorial, use its `ant_training_…` run name instead. Run these
commands on the machine holding the artifacts. Keep the checkpoint attachments,
`configs/dex_rl_exp.yaml` and the launch configuration with the weights.

If `final_checkpoint.txt` is absent, inspect the run's logs and exit status. An
early-stopped or failed run can have a recovery checkpoint without a completion
marker. To inspect one deliberately, set `CHECKPOINT` to that file's exact path;
do not treat its existence as evidence that the training budget finished.

## 2. Run a bounded evaluation

```bash
python ../dex-rl/scripts/play.py \
    --task Isaac-Ant-Direct \
    --checkpoint "$CHECKPOINT" \
    --gpu 0 --num_envs 4 --num_episodes 20 --max_steps 20000 \
    physics=isaacsim_physx
```

The Ant tutorials explicitly select `isaacsim_physx`, so playback does too.
New runs record uniform collector physics and renderer selections in the saved
`dex_rl_exp.yaml` task overrides. For older runs or mixed selections, inspect
`dex_scale_launch_config.yaml` and choose the intended worker's settings explicitly.
Use the registered task that produced the checkpoint. Camera renderers also need
[a camera-capable playback worker](../guides/physics-cameras.md).

**Check:** the player reports the selected checkpoint and task, loads the saved
policy architecture and prints an evaluation summary. It stops at the episode
limit or transition limit, whichever is reached first. A 20-update setup policy
may perform poorly; successful playback establishes that the saved policy can
be reconstructed and evaluated.

| Control | Meaning in this example |
| --- | --- |
| `--num_envs 4` | Four parallel evaluation environments |
| `--num_episodes 20` | Stop after collecting the requested completed episodes |
| `--max_steps 20000` | Cap total environment transitions across the batch: at most 5,000 vector steps with four environments |
| `--gpu 0` | Use GPU 0; choose an available device on the playback host |
| `physics=isaacsim_physx` | Match the backend authored in the Ant tutorials |

If the transition cap arrives before enough episodes finish, report the actual
completed-episode count. Increase the bound deliberately when you need a larger
evaluation sample.

## 3. Inspect the robot and compare results

For an interactive Kit viewer, add `--viz kit` in a runtime with a display:

```bash
python ../dex-rl/scripts/play.py \
    --task Isaac-Ant-Direct \
    --checkpoint "$CHECKPOINT" \
    --gpu 0 --num_envs 4 --num_episodes 20 --max_steps 20000 \
    --viz kit physics=isaacsim_physx
```

Keep a bounded evaluation for unattended runs. Isaac Lab 3 selects viewers
through `--viz`; there is no `--headless` CLI flag.

For a policy comparison, run both checkpoints under the same task, environment
settings, backend and evaluation limits. Save the exact command and actual
completed-episode count with each result. Inspect failure behavior and task
success alongside return; reward changes can make raw scores incomparable.
A short visual inspection helps identify failures, but it does not establish a
statistically reliable improvement.

## Evaluate a robot task or shared policy

For Dextrah, import the task's registration module and request a metric that
its environment reports:

```bash
python ../dex-rl/scripts/play.py \
    --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --task_module dextrah.envs.kuka_allegro.lift.gym_setup \
    --checkpoint /absolute/path/to/checkpoint.pth \
    --num_envs 4 --num_episodes 20 --max_steps 20000 \
    --track in_success_region
```

This needs the task package, assets and matching runtime described in
[custom task setup](04_dextrah_local_training.md). Select the checkpoint's task
and preserve its observation schema. `--track KEY ...` reports selected
metrics provided by that environment; it does not add a success definition.

For a DexScale checkpoint whose policy uses `task_id`, use remote evaluation or
the dashboard [Policy Player](11_dashboards.md). They restore the selected
task's slot from the checkpoint's `extra_state.task_slots` and the reserved
one-hot width from `policy.obs_specs.task_id.shape` in the saved
`configs/dex_rl_exp.yaml`. Missing or inconsistent metadata is rejected before
building the environment. Recording uses the same task-identity path.

Recorded-revision playback in this release requires the task repository to be
recorded as `dex`. Older runs recorded as `dextrah` or `dextrah-unified` are
rejected rather than silently renamed. Replay them in the run's recorded
workspace, including its original DexScale recorder revision.

Evaluate each intended task explicitly; one playback invocation evaluates one
selected task. The native player has no `--task_index` or `--max_num_tasks`
options and does not reconstruct custom task conditioning from those flags.

## Retrieve a remote checkpoint

### From W&B

```bash
python ../dex-rl/scripts/play.py \
    --task Isaac-Ant-Direct \
    --checkpoint wandb:ENTITY/PROJECT/RUN_ID \
    --num_envs 4 --num_episodes 20 --max_steps 20000 \
    physics=isaacsim_physx
```

Replace `ENTITY/PROJECT/RUN_ID` with the recorded training run and authenticate
in an environment with access to it. The resolver selects the latest checkpoint
by default; add `--best` to request the best checkpoint recorded by training.
A training-selected best checkpoint is not a separate evaluation result. For a
repeatable comparison, retain the resolved file and its exact path instead of
relying on a latest selector that may change as training continues.

### From an OSMO-backed server

DexScale's `checkpoint_pull` helper transfers a named checkpoint from an OSMO
pod through storage named by `--uri`, which both the pod's and your OSMO
credentials must be able to write and read. It requires the workflow and that
storage access for the deployment; it is not a generic file-transfer command
for any server.

```bash
dex_scale server checkpoint_pull HOST:PORT ACTUAL_RUN_NAME ./evaluation-checkpoint \
    --checkpoint_name ACTUAL_CHECKPOINT.pth --uri s3://BUCKET/checkpoint_pulls
```

Use the exact run and checkpoint filenames shown on the server. The command's
default filename is task-specific, so select the file explicitly. It transfers
that file; copy any required sidecars and saved configuration as well. For other
remote hosts, copy the run artifacts with the file-transfer tools available in
your environment and pass the resulting local checkpoint path to DexRL.

## Continue

Try [editing PPO settings while the experiment runs](16_live_experiment.md), or
use the [policy library](15_policy_library.md) to keep a reference to a policy
stored in W&B. [Monitoring](09_monitoring_experiments.md) explains logs, remote
artifacts and training completion checks.
