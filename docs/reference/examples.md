# Example experiments

Use the Python file as the source of the current operating settings. Most
research examples require more resources than the first-run config, and some
name organization-specific repositories, datasets, checkpoints or W&B accounts.
Review those values before launch.

## Built-in Isaac Lab tasks

| Example | Purpose | Layout notes |
| --- | --- | --- |
| [ant_quickstart.py](../../experiments/configs/ant_quickstart.py) | Small Ant PPO pipeline check | One shared GPU, 1,024 environments, 20 updates, W&B disabled |
| [ant.py](../../experiments/configs/ant.py) | Larger Ant PPO experiment | Separate rollout/learner GPUs; explicit surrogate and policy-sharing settings |
| [ant_sac.py](../../experiments/configs/ant_sac.py) | SAC with the task's logical windows | One learner shard per node |
| [ant_td3.py](../../experiments/configs/ant_td3.py) | TD3 with the task's logical windows | One learner shard per node |
| [ant_sac_trailing.py](../../experiments/configs/ant_sac_trailing.py) | Ant SAC with selective future rows | Explicit trailing override |
| [ant_td3_trailing.py](../../experiments/configs/ant_td3_trailing.py) | Ant TD3 with selective future rows | Explicit trailing override |
| [cartpole_sac.py](../../experiments/configs/cartpole_sac.py) | Cartpole off-policy example | Inspect its own task YAML and operating settings |
| [shadow_hand_sac.py](../../experiments/configs/shadow_hand_sac.py) | State-based Shadow Hand SAC | Inherits the off-policy window layout |
| [shadow_hand_td3.py](../../experiments/configs/shadow_hand_td3.py) | State-based Shadow Hand TD3 | Inherits the off-policy window layout |
| [shadow_hand_sac_trailing_ddp.py](../../experiments/configs/shadow_hand_sac_trailing_ddp.py) | Trailing windows with distributed learners | Review its node and shard geometry |
| [shadow_hand_vision.py](../../experiments/configs/shadow_hand_vision.py) | Shadow Hand with visual observations | Camera runtime and task assets required |

## Dextrah tasks

| Example | Purpose |
| --- | --- |
| [dex.py](../../experiments/configs/dex.py) | State-based task training with external dependencies |
| [dex_ddp.py](../../experiments/configs/dex_ddp.py) | Multiple-node learner configuration |
| [dex_distill.py](../../experiments/configs/dex_distill.py) | Teacher-to-student DAgger distillation |
| [dex_distill_ddp.py](../../experiments/configs/dex_distill_ddp.py) | Distributed distillation |
| [dextrah_kuka_allegro_newton_reuse.py](../../experiments/configs/dextrah_kuka_allegro_newton_reuse.py) | Small persistent Newton stage demonstration |
| [dextrah_kuka_allegro_cotrain_reuse.py](../../experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py) | Persistent cotraining of one task on Newton and PhysX |

The [configuration directory](../../experiments/configs/README.md) contains
additional colocated and task-specific variants. These are runnable
experiment definitions with their own prerequisites, not a matrix promising
equal reward or throughput.

## Adapt an example

Copy the selected file to your own experiment path. Set a distinct name, adjust
every node's devices to the server topology, and use your own logging project
or `wandb=None`. Keep worker width, capacity and batch geometry consistent.

For a first check, lower `algo_cfg.num_updates` through the
[supported override path](../guides/configuration.md#apply-cli-overrides).
Lowering the budget does not reduce initialization cost or replay capacity.
Test changed replay layouts as separate experiments; historical rewards for an
older layout do not validate the new one.
