# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Dex — single-node multi-learner teacher, rollouts + learners CORESIDENT.

One 4-GPU server: each GPU hosts a rollout worker AND a learner (rollout_gpus ==
learner_gpus), i.e. 4 rollouts + 4 learners coresident, 4096 envs per rollout
(16384 total). Four-way intra-node learner DDP keeps learner communication
inside this server; there is no cross-node NCCL traffic.

Usage (via dex_scale only — never raw osmo):
    dex_scale launch experiments/configs/dex_4r4l_coresident.py \
        --servers localhost:8000 --set wandb.entity=YOUR_ENTITY

Replace YOUR_ENTITY with your W&B username or team.
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    Dep,
    NodeConfig,
    WandbConfig,
)
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dex_4r4l_coresident",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=-1,
    master_port=8910,
    lifecycle="persistent",
    deps=[
        Dep(path="dex", branch="release/1.0.0"),
    ],
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    # Single node, 4 GPUs: rollout AND learner coresident on each GPU.
    per_node=[
        NodeConfig(
            rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            learner_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            replay_buffer=dict(
                capacity_slots=16384,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
                learner_read="zero_copy",  # zero_copy | copy_out
                stale_timeout_s=60,  # writer-death reclaim
            ),
            learner_batch_slots=4096,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
            rollout_policy_sync_strategy="auto",  # auto | alias | copy
            learner_inference_policy="shared",  # shared | frozen
            frozen_policy_publish="best_effort",  # best_effort | blocking
            p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
            envs_per_rollout=4096,
        ),
    ],
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            # The recipe's global minibatch split over the 4 learner ranks.
            "algo_cfg.minibatch_size": int(24576 / 4),
            "critic.minibatch_size": int(24576 / 4),
        },
    ),
    wandb=WandbConfig(
        project="dex_rl_benchmarks",
        entity="<your-wandb-entity>",
        description=(
            "Teacher PPO on Dextrah-KukaAllegro-Pose-Lift-Program; single-node, "
            "4 rollouts + 4 learners CORESIDENT, 4096 envs/rollout (16384 total)"
        ),
        tags=["ppo", "teacher", "dex", "baselines", "dex_scale",
              "dex_rl", "coresident", "single-node"],
        group="dex_scale_dex_rl_baselines_teacher",
    ),
)
