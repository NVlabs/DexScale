# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Dex DDP — multi-node distributed training.

Usage:
    dex_scale launch experiments/configs/dex_ddp.py \
        --servers localhost:8002 localhost:8003 --set wandb.entity=your_username_or_team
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
    name="dex_ddp_4_nodes",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=-1,
    master_port=8910,
    lifecycle="persistent",
    deps=[Dep(path="dex", branch="release/1.0.0")],
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    # Per-node: list = one entry per server (node 0 on GPU 0, node 1 on GPU 1)
    per_node=[
        NodeConfig(
            rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            learner_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            envs_per_rollout=512,
            replay_buffer=dict(
                capacity_slots=2048,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
                learner_read="zero_copy",  # zero_copy | copy_out
                stale_timeout_s=60,  # writer-death reclaim
            ),
            learner_batch_slots=512,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
            rollout_policy_sync_strategy="auto",  # auto | alias | copy
            learner_inference_policy="shared",  # shared | frozen
            frozen_policy_publish="best_effort",  # best_effort | blocking
            p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
        )
        for _ in range(8)
    ],
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            "algo_cfg.minibatch_size": int(24576 / 4),
            "critic.minibatch_size": int(24576 / 4),
        },
    ),
    wandb=WandbConfig(
        project="dex_rl_benchmarks",
        entity="<your-wandb-entity>",
        # Same ``group`` as the single-node config so DDP and
        # single-node teacher PPO runs collapse together in the wandb
        # UI for easy side-by-side comparison.
        description=(
            "Teacher PPO on Dextrah-KukaAllegro-Pose-Lift-Program; EIGHT-node DDP "
            "(4096 envs/gpu, 4 rollouts each node) RDMA"
        ),
        tags=["ppo", "teacher", "dex", "baselines", "dex_scale", "dex_rl", "rdma"],
        group="dex_scale_dex_rl_baselines_teacher",
    ),
)
