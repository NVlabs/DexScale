# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Isaac Ant training — simple single-node baseline.

Usage:
    dex_scale launch experiments/configs/ant.py --servers localhost:9000 --set wandb.entity=your_username_or_team
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)

config = ExperimentConfig(
    name="ant_training",
    tasks=["Isaac-Ant-Direct"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,

    per_node=[NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=8192,
        physics="isaacsim_physx",
        # 10 rounds of capacity let rollout and learner overlap; FreeAfterUse
        # frees each round at its read, so the learner trains ~1 version behind
        # (a slower learner would fall further back). Retained-pool experiment:
        # LeastTrainedFirst × RecycleOldest × ReplayRatio(target=1.0, tolerance_rounds=1).
        replay_buffer=dict(
            capacity_slots=81920,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
            learner_read="zero_copy",  # zero_copy | copy_out
            stale_timeout_s=60,  # writer-death reclaim
        ),
        learner_batch_slots=8192,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
        rollout_policy_sync_strategy="copy",  # auto | alias | copy
        learner_inference_policy="frozen",  # shared | frozen
        frozen_policy_publish="blocking",  # best_effort | blocking
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
    )],

    task_args={
        "algorithm": "ppo",
        # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
        "algo_cfg.policy_surrogate": "ppo_with_target",
        "algo_cfg.target_tau": 1.0,
        "algo_cfg.target_update_freq": 1,
        "algo_cfg.surrogate_clip": "standard",
        "algo_cfg.target_ratio_clip": 1e9,  # non-binding
        "algo_cfg.lr_scheduler.kl_threshold": 0.016
    },

    wandb=WandbConfig(
        project="dex_rl",
        entity="<your-wandb-entity>",
    ),
)
