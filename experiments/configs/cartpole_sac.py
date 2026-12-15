# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Isaac Cartpole SAC — the per-draw (off-policy) path under dex_scale.

The learner never acquires whole rounds: SAC's update() draws batch_size
transitions per gradient step from a retained pool the rollout keeps filling.

Usage:
    dex_scale launch experiments/configs/cartpole_sac.py --servers localhost:9000 --set wandb.entity=your_username_or_team
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)

config = ExperimentConfig(
    name="cartpole_sac",
    tasks=["Isaac-Cartpole-Direct"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,

    per_node=[NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=256,
        physics="isaacsim_physx",
        # 64 rounds × 256 envs × T=4 = 65,536 transitions resident; the ring
        # recycles the oldest read round when a writer needs space.
        replay_buffer=dict(
            capacity_slots=16384,  # slots; a multiple of envs_per_rollout
            learner_read="copy_out",  # zero_copy | copy_out
            stale_timeout_s=60,  # writer-death reclaim
        ),
        # No learner_batch_slots: a per-draw algorithm reads algo_cfg.batch_size
        # transitions per gradient step, gated by algo_cfg.replay.min_complete_slots.
        rollout_policy_sync_strategy="auto",  # auto | alias | copy
        learner_inference_policy="shared",  # shared | frozen
        frozen_policy_publish="best_effort",  # best_effort | blocking
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
    )],

    task_args={
        "algorithm": "sac",
        # Replay rules: SAC's REPLAY_DEFAULTS (dex_rl/algos/off_policy/algo.py) apply; min_complete_slots has no default.
        "algo_cfg.replay.min_complete_slots": 1280,  # complete slots before the first draw = 5 rounds of 256 envs = 5120 transitions at T=4
    },

    wandb=WandbConfig(
        project="dex_rl",
        entity="<your-wandb-entity>",
    ),
)
