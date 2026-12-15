# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct TD3 — the per-draw (off-policy) path under dex_scale.

The learner never acquires whole rounds: TD3's update() draws batch_size
transitions per gradient step from a retained pool the rollout keeps filling.
Same knobs the standalone dex-rl td3 config ships; dex_scale only hosts the
pool and the rollout/learner split.

Usage:
    dex_scale launch experiments/configs/shadow_hand_td3.py --servers localhost:9000 --set wandb.entity=your_username_or_team
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)

config = ExperimentConfig(
    name="shadow_hand_td3",
    tasks=["IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,

    per_node=[NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=8192,
        physics="isaacsim_physx",
        # 524288 slots = 64 rounds of 8192 envs at T=1 (the dex-rl YAML collects one
        # step per round, as its operating point was measured); the ring recycles
        # the oldest read round when a writer needs space.
        replay_buffer=dict(
            capacity_slots=524288,  # slots; a multiple of envs_per_rollout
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
        "algorithm": "td3",
        # Replay rules: TD3's REPLAY_DEFAULTS (dex_rl/algos/off_policy/algo.py) apply; min_complete_slots has no default.
        # 196608 = 24 rounds of 8192 envs at T=1 (the same transitions as 6 rounds at T=4);
        # clears the (n_step+1)*envs draw floor (td3 n_step=3).
        "algo_cfg.replay.min_complete_slots": 196608,
    },

    wandb=WandbConfig(
        project="dex_rl",
        entity="<your-wandb-entity>",
    ),
)
