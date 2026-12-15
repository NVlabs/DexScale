# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Shadow Hand Vision (Isaac-Reorient-Cube-Shadow-Camera-Direct) — local testing.

Uses IsaacLab's ``ShadowHandVisionEnv`` with a ``TiledCamera``. PPO via dex_rl.
The dex_rl PPO config lives in
``dex-rl/configs/shadow_hand_vision/dex_rl_ppo_cfg.yaml`` (translated from
upstream's ``rl_games_ppo_vision_cfg.yaml``); ``configs/__init__.py`` auto-
attaches it to the task spec on import, so this launch needs no extra setup
scripts.

Usage:
    # Worker pool must be launched with --enable_cameras for TiledCamera.
    python -m dex_scale serve --gpus 0:1 1:1 --enable_cameras

    dex_scale launch experiments/configs/shadow_hand_vision.py --servers localhost:9000 --set wandb.entity=your_username_or_team

Tuning:
    Scale ``algo_cfg.minibatch_size`` and ``critic.minibatch_size``
    together with ``total_envs`` × ``rollout_horizon``. Upstream's 19600
    assumes ~1225 envs × 64 horizon; here we shrink to 128 envs.
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)

config = ExperimentConfig(
    name="shadow_hand_vision_local",
    tasks=["Isaac-Reorient-Cube-Shadow-Camera-Direct"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,

    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        replay_buffer=dict(
            capacity_slots=128,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
            learner_read="zero_copy",  # zero_copy | copy_out
            stale_timeout_s=60,  # writer-death reclaim
        ),
        learner_batch_slots=128,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
        rollout_policy_sync_strategy="auto",  # auto | alias | copy
        learner_inference_policy="shared",  # shared | frozen
        frozen_policy_publish="best_effort",  # best_effort | blocking
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
        envs_per_rollout=128,
        physics="isaacsim_physx",
    ),

    task_args={
        # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
        # rollout_horizon=64 × num_envs=128 = 8192 samples/rollout.
        # Pick batch/minibatch that divides cleanly into that.
        "algo_cfg.minibatch_size": 2048,
        "critic.minibatch_size": 2048,
    },

    wandb=WandbConfig(
        project="dex_rl",
        entity="<your-wandb-entity>",
        description="Shadow Hand Vision PPO, local 2-GPU smoke test (128 envs)",
        tags=["ppo", "shadow-hand", "vision", "local", "dex_scale", "dex_rl"],
    ),
)
