# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Asynchronous behavior-anchored PPO for the Kuka Allegro program lift teacher.

Uses dex's ``kuka_allegro_lift_teacher`` recipe with one policy and critic epoch
per update and the default ``policy_surrogate=ppo``. Four rollout workers feed
a single learner on cuda:3, collocated with one worker on a four-GPU node.
The replay capacity holds five rounds of the 16384 total environments; frozen
inference and best-effort publication let collection proceed asynchronously.

Replace YOUR_ENTITY with your W&B username or team:
    dex_scale launch experiments/configs/dextrah_async_vanilla_ppo.py \\
        --servers <server> --set wandb.entity=YOUR_ENTITY
"""

from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig, WandbConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dextrah_async_vanilla_ppo",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=-1,                                # random per-rollout

    deps=[Dep(path="dex", branch="release/1.0.0")],
    rollout_setup_scripts=["scripts/workflows/register_dex_tasks.py"],

    # 4 rollout workers + a single learner on cuda:3 (collocated with rollout 3).
    per_node=[NodeConfig(
        rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
        learner_gpus=["cuda:3"],
        envs_per_rollout=4096,
        replay_buffer=dict(
            capacity_slots=81920,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
            learner_read="zero_copy",  # zero_copy | copy_out
            stale_timeout_s=30.0,  # writer-death reclaim
        ),
        learner_batch_slots=12288,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
        rollout_policy_sync_strategy="auto",  # auto | alias | copy
        learner_inference_policy="frozen",
        frozen_policy_publish="best_effort",)],
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)

    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            "algo_cfg.num_epochs": 1,
            "critic.num_epochs": 1,
        },
    ),
    wandb=WandbConfig(
        project="dex_scale_examples",
        entity="<your-wandb-entity>",
        description="Behavior-anchored PPO with asynchronous collection and a deep replay buffer for the lift teacher.",
        tags=["ppo", "teacher", "dex", "async"],
    ),
)
