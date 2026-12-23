# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Dex (program lift task) — single-node training via dex_rl.

Runs dex's ``kuka_allegro_lift_teacher`` recipe (task, agent YAML and its
overrides) and states only what this experiment changes: the deep async buffer's
target-anchored surrogate. DAgger students train from ``dex_distill.py``.
Overrides use dex-rl-native prefixes (``algo_cfg.*``, ``policy.*``, ``env.*``).

Usage:
    dex_scale launch experiments/configs/dex.py --servers localhost:9000 --set wandb.entity=your_username_or_team
"""

from dex_scale.cluster.config import (
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dex",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl",
    rollout="dex_rl",  # algorithm-independent learner and rollout
    seed=-1,
    # Without these, ``dex_scale setup`` doesn't install dex
    # on the OSMO node → register_dex_tasks.py's import
    # fails silently → ``register_task("Dextrah-KukaAllegro-Pose-Lift-Program")``
    # falls through to dex-rl's bundled ``configs/`` (which has no
    # Dextrah entry) → gym.spec raises NameNotFound at env build time.
    # deps=[
    #     Dep(path="dex",   branch="release/1.1.0")
    # ],
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],  # local 2-GPU dev box; for OSMO 4-GPU use cuda:3
        replay_buffer={
            "capacity_slots": 81920,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
            "learner_read": "zero_copy",  # zero_copy | copy_out
            "stale_timeout_s": 30.0,  # writer-death reclaim
        },
        learner_batch_slots=4096,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
        rollout_policy_sync_strategy="copy",  # auto | alias | copy
        learner_inference_policy="frozen",  # shared | frozen
        frozen_policy_publish="blocking",  # best_effort | blocking
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
        envs_per_rollout=4096,
    ),
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            # Replay rules: PPO's REPLAY_DEFAULTS (dex_rl/algos/ppo/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            # Hard-snap target surrogate == the exact update-start anchor (fp32
            # pre-pass, no deepcopy): the ratio clips against the update-start policy.
            # NOTE: unlike behavior-anchored PPO it lacks the ratio->0 self-muting of
            # stale samples — for the deep async buffer here prefer the EMA target
            # (target_tau=0.95) or the decoupled surrogate's behave_weight_threshold
            # gate.
            "algo_cfg.policy_surrogate": "ppo_with_target",
            "algo_cfg.target_tau": 1.0,
            "algo_cfg.target_update_freq": 1,
            "algo_cfg.surrogate_clip": "standard",
            "algo_cfg.target_ratio_clip": 1e9,  # non-binding
        },
    ),
    wandb=WandbConfig(
        project="dex_rl_benchmarks",
        entity="<your-wandb-entity>",
        # Self-documenting run metadata — wandb.init notes/tags/group.
        # ``group`` is shared with the DDP variant
        # (dex_ddp.py) so single- vs multi-GPU PPO runs on
        # the same task cluster together in the wandb UI.
        description=("Teacher PPO on Dextrah-KukaAllegro-Pose-Lift-Program; FOUR rollout three learner collocated"),
        tags=["ppo", "teacher", "dex", "baselines", "dex_scale", "dex_rl"],
        group="dex_scale_dex_rl_baselines_teacher",
    ),
)
