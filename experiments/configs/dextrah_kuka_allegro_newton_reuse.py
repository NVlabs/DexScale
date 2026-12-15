# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Local 64-environment Newton persistence showcase, ten PPO updates per run.

Runs the program lift task on Newton MJWarp (``NodeConfig.physics``). Requires the
patched Isaac Lab and the installed sibling dex checkout; Newton needs
the contact fix described in its ``configs/train/README.md#newton-reposing-prerequisite``.
Leave --physics unset: it would replace the Newton selection.
Leave --enable_cameras unset; this is a state-only task with separate GL visualization.

Start the persistent worker once:
    dex_scale serve --gpus 0:1 --viz 0:0:newton_gl

Submit this command twice, waiting for each rollout script to finish:
    dex_scale launch experiments/configs/dextrah_kuka_allegro_newton_reuse.py \\
        --servers localhost:9000 --skip_setup --wait

The first submission builds the simulation. Later compatible submissions keep
its stage, Newton physics graph and GL window while rebuilding env/policy state.
Append --rollout_stage fresh to compare a full rebuild. Do not use
--shutdown_on_exit: the worker must remain alive between submissions.
"""

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dextrah_kuka_allegro_newton_reuse",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,
    rollout_setup_scripts=["scripts/workflows/register_dex_tasks.py"],
    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=64,
        physics="newton_mjwarp",
        rollout_stage="reuse",
        replay_buffer={
            "capacity_slots": 64,
            "learner_read": "zero_copy",
            "stale_timeout_s": 60,
        },
        learner_batch_slots=64,
        rollout_policy_sync_strategy="copy",
        learner_inference_policy="frozen",
        frozen_policy_publish="blocking",
    ),
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            "algo_cfg.num_updates": 10,
            # The task's recurrent PPO horizon is 24: one batch is 64 * 24 samples.
            "algo_cfg.minibatch_size": 1536,
            "critic.minibatch_size": 1536,
        },
    ),
    # Keep repeated short submissions independent of external logging services.
    wandb=None,
)
