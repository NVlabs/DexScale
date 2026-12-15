# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Ten-update Kuka Allegro cotraining showcase with persistent simulations.

GPU 0 runs 64 environments of the program lift task on Newton MJWarp; GPU 1 runs
64 of the same task on PhysX. One shared PPO learner uses DDP across both GPUs.
This demonstrates cotraining and lifecycle reuse, not a matched physics benchmark.

Requires patched Isaac Lab and the installed sibling dex checkout;
Newton needs the contact fix described in its
``configs/train/README.md#newton-reposing-prerequisite``. Leave --physics and
--enable_cameras unset: ``NodeConfig.physics`` selects each worker's physics, and
the task needs no camera observations.

Start one persistent worker per GPU:
    dex_scale serve --gpus 0:1 1:1 --viz 0:0:newton_gl

Submit twice, waiting for both rollout scripts to finish between submissions:
    dex_scale launch experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py \\
        --servers localhost:9000 --skip_setup --wait

The first launch builds both simulations. The second keeps their stages and
physics runtimes while constructing fresh environment wrappers and training state.
GPU 1 stays headless. Add 1:0:kit to --viz only if GPU 1 can present to the
desktop display; Kit uses the worker's GPU for rendering. Omit --viz for both
workers to run headless. Append --rollout_stage fresh to launch for a
full-rebuild comparison. Keep the worker pool running between submissions.
"""

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dextrah_kuka_allegro_cotrain_reuse",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    per_node=NodeConfig(
        rollout_gpus=["cuda:0", "cuda:1"],
        learner_gpus=["cuda:0", "cuda:1"],
        envs_per_rollout=64,
        physics={"0:0": "newton_mjwarp", "1:0": "physx"},
        rollout_stage="reuse",
        replay_buffer={
            # Each colocated writer fills its own 64-slot shard, so both backends
            # must finish a horizon before the shared DDP update can proceed.
            "capacity_slots": 128,
            "learner_read": "zero_copy",
            "stale_timeout_s": 60,
            "claim_locality": "require",
        },
        learner_batch_slots=64,  # Per rank; 128 slots across the DDP learner.
        rollout_policy_sync_strategy="copy",
        learner_inference_policy="frozen",
        frozen_policy_publish="blocking",
    ),
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        TEACHER,
        {
            "algo_cfg.num_updates": 10,
            # T=24: each learner rank trains on 64 * 24 samples per minibatch.
            "algo_cfg.minibatch_size": 1536,
            "critic.minibatch_size": 1536,
        },
    ),
    wandb=None,
)
