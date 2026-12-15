# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Dex — vision distillation (DAgger) via dex_rl.

Runs dex's ``kuka_allegro_lift_distill_stereo`` recipe (DAgger, its agent
YAML and one-step rollouts) with the teacher checkpoint it requires. dex-scale does not
pin the student's ADR to the teacher checkpoint as dextrah's launcher does, so this
config starts the student at max ADR (``env.start_at_max_adr``) instead.

Before launching, replace ``TEACHER_CKPT`` below with your teacher checkpoint.

Usage::

    dex_scale launch experiments/configs/dex_distill.py \\
        --servers localhost:9000 --set wandb.entity=your_username_or_team
"""

from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

STUDENT = "configs/train/lift/kuka_allegro_lift_distill_stereo.yaml"


#: Teacher checkpoint. Two equivalent forms:
#:
#:   1. ``wandb:entity/project/run_id`` — dex_rl's
#:      :func:`dex_rl.utils.checkpoint.resolve_checkpoint` downloads
#:      ``latest_*.pth`` + the sibling ``dex_rl_exp.yaml`` from the run
#:      on first init. Survives across machines, works on OSMO without
#:      a shared filesystem.
#:   2. Absolute local path to ``best_*.pth`` — only works when the file
#:      is reachable from every learner / rollout process. Keep this
#:      shape around for debugging or when the teacher run isn't on
#:      wandb.
#:
#: Supply a teacher by reassigning ``TEACHER_CKPT`` or by passing
#: ``task_args.teacher_ckpt=…``. Checkpoint resolution refuses an unavailable run.
TEACHER_CKPT = "wandb:<entity>/<project>/<run_id>"


config = ExperimentConfig(
    name="dex_distill",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Distill-Program"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=-1,
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    per_node=NodeConfig(
        rollout_gpus=["cuda:0", "cuda:1"],
        learner_gpus=["cuda:0", "cuda:1"],
        replay_buffer=dict(
            capacity_slots=384,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
            learner_read="zero_copy",  # zero_copy | copy_out
            stale_timeout_s=60,  # writer-death reclaim
        ),
        learner_batch_slots=192,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
        rollout_policy_sync_strategy="auto",  # auto | alias | copy
        learner_inference_policy="shared",  # shared | frozen
        frozen_policy_publish="best_effort",  # best_effort | blocking
        p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
        envs_per_rollout=192,
    ),
    asset_trees={**recipe_asset_roots(STUDENT), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        STUDENT,
        {
            # Replay rules: DAgger's REPLAY_DEFAULTS (dex_rl/algos/dagger/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            "teacher_ckpt": TEACHER_CKPT,
            "env.start_at_max_adr": True,
        },
    ),
    wandb=WandbConfig(
        project="dex_rl_benchmarks",
        entity="<your-wandb-entity>",
        # Self-documenting run metadata — populates the wandb UI's
        # notes / tags / group fields. See the multi-node variant for
        # the same convention.
        description=(
            f"Vision distillation from teacher run {TEACHER_CKPT}; "
            "single-node "
            "(192 envs, horizon=1)"
        ),
        tags=["distill", "vision", "dex",
              "single-node"],
        group="distill-stereo-from-ka_teacher_program",
    ),
)
