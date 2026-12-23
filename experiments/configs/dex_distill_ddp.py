# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Dex — multi-node vision distillation (DAgger) via dex_rl.

Two-node DDP version of ``dex_distill.py``. Each node runs
one rollout worker + one learner; gradients allreduce across nodes via
NCCL. Cross-node seed divergence is handled by the orchestrator (see
:mod:`dex_scale.orchestration.rollout_manager` and the
``NODE_RANK`` env var picked up by the dex_rl rollout).

Both run dex's ``kuka_allegro_lift_distill_stereo`` recipe; the single-node
``dex_distill.py`` holds the teacher checkpoint pin. Before launching, replace
``TEACHER_CKPT`` in that file with your teacher checkpoint.

Usage (local two-process test on one dev box, two dex_servers on
different ports)::

    dex_scale launch experiments/configs/dex_distill_ddp.py \\
        --servers localhost:9000 localhost:9001 --set wandb.entity=your_username_or_team

Usage (OSMO, after ``dex_scale osmo connect`` brings port forwards
up)::

    dex_scale launch experiments/configs/dex_distill_ddp.py \\
        --servers localhost:8000 localhost:8001 --set wandb.entity=your_username_or_team

Pre-flight checklist:

  * Each node's dex_server pool MUST be started with
    ``--enable_cameras`` — the camera support binds at AppLauncher
    time. Bringing the pool up without it and then launching here
    fails at first env step with a TiledCamera error.
  * The teacher (``TEACHER_CKPT``) must be reachable from every node.
    Wandb URIs satisfy this automatically; absolute paths only work if
    the path is mounted on each node.
  * Cross-node seed divergence is handled by the orchestrator via ``NODE_RANK``.
"""

from pathlib import Path

from dex_scale.cluster.config import (
    Dep,
    ExperimentConfig,
    NodeConfig,
    WandbConfig,
)
from dex_scale.cluster.helpers import load_config
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

STUDENT = "configs/train/lift/kuka_allegro_lift_distill_stereo.yaml"


#: Teacher checkpoint: the single-node config's pin. Its wandb URI lets every
#: node download independently — required for multi-node when there is no
#: shared filesystem.
TEACHER_CKPT = load_config(
    str(Path(__file__).with_name("dex_distill.py"))).task_args["teacher_ckpt"]


config = ExperimentConfig(
    name="dex_distill_ddp",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Distill-Program"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=-1,
    master_port=8910,
    deps=[Dep(path="dex", branch="release/1.1.0")],
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    # Per-node list — one NodeConfig per server in ``--servers``. Symmetric
    # layout for the homogeneous case; pass per-node overrides if any
    # node has a different GPU map.
    #
    # Local-dev layout (two dex_servers on the same box, different
    # PCIe boundaries): rollout on cuda:0, learner on cuda:1, per node.
    # On OSMO each node is its own machine so the same layout applies.
    per_node=[
        NodeConfig(
            rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            learner_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            replay_buffer=dict(
                capacity_slots=1024,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
                learner_read="zero_copy",  # zero_copy | copy_out
                stale_timeout_s=60,  # writer-death reclaim
            ),
            learner_batch_slots=256,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
            rollout_policy_sync_strategy="auto",  # auto | alias | copy
            learner_inference_policy="shared",  # shared | frozen
            frozen_policy_publish="best_effort",  # best_effort | blocking
            p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
            envs_per_rollout=256,
        ),
        NodeConfig(
            rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            learner_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            replay_buffer=dict(
                capacity_slots=1024,  # slots; a multiple of envs_per_rollout; == one round (envs_per_rollout × rollout GPUs) is lockstep sync
                learner_read="zero_copy",  # zero_copy | copy_out
                stale_timeout_s=60,  # writer-death reclaim
            ),
            learner_batch_slots=256,  # per learner rank per iteration; one slot = one env horizon (slot-granular algorithms only)
            rollout_policy_sync_strategy="auto",  # auto | alias | copy
            learner_inference_policy="shared",  # shared | frozen
            frozen_policy_publish="best_effort",  # best_effort | blocking
            p2p_queue_size=100,  # cross-GPU P2P copy-queue depth (sim<->buffer comm)
            envs_per_rollout=256,
        ),
    ],
    asset_trees={**recipe_asset_roots(STUDENT), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(
        STUDENT,
        {
            # Replay rules: DAgger's REPLAY_DEFAULTS (dex_rl/algos/dagger/algo.py) apply; state algo_cfg.replay.* / algo_cfg.planner only to differ.
            "teacher_ckpt": TEACHER_CKPT,
            # The recipe's one-step minibatch is per learner rank: one rank's 256 envs × T=1.
            # Gradients are DDP-averaged across ranks.
            "algo_cfg.minibatch_size": 256,
            "env.start_at_max_adr": True,
        },
    ),
    wandb=WandbConfig(
        project="dex_rl_benchmarks",
        entity="<your-wandb-entity>",
        description=(
            f"Vision distillation from teacher run {TEACHER_CKPT}; "
            "two-node DDP "
        ),
        tags=["distill", "vision", "ddp", "dex"],
        group="distill-stereo-from-ka_teacher_program",
    ),
)
