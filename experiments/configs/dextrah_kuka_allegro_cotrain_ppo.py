"""Synchronized Kuka Allegro PPO: 4,096 Newton + 4,096 PhysX environments.

Run headless with one learner rank and one collector on each GPU::

    dex_scale serve --gpus 0:1 1:1
    dex_scale launch experiments/configs/dextrah_kuka_allegro_cotrain_ppo.py \
        --servers localhost:9000 --skip_setup --wait --set wandb.entity=your_username_or_team

Both workers run the one program lift task with Dextrah's recurrent dex-rl PPO
teacher; the worker on GPU 0 selects Newton MJWarp (``newton_mjwarp``) and the
worker on GPU 1 PhysX (``physx``) through ``NodeConfig.physics``. Both use the
visdex object catalog and the same table jitter. Info/* combines both backends;
a one-task run has no per-task Info/task_N/* split. Newton needs the contact
fix described in dex's
``configs/train/README.md#newton-reposing-prerequisite``.
Leave --physics unset: it would replace both slot selections.
"""

from pathlib import Path

from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig
from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

_WORKSPACE = Path(__file__).resolve().parents[3]
TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="kuka_allegro_newton_physx_sync_ppo",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,
    deps_root=str(_WORKSPACE),
    startup_timeout=1800.0,
    rollout_setup_scripts=["scripts/workflows/register_dex_tasks.py"],
    per_node=NodeConfig(
        rollout_gpus=["cuda:0", "cuda:1"],
        learner_gpus=["cuda:0", "cuda:1"],
        envs_per_rollout=4096,
        physics={"0:0": "newton_mjwarp", "1:0": "physx"},
        rollout_stage="reuse",
        replay_buffer={
            # One horizon per rank: collection waits until the DDP update and
            # policy publication finish, with equal contribution from each backend.
            "capacity_slots": 8192,
            "learner_read": "zero_copy",
            "stale_timeout_s": 120,
            "claim_locality": "require",
        },
        learner_batch_slots=4096,
        rollout_policy_sync_strategy="copy",
        learner_inference_policy="frozen",
        frozen_policy_publish="blocking",
    ),
    # The teacher recipe unchanged: T=24, five epochs, actor/critic LR, 30k updates, 24576 minibatches.
    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(TEACHER),
    wandb=WandbConfig(
        project="dextrah_multi_task",
        entity="<your-wandb-entity>",
        group="kuka_allegro_newton_physx_sync_ppo",
        tags=["dex_scale", "dex_rl", "ppo", "synchronous", "newton", "physx", "cotraining"],
        description=(
            "One recurrent PPO teacher, equal 4096-environment contributions from each "
            "simulator per DDP update on Dextrah-KukaAllegro-Pose-Lift-Program. GPU 0: Newton "
            "MJWarp; GPU 1: PhysX. Headless, visdex object catalog, ADR enabled. "
            "Info/* combines both backends. Canonical dex-rl teacher hyperparameters. "
            "Real-world transfer is a hypothesis requiring later robot evaluation."
        ),
    ),
)
