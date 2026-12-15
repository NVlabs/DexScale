#!/usr/bin/env python3
"""
Multi-Task Orchestrator Entry Point for Foundational Model Training.

Starts one learner that trains on experiences collected from multiple rollout
workers, each running a different task.  All tasks must share the same
observation and action dimensions.

Usage (``dex_scale launch`` selects this entry point for a config that lists
several tasks or reserves slots with ``max_num_tasks``):
    dex_scale launch experiments/configs/<config>.py \\
        --servers localhost:9000 --skip_setup --wait

Worker assignment (round-robin):
    worker 0 → rollout_tasks[0]
    worker 1 → rollout_tasks[1]
    worker 2 → rollout_tasks[0]   (cycles)
    ...

The learner uses rollout_tasks[0] for config / checkpoint loading.
"""

import argparse
import json
import sys
from pathlib import Path

from dex_scale.utils.checkpoint_spec import is_remote_checkpoint_spec
from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator
from dex_scale.utils.startup_budgets import (LEARNER_READY_TIMEOUT_S, PG_TIMEOUT_S, RDZV_TIMEOUT_S,
                                             STARTUP_TIMEOUT_S)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Task Orchestrator: one learner, many rollout workers each on a different task.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # A config whose tasks list names several tasks
  dex_scale launch experiments/configs/<config>.py \\
      --servers localhost:9000 --skip_setup --wait

Prerequisites:
  1. Start a dex server with its worker pool:
     dex_scale serve --gpus 0:1 1:1
  2. Run this module (normally done for you by ``dex_scale launch``).
        """
    )

    # Task configuration
    parser.add_argument(
        "--rollout_task",
        type=str,
        action="append",
        required=True,
        dest="rollout_tasks",
        help="Task for rollout workers. Specify multiple times to cycle tasks across workers. "
             "The first task is also used by the learner for config loading.",
    )
    parser.add_argument(
        "--total_envs",
        type=int,
        required=True,
        help="Total number of environments across all rollout workers",
    )

    parser.add_argument("--learner", default=None, help="Registered learner implementation")
    parser.add_argument("--rollout", default=None, help="Registered rollout implementation")
    # GPU configuration
    parser.add_argument(
        "--learner_gpu",
        type=str,
        action="append",
        dest="learner_gpus",
        help="GPU device(s) for the learner. Can be specified multiple times for intra-node DDP "
             "(e.g., --learner_gpu cuda:1 --learner_gpu cuda:2). Default: cuda:1",
    )
    parser.add_argument(
        "--rollout_gpu",
        type=str,
        action="append",
        help="GPU device(s) for rollout workers. Repeat for multiple GPUs.",
    )

    # Training configuration
    parser.add_argument(
        "--master_port",
        type=int,
        default=0,
        help="Rendezvous port (0: automatic for a single-node job)",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Enable multi-node distributed training via torch.distributed",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=0,
        help="Rank for this node in distributed training (default: 0, master node)",
    )
    parser.add_argument(
        "--world_size",
        type=int,
        default=1,
        help="Total number of nodes in distributed training (default: 1, single node)",
    )
    parser.add_argument(
        "--master_addr",
        type=str,
        default="localhost",
        help="Master node address for torch.distributed (default: localhost)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to learner config YAML file (optional)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from (optional)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--buffer_name",
        type=str,
        default=None,
        help="Custom shared buffer name (default: auto-generated)",
    )

    # Worker configuration
    parser.add_argument(
        "--envs_per_rollout",
        type=int,
        default=4096,
        help="Environments per rollout worker (default: 4096)",
    )
    parser.add_argument(
        "--max_restarts",
        type=int,
        default=3,
        help="Maximum restarts per rollout worker before giving up (default: 3)",
    )
    parser.add_argument(
        "--health_check_interval",
        type=float,
        default=10.0,
        help="Seconds between health checks (default: 10.0)",
    )
    parser.add_argument(
        "--startup_timeout",
        type=float,
        default=STARTUP_TIMEOUT_S,
        help=f"Node-local seconds to wait during startup for env info, learner buffer, policy sync "
             f"(default: {STARTUP_TIMEOUT_S:.0f}s)",
    )
    parser.add_argument(
        "--learner_ready_timeout",
        type=float,
        default=LEARNER_READY_TIMEOUT_S,
        help=f"Fleet startup barrier deadline (s): learners wait for ALL ranks' rollouts before the first "
             f"collective. Off on one node; 0 disables (default {LEARNER_READY_TIMEOUT_S:.0f}).",
    )
    parser.add_argument(
        "--rdzv_timeout",
        type=float,
        default=RDZV_TIMEOUT_S,
        help=f"torchrun c10d rendezvous join window (s); pod-boot/launch skew only (default {RDZV_TIMEOUT_S:.0f}).",
    )
    parser.add_argument(
        "--pg_timeout",
        type=float,
        default=PG_TIMEOUT_S,
        help=f"torch process-group / NCCL watchdog timeout (s), exported to the learner as DEXRL_PG_TIMEOUT_S "
             f"(read by the base learner's init_process_group; by a dex-rl learner once dex-rl reads it) (default {PG_TIMEOUT_S:.0f}).",
    )
    parser.add_argument(
        "--no_auto_shutdown",
        action="store_true",
        help="Don't auto-shutdown when training completes",
    )
    parser.add_argument(
        "--deterministic_rollout_seeds",
        action="store_true",
        help="Use deterministic seeds for rollouts (default: random)",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default=None,
        help="Directory for training logs (default: logs/experiments)",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name for checkpoints (default: auto-generated)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Full run name including timestamp (default: auto-generated)",
    )
    parser.add_argument(
        "--task_args",
        nargs="*",
        default=[],
        help="Hydra overrides applied to all rollout workers and the learner",
    )
    parser.add_argument(
        "--per_task_args",
        nargs="+",
        action="append",
        default=[],
        help="Per-task overrides: TASK_NAME key=val key=val ... (repeatable per task)",
    )
    parser.add_argument(
        "--rollout_setup_script",
        type=str,
        action="append",
        help="Python script(s) to run before rollout init (e.g., register tasks). Repeatable.",
    )
    parser.add_argument(
        "--learner_setup_script",
        type=str,
        action="append",
        help="Python script(s) to run before learner init. Repeatable.",
    )
    parser.add_argument(
        "--hooks",
        type=str,
        default=None,
        help="JSON-encoded learner and rollout lifecycle HookSpec list (dex_scale launch emits ExperimentConfig.hooks); "
             "forwarded unchanged to the learner and rollout runners.",
    )
    parser.add_argument(
        "--asset_trees",
        type=str,
        default=None,
        help="JSON tree name -> pinned root (dex_scale launch emits ExperimentConfig.asset_trees); "
             "forwarded unchanged to the learner and rollout runners.",
    )
    parser.add_argument(
        "--evaluation",
        type=str,
        default=None,
        help="JSON-encoded EvaluationSettings (dex_scale launch emits ExperimentConfig.evaluation): "
             "rank 0 evaluates every k-th new checkpoint on an idle worker.",
    )
    parser.add_argument(
        "--teacher_obs_stats",
        type=json.loads,
        default=None,
        help="JSON {channel: 'teacher' | 'own'} (dex_scale launch emits ExperimentConfig.teacher_obs_stats): the "
             "learner's choice for collectors whose teacher_obs_slices differ on a channel.",
    )

    # Weights & Biases — name/notes/tags/group is the standard wandb.init
    # quartet; matches PyTorch Lightning's WandbLogger and HuggingFace's
    # WandbTracker. ``notes`` populates the wandb UI's description field.
    parser.add_argument("--wandb_project", type=str, default=None, help="W&B project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="W&B entity/team")
    parser.add_argument("--wandb_name", type=str, default=None, help="W&B run name")
    parser.add_argument("--wandb_notes", type=str, default=None,
                        help="W&B run description (notes field)")
    parser.add_argument("--wandb_tag", action="append", default=[],
                        help="W&B tag (repeatable). Multiple tags collected into a list.")
    parser.add_argument("--wandb_group", type=str, default=None,
                        help="W&B run group (for organising multi-rank / multi-seed runs)")
    parser.add_argument("--wandb_run_id", type=str, default=None,
                        help="Stable W&B run id; a relaunch under the same id rejoins the run.")
    parser.add_argument("--resume_own_run", action="store_true",
                        help="Resume this run's newest uploaded checkpoint; --checkpoint is a fallback on proven absence.")

    # Multi-task
    parser.add_argument(
        "--max_num_tasks",
        type=int,
        default=None,
        help="Fixed one-hot size for task ID in observations. Defaults to number of unique tasks. "
             "Set higher to allow adding tasks later without changing obs dimensions.",
    )
    parser.add_argument(
        "--task_index_map",
        type=json.loads,
        default=None,
        help="Declared task -> one-hot slot map (JSON). Pins the slot ABI across nodes, live task adds and "
             "checkpoint resumes; add_rollout refuses tasks outside it. Default: first appearance in --rollout_task.",
    )

    # HTTP / DexScaleServer
    parser.add_argument(
        "--disable_http",
        action="store_true",
        help="Disable HTTP-based worker discovery (default: enabled)",
    )
    parser.add_argument(
        "--dex_server_port",
        type=int,
        default=9000,
        help="DexScaleServer HTTP port (default: 9000)",
    )
    # nsys profiling on the learner side. Rollout-side profiling lives on
    # ``dex_scale serve`` (--enable_profiling --profile_worker GPU:IDX).
    parser.add_argument(
        "--profile_learner",
        action="store_true",
        help="Wrap the learner subprocess in nsys profile.",
    )
    parser.add_argument(
        "--profile_delay",
        type=int,
        default=30,
        help="Seconds to wait before nsys starts capturing (default: 30). "
             "Bump to ~300 for Isaac Sim workloads so capture lands in steady-state.",
    )
    parser.add_argument(
        "--profile_duration",
        type=int,
        default=30,
        help="Seconds of nsys capture window (default: 30).",
    )

    # Async-PPO knobs forwarded to learner + rollout runners.
    parser.add_argument(
        "--capacity_slots",
        type=int,
        default=None,
        help="Learner buffer capacity in slots (default: None = one horizon = num_envs).",
    )
    parser.add_argument(
        "--learner_batch_slots",
        type=int,
        default=None,
        help="Buffer slots the learner consumes per iteration (default: None = one horizon = num_envs).",
    )
    parser.add_argument(
        "--stale_timeout",
        type=float,
        default=None,
        help="Seconds without writer heartbeats before a FILLING slot is reclaimed (default: None = 60s).",
    )
    parser.add_argument(
        "--metadata_lock_timeout_s",
        type=float,
        default=None,
        help="Seconds a blocking acquire of the shared slot-table lock waits before failing loud (default: None = 30s).",
    )
    parser.add_argument(
        "--replay_buffer",
        type=str,
        default=None,
        help="JSON dict of BufferConfig fields (Plane-1 replay-buffer knobs); None = defaults.",
    )
    parser.add_argument(
        "--learner_inference_policy",
        type=str,
        default="shared",
        choices=["shared", "frozen"],
        help="Learner inference policy: 'shared' (live weights) or 'frozen' (decoupled, async).",
    )
    parser.add_argument(
        "--p2p_queue_size",
        type=int,
        default=100,
        help="Cross-GPU P2P copy-queue depth (NodeConfig.p2p_queue_size).",
    )
    parser.add_argument(
        "--p2p_backpressure_timeout",
        type=float,
        default=0.001,
        help="Seconds a writer waits on a full P2P copy queue before the write fails (NodeConfig.p2p_backpressure_timeout).",
    )
    parser.add_argument(
        "--frozen_policy_publish",
        type=str,
        default="best_effort",
        choices=["best_effort", "blocking"],
        help="Frozen-snapshot publish discipline: 'best_effort' (skip if a reader holds it) or 'blocking'.",
    )
    parser.add_argument(
        "--frozen_publish_drain_s",
        type=float,
        default=5.0,
        help="Seconds a blocking frozen publish waits for readers before skipping (NodeConfig.frozen_publish_drain_s).",
    )
    parser.add_argument(
        "--rollout_policy_sync_strategy",
        type=str,
        default="auto",
        choices=["auto", "alias", "copy"],
        help="Rollout policy transport: 'auto' (auto-detect), 'alias', or 'copy'.",
    )
    parser.add_argument(
        "--physics",
        nargs="*",
        default=None,
        metavar="NAME|GPU:IDX:NAME",
        help="Physics-backend preset for rollout workers: one bare name for every worker, "
             "or GPU:IDX:NAME tokens per pool worker slot (NodeConfig.physics). "
             "Unset keeps the task's physics configuration.",
    )
    parser.add_argument(
        "--enable_cameras",
        dest="camera_renderer",
        nargs="*",
        default=None,
        metavar="NAME|GPU:IDX:NAME",
        help="Camera-sensor renderer preset for rollout workers: one bare name for every worker, "
             "or GPU:IDX:NAME tokens per pool worker slot (NodeConfig.camera_renderer). "
             "Unset keeps the task's camera renderer; RTX requires worker camera capability.",
    )
    parser.add_argument("--reload_modules", nargs="+", default=[])
    parser.add_argument(
        "--rollout_stage",
        type=str,
        default="fresh",
        choices=["fresh", "reuse"],
        help="'fresh' (default): every rollout script builds a fresh SimulationContext and USD stage. 'reuse': "
             "rollouts are submitted with reuse_sim so a warm worker keeps its sim across scripts and the reuse "
             "guard refuses a differing task/config (NodeConfig.rollout_stage).",
    )

    parser.add_argument('--elastic', action='store_true', help='Enable persistent learner resizing')
    args = parser.parse_args()
    from dex_scale.utils.role_selection import resolve_roles
    try:
        args.learner, args.rollout = resolve_roles(learner=args.learner, rollout=args.rollout)
    except ValueError as error:
        parser.error(str(error))

    from dex_scale.runners.orchestrator_args import parse_per_task_args
    try:
        per_task_args = parse_per_task_args(args.per_task_args, args.rollout_tasks)
    except ValueError as error:
        parser.error(str(error))

    # Defaults
    if args.rollout_gpu is None:
        args.rollout_gpu = ["cuda:0"]
    if args.learner_gpus is None:
        args.learner_gpus = ["cuda:1"]
    if args.wandb_name is None:
        args.wandb_name = args.experiment_name

    # Validation
    if args.total_envs <= 0:
        parser.error("--total_envs must be positive")
    if args.envs_per_rollout <= 0:
        parser.error("--envs_per_rollout must be positive")
    if args.config and not Path(args.config).exists():
        parser.error(f"Config file not found: {args.config}")
    if (args.checkpoint and not args.resume_own_run and not is_remote_checkpoint_spec(args.checkpoint)
            and not Path(args.checkpoint).exists()):
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    for script_list, label in [
        (args.rollout_setup_script, "rollout"), (args.learner_setup_script, "learner")
    ]:
        if script_list:
            for s in script_list:
                if not Path(s).exists():
                    parser.error(f"{label} setup script not found: {s}")


    # Summary
    print(f"\n{'='*80}")
    print(f"[MultiTaskOrchestrator] Configuration")
    print(f"{'='*80}")
    print(f"  Learner:      {args.learner}")
    print(f"  Rollout:      {args.rollout}")
    print(f"  Rollout tasks: {', '.join(args.rollout_tasks)}")
    print(f"  Learner task:  {args.rollout_tasks[0]} (first task)")
    print(f"{'='*80}\n")

    # Full launch config for W&B provenance (uploaded by the learner). See
    # base_learner._setup_wandb / run_single_task_orchestrator for the pair.
    from dex_scale.cluster.launch_provenance import write_launch_config
    write_launch_config(
        args.logdir or "logs/experiments", args.run_name or args.experiment_name, vars(args))

    try:
        orchestrator = MultiTaskOrchestrator(
            rollout_tasks=args.rollout_tasks,
            total_envs=args.total_envs,
            learner=args.learner,
            rollout=args.rollout,
            learner_gpus=args.learner_gpus,
            master_port=args.master_port,
            distributed=args.distributed,
            rank=args.rank,
            world_size=args.world_size,
            master_addr=args.master_addr,
            rollout_gpus=args.rollout_gpu,
            learner_config=args.config,
            checkpoint=args.checkpoint,
            seed=args.seed,
            max_restarts=args.max_restarts,
            health_check_interval=args.health_check_interval,
            learner_timeout=args.startup_timeout,
            learner_ready_timeout=args.learner_ready_timeout,
            rdzv_timeout=args.rdzv_timeout,
            pg_timeout=args.pg_timeout,
            envs_per_rollout=args.envs_per_rollout,
            auto_shutdown_on_complete=not args.no_auto_shutdown,
            random_rollout_seeds=not args.deterministic_rollout_seeds,
            logdir=args.logdir,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            buffer_name=args.buffer_name,
            task_args=args.task_args,
            per_task_args=per_task_args,
            rollout_setup_script=args.rollout_setup_script,
            learner_setup_script=args.learner_setup_script,
            hooks_json=args.hooks,
            asset_trees_json=args.asset_trees,
            evaluation_json=args.evaluation,
            teacher_obs_stats=args.teacher_obs_stats,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_name=args.wandb_name,
            wandb_notes=args.wandb_notes,
            wandb_tags=args.wandb_tag,
            wandb_group=args.wandb_group,
            wandb_run_id=args.wandb_run_id,
            resume_own_run=args.resume_own_run,
            enable_http=not args.disable_http,
            dex_server_port=args.dex_server_port,
            max_num_tasks=args.max_num_tasks,
            task_index_map=args.task_index_map,
            profile_learner=args.profile_learner,
            profile_delay=args.profile_delay,
            profile_duration=args.profile_duration,
            # Async-PPO knobs
            capacity_slots=args.capacity_slots,
            learner_batch_slots=args.learner_batch_slots,
            stale_timeout=args.stale_timeout,
            metadata_lock_timeout_s=args.metadata_lock_timeout_s,
            replay_buffer=args.replay_buffer,
            learner_inference_policy=args.learner_inference_policy,
            frozen_policy_publish=args.frozen_policy_publish,
            frozen_publish_drain_s=args.frozen_publish_drain_s,
            rollout_policy_sync_strategy=args.rollout_policy_sync_strategy,
            p2p_queue_size=args.p2p_queue_size,
            p2p_backpressure_timeout=args.p2p_backpressure_timeout,
            physics=args.physics,
            camera_renderer=args.camera_renderer,
            rollout_stage=args.rollout_stage,
            reload_modules=args.reload_modules,
            elastic=args.elastic,
        )

        # A failed startup (learner didn't come up, no rollout workers) must
        # exit non-zero so `launch --wait` / CI fails instead of hanging.
        if not orchestrator.start():
            print("[MultiTaskOrchestrator] ✗ Startup failed - exiting")
            sys.exit(1)

        buffer_name, policy_name = orchestrator.get_shared_objects()
        if buffer_name and policy_name:
            print(f"\n[MultiTaskOrchestrator] Shared Resources:")
            print(f"  Buffer name: {buffer_name}")
            print(f"  Policy name: {policy_name}")

        # Propagate the learner's exit code so `launch --wait` / CI reports real
        # train success vs failure (not always 0).
        rc = orchestrator.run()
        if rc == 0:
            print("[MultiTaskOrchestrator] Exiting cleanly - dex workers remain available")
        else:
            print(f"[MultiTaskOrchestrator] Learner failed (exit {rc}) - propagating non-zero exit")
        sys.exit(rc)

    except KeyboardInterrupt:
        print("\n[MultiTaskOrchestrator] Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n[MultiTaskOrchestrator] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
