"""
Single Task Orchestrator for Distributed RL Training.

Thin subclass of BaseOrchestrator for the common case where every rollout
worker runs the same task as the learner.

For multi-task collection (different tasks per rollout worker), use
MultiTaskOrchestrator instead.
"""

from typing import List, Optional

from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.utils.startup_budgets import (LEARNER_READY_TIMEOUT_S, PG_TIMEOUT_S, RDZV_TIMEOUT_S,
                                             STARTUP_TIMEOUT_S)


class SingleTaskOrchestrator(BaseOrchestrator):
    """
    Orchestrates one learner + N rollout workers all running the same task.

    Usage:
        orchestrator = SingleTaskOrchestrator(
            task="Isaac-Ant",
            total_envs=8192,
            learner_gpus=["cuda:1"],
            rollout_gpus="cuda:0",
        )
        orchestrator.start()
        orchestrator.run()
    """

    _LOG_PREFIX = "Orchestrator"

    def __init__(
        self,
        task: str,
        total_envs: int,
        learner_gpus: Optional[List[str]] = None,
        rollout_gpus: Optional[List[str]] = None,
        learner_config: Optional[str] = None,
        checkpoint: Optional[str] = None,
        seed: int = 42,
        max_restarts: int = 3,
        health_check_interval: float = 10.0,
        envs_per_rollout: int = 4096,
        auto_shutdown_on_complete: bool = True,
        random_rollout_seeds: bool = True,
        logdir: Optional[str] = None,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
        buffer_name: Optional[str] = None,
        task_args: Optional[List[str]] = None,
        per_task_args: dict[str, list[str]] | None = None,
        hooks_json: Optional[str] = None,
        asset_trees_json: str | None = None,
        evaluation_json: Optional[str] = None,
        teacher_obs_stats: dict[str, str] | None = None,
        rollout_setup_script: Optional[List[str]] = None,
        learner_setup_script: Optional[List[str]] = None,
        # Distributed training
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = 'localhost',
        master_port: int = 0,
        # Weights & Biases — name/notes/tags/group, the wandb.init quartet.
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_name: Optional[str] = None,
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[list] = None,
        wandb_group: Optional[str] = None,
        wandb_run_id: Optional[str] = None,
        resume_own_run: bool = False,
        # HTTP configuration
        enable_http: bool = False,
        dex_server_port: int = 9000,
        # Timeouts
        learner_timeout: float = STARTUP_TIMEOUT_S,
        learner_ready_timeout: float = LEARNER_READY_TIMEOUT_S,
        rdzv_timeout: float = RDZV_TIMEOUT_S,
        pg_timeout: float = PG_TIMEOUT_S,
        # nsys profiling — learner side
        profile_learner: bool = False,
        profile_delay: int = 30,
        profile_duration: int = 30,
        # Async-PPO knobs (learner buffer + rollout policy transport).
        capacity_slots: Optional[int] = None,
        learner_batch_slots: Optional[int] = None,
        stale_timeout: Optional[float] = None,
        metadata_lock_timeout_s: Optional[float] = None,
        replay_buffer: Optional[str] = None,
        learner_inference_policy: str = "shared",
        frozen_policy_publish: str = "best_effort",
        frozen_publish_drain_s: float = 5.0,
        rollout_policy_sync_strategy: str = "auto",
        p2p_queue_size: int = 100,
        p2p_backpressure_timeout: float = 0.001,
        physics: list[str] | None = None,
        camera_renderer: list[str] | None = None,
        # Sim lifecycle on the rollout workers: "fresh" or "reuse" (NodeConfig.rollout_stage).
        rollout_stage: str = "fresh",
        reload_modules: list[str] | None = None,
        elastic: bool = False,
        learner: str | None = None,
        rollout: str | None = None,
    ):
        learner_gpus = learner_gpus or ["cuda:1"]
        rollout_gpus = rollout_gpus or ["cuda:0"]
        print(f"[Orchestrator] Initialized for task: {task}")
        print(f"[Orchestrator] Total environments: {total_envs}")
        print(f"[Orchestrator] Learner GPUs: {', '.join(learner_gpus)}, Rollout GPUs: "
              f"{', '.join(rollout_gpus)}")
        if distributed:
            print(f"[Orchestrator] Distributed training: rank {rank}/{world_size}")

        super().__init__(
            learner_task=task,
            rollout_tasks=None,  # all rollouts use the same task
            total_envs=total_envs,
            learner=learner,
            rollout=rollout,
            learner_gpus=learner_gpus,
            rollout_gpus=rollout_gpus,
            learner_config=learner_config,
            checkpoint=checkpoint,
            seed=seed,
            max_restarts=max_restarts,
            health_check_interval=health_check_interval,
            envs_per_rollout=envs_per_rollout,
            auto_shutdown_on_complete=auto_shutdown_on_complete,
            random_rollout_seeds=random_rollout_seeds,
            logdir=logdir,
            experiment_name=experiment_name,
            run_name=run_name,
            buffer_name=buffer_name,
            task_args=task_args,
            per_task_args=per_task_args,
            hooks_json=hooks_json,
            asset_trees_json=asset_trees_json,
            evaluation_json=evaluation_json,
            teacher_obs_stats=teacher_obs_stats,
            rollout_setup_script=rollout_setup_script,
            learner_setup_script=learner_setup_script,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_name=wandb_name,
            wandb_notes=wandb_notes,
            wandb_tags=wandb_tags,
            wandb_group=wandb_group,
            wandb_run_id=wandb_run_id,
            resume_own_run=resume_own_run,
            enable_http=enable_http,
            dex_server_port=dex_server_port,
            learner_timeout=learner_timeout,
            learner_ready_timeout=learner_ready_timeout,
            rdzv_timeout=rdzv_timeout,
            pg_timeout=pg_timeout,
            profile_learner=profile_learner,
            profile_delay=profile_delay,
            profile_duration=profile_duration,
            capacity_slots=capacity_slots,
            learner_batch_slots=learner_batch_slots,
            stale_timeout=stale_timeout,
            metadata_lock_timeout_s=metadata_lock_timeout_s,
            replay_buffer=replay_buffer,
            learner_inference_policy=learner_inference_policy,
            frozen_policy_publish=frozen_policy_publish,
            frozen_publish_drain_s=frozen_publish_drain_s,
            rollout_policy_sync_strategy=rollout_policy_sync_strategy,
            p2p_queue_size=p2p_queue_size,
            p2p_backpressure_timeout=p2p_backpressure_timeout,
            physics=physics,
            camera_renderer=camera_renderer,
            rollout_stage=rollout_stage,
            reload_modules=reload_modules,
            elastic=elastic,
        )

        # Keep .task for any callers that reference it directly
        self.task = task
