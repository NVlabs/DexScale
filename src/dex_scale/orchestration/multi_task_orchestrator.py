"""
Multi-Task Orchestrator for Foundational Model Training.

Thin subclass of BaseOrchestrator where rollout workers cycle across
multiple tasks while a single learner trains on the combined experience stream.

All tasks must share the same observation and action dimensions.
The learner uses rollout_tasks[0] for config/checkpoint loading.
"""

from typing import Dict, List, Optional

from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.utils.startup_budgets import LEARNER_READY_TIMEOUT_S, PG_TIMEOUT_S, RDZV_TIMEOUT_S, STARTUP_TIMEOUT_S


class MultiTaskOrchestrator(BaseOrchestrator):
    """
    One learner, N rollout workers each running a different task.

    Workers are assigned tasks round-robin:
        worker 0 → rollout_tasks[0]
        worker 1 → rollout_tasks[1]
        worker 2 → rollout_tasks[0]  (cycles)
        ...

    All workers write into the same shared buffer.
    The learner trains on the mixed experience stream.

    Usage:
        orchestrator = MultiTaskOrchestrator(
            rollout_tasks=["Isaac-Ant", "Isaac-Humanoid"],
            total_envs=8192,
            learner_gpus=["cuda:1"],
            rollout_gpus=["cuda:0", "cuda:1"],
        )
        orchestrator.start()
        orchestrator.run()
    """

    _LOG_PREFIX = "MultiTaskOrchestrator"

    def __init__(
        self,
        rollout_tasks: List[str],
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
        per_task_args: Optional[Dict[str, List[str]]] = None,
        hooks_json: Optional[str] = None,
        asset_trees_json: str | None = None,
        evaluation_json: Optional[str] = None,
        teacher_obs_stats: Optional[Dict[str, str]] = None,
        rollout_setup_script: Optional[List[str]] = None,
        learner_setup_script: Optional[List[str]] = None,
        # Weights & Biases — name/notes/tags/group, the wandb.init quartet.
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_name: Optional[str] = None,
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[List[str]] = None,
        wandb_group: Optional[str] = None,
        wandb_run_id: Optional[str] = None,
        resume_own_run: bool = False,
        # HTTP configuration
        enable_http: bool = False,
        dex_server_port: int = 9000,
        master_port: int = 0,
        # Timeouts
        learner_timeout: float = STARTUP_TIMEOUT_S,
        learner_ready_timeout: float = LEARNER_READY_TIMEOUT_S,
        rdzv_timeout: float = RDZV_TIMEOUT_S,
        pg_timeout: float = PG_TIMEOUT_S,
        # Multi-task
        max_num_tasks: Optional[int] = None,
        task_index_map: Optional[Dict[str, int]] = None,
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
        # Multi-node DDP across pods (BaseOrchestrator learner-side).
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "localhost",
    ):
        if not rollout_tasks:
            raise ValueError("rollout_tasks must contain at least one task")

        learner_task = rollout_tasks[0]

        # Apply defaults early so display logic + downstream consumers see lists.
        learner_gpus = learner_gpus or ["cuda:1"]
        rollout_gpus = rollout_gpus or ["cuda:0"]

        unique_tasks = list(dict.fromkeys(rollout_tasks))  # preserve order, deduplicate
        if task_index_map is not None:
            # Declared slot ABI: identical on every node, fixed across live adds and checkpoint resumes.
            from dex_scale.utils.task_id import validate_task_slots

            max_num_tasks = validate_task_slots(dict(task_index_map), rollout_tasks, max_num_tasks)
            self.task_index_map = {task: int(slot) for task, slot in task_index_map.items()}
            self.task_map_pinned = True
        else:
            # Legacy: number tasks by first appearance; max_num_tasks defaults to the number of unique tasks.
            if max_num_tasks is not None:
                if max_num_tasks < len(unique_tasks):
                    raise ValueError(
                        f"max_num_tasks ({max_num_tasks}) must be >= number of unique tasks ({len(unique_tasks)})"
                    )
            else:
                max_num_tasks = len(unique_tasks)
            self.task_index_map = {task: idx for idx, task in enumerate(unique_tasks)}
            self.task_map_pinned = False
        self.max_num_tasks = max_num_tasks

        print(f"[MultiTaskOrchestrator] Initialized")
        print(f"[MultiTaskOrchestrator] Learner task (config): {learner_task}")
        print(f"[MultiTaskOrchestrator] Rollout tasks ({len(rollout_tasks)}): {', '.join(rollout_tasks)}")
        print(f"[MultiTaskOrchestrator] Unique tasks: {len(unique_tasks)}, max_num_tasks: {max_num_tasks}")
        print(f"[MultiTaskOrchestrator] Task index map: {self.task_index_map}")
        print(f"[MultiTaskOrchestrator] Total environments: {total_envs}")
        print(f"[MultiTaskOrchestrator] Learner GPUs: {', '.join(learner_gpus)}, Rollout GPUs: "
              f"{', '.join(rollout_gpus)}")

        super().__init__(
            learner_task=learner_task,
            rollout_tasks=rollout_tasks,
            total_envs=total_envs,
            learner=learner,
            rollout=rollout,
            learner_gpus=learner_gpus,
            master_port=master_port,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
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
            task_index_map=self.task_index_map,
            max_num_tasks=self.max_num_tasks,
        )

        # Configure rollout manager with task index info for one-hot task ID in observations
        self.rollout_manager.task_index_map = dict(self.task_index_map)
        self.rollout_manager.max_num_tasks = self.max_num_tasks
        self.rollout_manager.task_map_pinned = self.task_map_pinned
        # Learner construction captured the launch map; collector admission owns its separate copy.
