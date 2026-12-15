"""
Base Orchestrator for Distributed RL Training.

Contains all coordination logic shared by SingleTaskOrchestrator and
MultiTaskOrchestrator.  Subclasses provide task-specific constructors;
this class wires up and runs the system given already-resolved parameters.
"""

import atexit
import json
import math
import os
import re
import signal
import threading
import time
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

from dex_scale.orchestration.control import LearnerControl
from dex_scale.orchestration.evaluation_manager import EvaluationManager, EvaluationSettings
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.status_reporter import StatusReporter
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment
from dex_scale.orchestration.worker_discovery import WorkerDiscovery
from dex_scale.utils.startup_budgets import (
    LEARNER_READY_TIMEOUT_S,
    PG_TIMEOUT_S,
    RDZV_TIMEOUT_S,
    STARTUP_TIMEOUT_S,
    budget,
)

if TYPE_CHECKING:
    from dex_scale.orchestration.elastic_learner_manager import ElasticLearnerManager


class BaseOrchestrator:
    """
    Coordinates one learner + N rollout workers over a shared experience buffer.

    Subclasses (SingleTaskOrchestrator, MultiTaskOrchestrator) provide
    user-facing constructors; this class holds all the runtime logic.

    Args:
        learner_task: Task passed to the learner (config loading, checkpointing).
        rollout_tasks: Tasks cycled across rollout workers round-robin.
                       None means all rollouts use `learner_task`.
    """

    # Class defaults so objects built without __init__ (tests, replacement paths) read None.
    evaluation_settings: Optional[EvaluationSettings] = None
    evaluation_manager: Optional[EvaluationManager] = None
    use_recorder: bool = False
    _recorder_worker: Optional[dict] = None

    # Subclasses can override for their own log prefix
    _LOG_PREFIX = "Orchestrator"
    _control: LearnerControl | None = None
    _failure_reason: str | None = None
    elastic: bool = False

    def __init__(
        self,
        learner_task: str,
        total_envs: int,
        rollout_tasks: Optional[List[str]] = None,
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
        # Distributed training (learner only)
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
        # nsys profiling — learner side. Rollout-side profiling is configured
        # on the dex_server via ``dex_scale serve --profile_worker``.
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
        # Rollout physics / camera-renderer presets: [name] for every worker or GPU:IDX:NAME per slot.
        physics: list[str] | None = None,
        camera_renderer: list[str] | None = None,
        rollout_stage: str = "fresh",
        reload_modules: list[str] | None = None,
        elastic: bool = False,
        task_index_map: dict[str, int] | None = None,
        max_num_tasks: int | None = None,
        learner: str | None = None,
        rollout: str | None = None,
    ):
        pfx = self._LOG_PREFIX
        self.learner_task = learner_task
        self.rollout_tasks = rollout_tasks  # None = single-task mode
        self.total_envs = total_envs
        from dex_scale.utils.role_selection import resolve_roles
        self.learner_name, self.rollout_name = resolve_roles(learner=learner, rollout=rollout)
        self.learner_gpus = learner_gpus or ["cuda:1"]
        self.envs_per_rollout = envs_per_rollout
        self.auto_shutdown_on_complete = auto_shutdown_on_complete
        self.health_check_interval = health_check_interval
        self.rollout_setup_script = rollout_setup_script
        self.learner_setup_script = learner_setup_script
        self.enable_http = enable_http
        self.dex_server_port = dex_server_port
        if rollout_stage not in ("fresh", "reuse"):
            raise ValueError(f"rollout_stage must be 'fresh' or 'reuse', got {rollout_stage!r}")
        self.rollout_stage = rollout_stage
        # Startup budgets (dex_scale.utils.startup_budgets). They arrive as
        # plain values from the config / argv and flow on as plain values
        # (learner argv, torchrun argv); nothing here reads the environment,
        # so both sides agree on whether the barrier is on. A bad value
        # fails here, not as a silently-off wait.
        #   rdzv_timeout          torchrun JOIN skew (pod boot)
        #   learner_ready_timeout env-build skew, fleet barrier (0 = off)
        #   pg_timeout            init_process_group + NCCL watchdog, after the barrier
        learner_timeout = budget("startup_timeout", learner_timeout)
        self.learner_timeout = learner_timeout            # the parsed value: worker discovery + rollout startup read it
        requested_ready_timeout = budget("learner_ready_timeout", learner_ready_timeout, zero_ok=True)
        self.rdzv_timeout = budget("rdzv_timeout", rdzv_timeout)
        self.pg_timeout = budget("pg_timeout", pg_timeout)
        # The barrier is a FLEET device: with one node (no --distributed, or
        # world_size 1) there is nobody to wait for, so the budget is 0 on
        # both sides (this node's waits, the learner's argv) and every wait
        # stays at the node-local startup_timeout.
        fleet = bool(distributed) and int(world_size) > 1
        self.learner_ready_timeout = requested_ready_timeout if fleet else 0.0
        # How long this node waits for its learner to be ready (and hands the
        # rollouts for their ready / policy-metadata waits). The phases the
        # learner goes through before `ready` are SEQUENTIAL, so under the
        # barrier the bound is their sum, not the largest: the torchrun join
        # (rdzv_timeout, this clock starts before it), the env_info wait +
        # fleet barrier (learner_ready_timeout, the learner's own clock), then
        # init_process_group (pg_timeout). An equal budget would make this
        # node give up first, on a learner that is merely waiting for a
        # slower node.
        self.effective_startup_timeout = (
            self.rdzv_timeout + self.learner_ready_timeout + self.pg_timeout
            if self.learner_ready_timeout > 0 else learner_timeout)
        print(f"[{pfx}] startup budgets: startup_timeout={learner_timeout:.0f}s (node-local) | "
              f"rdzv_timeout={self.rdzv_timeout:.0f}s (torchrun join) | "
              f"learner_ready_timeout={self.learner_ready_timeout:.0f}s (fleet barrier"
              f"{'' if self.learner_ready_timeout > 0 else ' OFF'}"
              f"{', single node' if requested_ready_timeout > 0 and not fleet else ''}) | "
              f"pg_timeout={self.pg_timeout:.0f}s (process group); "
              f"learner-ready wait {self.effective_startup_timeout:.0f}s"
              f"{' (= rdzv + ready + pg)' if self.learner_ready_timeout > 0 else ''}", flush=True)
        # Scheduled evaluation runs once per experiment, on the node that owns the
        # checkpoints (rank 0); every other node keeps None.
        self.evaluation_settings = (
            EvaluationSettings.from_json(evaluation_json) if evaluation_json and rank == 0 else None
        )
        self.evaluation_manager = None
        self.use_recorder = bool(self.evaluation_settings and self.evaluation_settings.recorder)
        self._recorder_worker: dict[str, Any] | None = None
        if self.evaluation_settings is not None and not self.learner_name.startswith("dex_rl"):
            raise ValueError(f"evaluation requires a dex_rl learner; got learner={self.learner_name!r}")
        self.elastic = elastic
        self.learner_batch_slots = learner_batch_slots  # per-rank batch; paces a new node's collector count
        initial_learners = len(self.learner_gpus)
        if elastic:
            if self.use_recorder:
                raise ValueError("The persistent recorder requires fixed learner membership")
            if self.learner_name != "dex_rl" or self.rollout_name != "dex_rl":
                raise ValueError("Elastic learner membership currently requires the dex_rl adapter")
            if distributed or world_size != 1:
                raise ValueError("Elastic node admission is not yet connected to the multi-node launcher")
            if capacity_slots is None or capacity_slots % (initial_learners * envs_per_rollout):
                raise ValueError("Each initial elastic shard must hold a whole number of collector horizons")

        # Distributed training
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size

        self.rollout_gpus = rollout_gpus or ["cuda:0"]

        # Generate run name: experiment_name + timestamp
        if experiment_name:
            self.experiment_name = experiment_name
        else:
            task_slug = re.sub(r'^isaac[-_]|[-_]v\d+$', '', learner_task.lower(), flags=re.IGNORECASE)
            task_slug = task_slug.replace('-', '_')
            self.experiment_name = task_slug
        if run_name:
            self.run_name = run_name
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.run_name = f"{self.experiment_name}_{timestamp}"

        # Generate buffer name
        if buffer_name:
            self.buffer_name = buffer_name
        else:
            task_slug = learner_task.lower().replace("-", "_")
            self.buffer_name = f'{task_slug}_experiences_pid{os.getpid()}'
            print(f"[{pfx}] Generated buffer name: {self.buffer_name}")

        if logdir is None:
            logdir = "logs/experiments"
        # Convert logdir to absolute path
        logdir_path = Path(logdir)
        if not logdir_path.is_absolute():
            project_root = Path(__file__).parent.parent.parent.parent
            logdir_path = project_root / logdir_path
        self.logdir = str(logdir_path)

        self.num_rollout_workers = math.ceil(total_envs / envs_per_rollout) if total_envs > 0 else 0

        # --- Managers ---
        self.worker_discovery = WorkerDiscovery(
            rollout_gpus=self.rollout_gpus,
            num_rollout_workers=self.num_rollout_workers,
            enable_http=self.enable_http,
            dex_server_port=self.dex_server_port,
        )

        create_local_learner = partial(
            LearnerManager,
            task=learner_task,
            envs_per_rollout=envs_per_rollout,
            learner=self.learner_name,
            learner_gpus=self.learner_gpus,
            logdir=self.logdir,
            buffer_name=self.buffer_name,
            experiment_name=self.experiment_name,
            task_args=task_args,
            hooks_json=hooks_json,
            asset_trees_json=asset_trees_json,
            config_file=learner_config,
            checkpoint=checkpoint,
            seed=seed,
            setup_script=learner_setup_script,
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
            run_name=self.run_name,
            startup_timeout=self.learner_timeout,
            learner_ready_timeout=self.learner_ready_timeout,
            rdzv_timeout=self.rdzv_timeout,
            pg_timeout=self.pg_timeout,
            profile=profile_learner,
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
            p2p_queue_size=p2p_queue_size,
            p2p_backpressure_timeout=p2p_backpressure_timeout,
            task_index_map=dict(task_index_map) if task_index_map is not None else None,
            max_num_tasks=max_num_tasks,
        )
        if elastic:

            from dex_scale.elastic.topology import Node, Placement
            from dex_scale.elastic.worker import LearnerConnection
            from dex_scale.orchestration.elastic_learner_manager import ElasticLearnerManager
            from dex_scale.orchestration.remote_learner_manager import RemoteLearnerManager

            assert capacity_slots is not None
            shard_capacity = capacity_slots // initial_learners

            def create_learner(placement: Placement, connection: LearnerConnection,
                               shard_layout: dict) -> LearnerManager | RemoteLearnerManager:
                # Every learner on a node owns one shard of that node's `buffer_name`
                # allocation; capacity_slots is the per-shard size.
                create_shard = partial(
                    create_local_learner,
                    buffer_name=self.buffer_name,
                    learner_gpus=[placement.slot], rank=connection.rank,
                    capacity_slots=shard_capacity,
                    elastic_connection=asdict(connection),
                    shard_layout=shard_layout,
                )
                if placement.node == "local":
                    return create_shard()
                return RemoteLearnerManager(placement.node, create_shard.keywords)

            self.learner_manager = ElasticLearnerManager(
                node=Node("local", collectors=tuple(str(i) for i in range(self.num_rollout_workers)),
                          learners=tuple(self.learner_gpus)),
                buffer_name=self.buffer_name, run_id=self.run_name, factory=create_learner,
                library=os.environ.get("DEX_SCALE_NCCL_LIBRARY", "libnccl.so.2"),
                timeout=self.learner_timeout,
                host=master_addr,
            )
        else:
            self.learner_manager = create_local_learner()

        # In DDP mode each rank has a rank-suffixed buffer name
        rollout_buffer_name = self.learner_manager.buffer_name

        self.rollout_manager = RolloutManager(
            tasks=rollout_tasks if rollout_tasks else [learner_task],
            rollout=self.rollout_name,
            envs_per_rollout=envs_per_rollout,
            buffer_name=rollout_buffer_name,
            max_restarts=max_restarts,
            task_args=task_args,
            per_task_args=per_task_args,
            hooks_json=hooks_json,
            asset_trees_json=asset_trees_json,
            logdir=self.logdir,
            run_name=self.run_name,
            config_file=learner_config,
            setup_script=rollout_setup_script,
            seed=seed,
            random_rollout_seeds=random_rollout_seeds,
            rank=rank,
            world_size=world_size,
            enable_http=self.enable_http,
            startup_timeout=self.effective_startup_timeout,
            policy_sync_strategy=rollout_policy_sync_strategy,
            physics=physics,
            camera_renderer=camera_renderer,
            reuse_sim=rollout_stage == "reuse",
            reload_modules=reload_modules,
            elastic=elastic,
            teacher_obs_stats=teacher_obs_stats,
            metadata_connection=self.learner_manager.metadata_connection if elastic else None,
        )

        self.status_reporter = StatusReporter()

        # Control flags
        self.running = False
        self.shutdown_requested = False
        self._learner_lifecycle_lock = threading.RLock()
        self._rollout_mutation_lock = threading.RLock()
        self._learner_monitor_paused = False
        self._learner_pruning_was_paused = False
        self._shutdown_complete = False
        # True when shutdown came from "all rollouts complete" (not Ctrl+C);
        # ``shutdown()`` then waits for the learner's W&B sync before SIGINT.
        self._monitor_triggered_shutdown = False
        self.monitor_thread: Optional[threading.Thread] = None
        # Graceful-exit window for W&B sync + buffer/policy cleanup.
        self.learner_graceful_exit_timeout: float = 600.0

        # Register cleanup
        atexit.register(self._atexit_cleanup)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Start learner and submit rollout assignments to dex workers.

        Returns False when startup failed (learner didn't start, no rollout
        workers, buffer timeout) so callers can exit non-zero instead of
        monitoring a system that will never train.
        """
        pfx = self._LOG_PREFIX
        if self.shutdown_requested:
            self.shutdown()
            return False
        self._control = LearnerControl(self)
        self._control.start()
        print("\n" + "=" * 80)
        print(f"[{pfx}] Starting distributed training system...")
        print("=" * 80 + "\n")

        if self.shutdown_requested:
            self.shutdown()
            return False
        print(f"[{pfx}] Step 1: Starting learner...")
        if not self.learner_manager.start(output_callback=self._print_process_output):
            print(f"[{pfx}] ✗ Failed to start learner")
            self.shutdown()
            return False
        print(f"[{pfx}] ✓ Learner started")

        if self.shutdown_requested:
            self.shutdown()
            return False

        print(f"[{pfx}] Step 2: Discovering dex workers...")
        # Workers may still be booting Isaac Sim (a launch can land seconds
        # after the pool starts), so keep re-discovering until the full count
        # is idle or the startup window runs out.
        deadline = time.monotonic() + self.learner_timeout
        dex_workers = self.worker_discovery.discover_workers()
        while (not self.shutdown_requested
               and len(dex_workers) < self.num_rollout_workers
               and time.monotonic() < deadline):
            print(f"[{pfx}] {len(dex_workers)}/{self.num_rollout_workers} rollout "
                  f"workers idle — retrying discovery "
                  f"(up to {int(deadline - time.monotonic())}s left)")
            retry_at = min(time.monotonic() + 15.0, deadline)
            while not self.shutdown_requested:
                remaining = retry_at - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))
            if self.shutdown_requested:
                break
            dex_workers = self.worker_discovery.discover_workers()

        if self.shutdown_requested:
            self.shutdown()
            return False

        if not dex_workers:
            print(f"[{pfx}] ✗ No idle dex workers after "
                  f"{int(self.learner_timeout)}s — cannot collect experience, "
                  f"shutting down")
            self.shutdown()
            return False
        if len(dex_workers) < self.num_rollout_workers:
            print(f"[{pfx}] ⚠️  Found {len(dex_workers)} workers, need {self.num_rollout_workers}")
            print(f"[{pfx}] Will use available workers")
        # Workers a per-slot preset names come first, so the entry lands in the run.
        workers_to_use = self.rollout_manager.order_workers_for_presets(dex_workers)[:self.num_rollout_workers]

        # A per-worker preset that fits no worker of this run fails here, before any rollout
        # is submitted, so the learner is stopped with the run instead of orphaned.
        try:
            self.rollout_manager.check_worker_presets(workers_to_use)
        except (ValueError, RuntimeError) as e:
            print(f"[{pfx}] ✗ {e} — shutting down")
            self.shutdown()
            return False

        print(f"[{pfx}] Step 3: Creating rollout assignments...")

        # Preset priority and uneven pools can change the selected order; the
        # process must still run its environment on its own physical GPU.
        for worker in workers_to_use:
            worker['_assigned_gpu'] = f"cuda:{worker['gpu_pool']}"

        requests = self.rollout_manager.create_rollout_assignments(
            workers_to_use,
            rollout_gpu=None,
        )
        # Before submission, so the learner reads it once collectors publish env info.
        from dex_scale.cluster.launch_provenance import record_playback_presets
        record_playback_presets(self.logdir, self.run_name, self.rollout_manager.playback_presets())

        for request in requests:
            if self.shutdown_requested:
                self.shutdown()
                return False
            self.rollout_manager.submit_rollout_assignment(request, self._get_rollout_script_path())

        if self.shutdown_requested:
            self.shutdown()
            return False

        print(f"[{pfx}] ✓ Submitted {len(self.rollout_manager.rollout_assignments)} rollout assignments")
        # The learner seeds only once a collector of every submitted task has published its env extras.
        try:
            self.rollout_manager.declare_collector_tasks()
        except ValueError as e:
            print(f"[{pfx}] ✗ {e} — shutting down")
            self.shutdown()
            return False

        print(f"[{pfx}] Step 4: Waiting for learner buffer...")
        if self.distributed:
            print(f"[{pfx}]   ⚠️  DDP mode (rank {self.rank}): waiting for all {self.world_size} ranks")

        if not self.learner_manager.wait_for_ready(
            timeout=self.effective_startup_timeout,
            abort_check_fn=lambda: self.shutdown_requested or self.rollout_manager.all_failed_on_disk(),
        ) or self.shutdown_requested:
            self.rollout_manager.collect_errors()
            failures = self.rollout_manager.get_failed_rollouts()
            if failures:
                self._failure_reason = "Rollout startup failed: " + "; ".join(
                    f"worker {req.worker_id}: {req.last_error or 'script failed; inspect worker logs'}"
                    for req in failures)
            elif self.shutdown_requested:
                self._failure_reason = "Startup cancelled"
            else:
                self._failure_reason = "Learner readiness failed; inspect learner startup logs"
            from dex_scale.utils.event_journal import record_event
            record_event('startup_failed', run=self.run_name, cause=self._failure_reason)
            print(f"[{pfx}] ✗ {self._failure_reason}")
            self.shutdown()
            return False

        print(f"[{pfx}] ✓ Learner buffer ready")
        if self.use_recorder:
            self._recorder_worker = self.worker_discovery.discover_recorder()
            if self._recorder_worker is None:
                print(f"[{pfx}] ✗ evaluation.recorder set but this node has no idle recorder-role worker "
                      f"(start the pool with `dex_scale serve --recorder GPU:IDX`) — shutting down")
                self.shutdown()
                return False
            settings = self.evaluation_settings
            if not self.rollout_manager.submit_recorder(
                self._recorder_worker, self._get_rollout_script_path(),
                envs=settings.recorder_envs, video_source=settings.recorder_video_source,
                every_versions=settings.recorder_every_versions, video_length=settings.recorder_video_length,
                wandb=settings.wandb,
            ):
                print(f"[{pfx}] ✗ clip recorder submission failed — shutting down")
                self.shutdown()
                return False
        if self.evaluation_settings is not None:
            self.evaluation_manager = EvaluationManager(
                self.evaluation_settings,
                run_dir=str(Path(self.logdir) / self.run_name),
                task=self.learner_task,
                learner=self.learner_name,
                learner_gpus=self.learner_gpus,
                setup_scripts=self.rollout_setup_script,
                enable_http=self.enable_http,
                dex_server_port=self.dex_server_port,
            )
            print(f"[{pfx}] ✓ Evaluation scheduled every {self.evaluation_settings.every_checkpoints} checkpoint(s)")
        self._write_state_file()

        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

        print("\n" + "=" * 80)
        print(f"[{pfx}] ✓ System started successfully")
        print("=" * 80 + "\n")
        return True

    def run(self) -> int:
        """Block until training completes or is interrupted.

        Returns the learner's exit code: 0 if it completed, non-zero if it
        failed. Callers (e.g. ``launch --wait``) propagate this so a crashed
        learner reports failure instead of the orchestrator always exiting 0.
        """
        pfx = self._LOG_PREFIX
        print(f"[{pfx}] Monitoring training... (Ctrl+C to stop)\n")
        rc = 0

        try:
            while self.running and not self.shutdown_requested:
                with self._learner_lifecycle_lock:
                    if not self._learner_monitor_paused and not self.learner_manager.is_alive():
                        exit_code = self.learner_manager.get_exit_code()
                        learner_info = self.learner_manager.get_info()

                        if exit_code == 0:
                            learner_info.status = ProcessStatus.STOPPED
                        elif learner_info.status != ProcessStatus.FAILED:
                            learner_info.status = ProcessStatus.FAILED

                        if learner_info.status == ProcessStatus.FAILED:
                            print(f"[{pfx}] ✗ Learner failed (exit code: {exit_code}), shutting down")
                            rc = exit_code or 1
                            break
                        elif learner_info.status == ProcessStatus.STOPPED:
                            if self.auto_shutdown_on_complete:
                                print(f"[{pfx}] ✓ Learner completed, auto-shutdown enabled")
                                break
                            print(f"[{pfx}] Learner stopped but auto-shutdown disabled, continuing...")
                        else:
                            print(f"[{pfx}] ✗ Learner process died unexpectedly, shutting down")
                            rc = 1
                            break

                # A rollout whose script was moved to script_failed_* stays STARTING in
                # tracking until errors are collected, so without this the summary reports
                # a dead rollout as still starting for the life of the run.
                self.rollout_manager.collect_errors()

                learner_info = self.learner_manager.get_info()
                self.status_reporter.print_status(
                    learner_info=learner_info,
                    rollout_assignments=self.rollout_manager.rollout_assignments,
                    force=False,
                )
                time.sleep(0.5)

        except KeyboardInterrupt:
            print(f"\n[{pfx}] Received interrupt signal")

        finally:
            self.shutdown()
        return 1 if self._failure_reason else rc

    def shutdown(self) -> None:
        """Stop all processes and clean up."""
        # Readiness waits hold the lifecycle lock. Signal cancellation first so
        # they can exit and let final teardown acquire it promptly.
        self.shutdown_requested = True
        if self._control is not None:
            self._control.close()
            self._control = None
        with self._learner_lifecycle_lock:
            if self._shutdown_complete:
                return
            self.running = False
            try:
                stop_requested = self.learner_manager.request_experiment_stop()
            except Exception as error:
                stop_requested = False
                self._failure_reason = self._failure_reason or f"Could not request learner stop: {error}"
                print(f"[{self._LOG_PREFIX}] {self._failure_reason}; continuing process cleanup")

        pfx = self._LOG_PREFIX

        print("\n" + "=" * 80)
        print(f"[{pfx}] Shutting down...")
        print("=" * 80)

        print(f"[{pfx}] Stopping rollout assignments...")
        with self._rollout_mutation_lock:
            remote_claims = self._remote_collector_claims()
            self.rollout_manager.stop_all_rollouts(wait_for_idle=False)
            self._release_remote_claims(remote_claims)

        # Soft "rollouts complete" path: wait for the learner's
        # synchronous W&B sync in on_shutdown before SIGINT. Ctrl+C
        # skips this so interactive interrupts stay responsive.
        if stop_requested and self._monitor_triggered_shutdown and self.learner_manager.is_alive():
            graceful_timeout = float(self.learner_graceful_exit_timeout)
            print(f"[{pfx}] Waiting up to {graceful_timeout:.0f}s for learner to exit "
                  f"cleanly (W&B sync + buffer/policy cleanup)...")
            if self.learner_manager.wait_for_exit(graceful_timeout):
                print(f"[{pfx}] ✓ Learner exited cleanly")
            else:
                print(f"[{pfx}] Learner did not exit within {graceful_timeout:.0f}s — "
                      f"escalating to signal-based stop")

        print(f"[{pfx}] Stopping learner...")
        learners_stopped = self.learner_manager.stop()
        if not learners_stopped:
            self._failure_reason = self._failure_reason or "Learner process cleanup was not confirmed"

        learner_info = self.learner_manager.get_info()
        self.status_reporter.print_summary(
            learner_info=learner_info,
            rollout_assignments=self.rollout_manager.rollout_assignments,
        )

        # Collect error details from failed rollouts before writing state
        try:
            self.rollout_manager.collect_errors()
        except Exception:
            pass

        # Write final state file (captures errors from failed rollouts/learner)
        try:
            self._write_state_file()
        except Exception:
            pass

        print("=" * 80)
        if learners_stopped:
            print(f"[{pfx}] ✓ Shutdown complete")
        else:
            print(f"[{pfx}] ✗ Shutdown incomplete: {self._failure_reason}")
        print("=" * 80 + "\n")

        self._shutdown_complete = learners_stopped

    def learner_status(self) -> dict[str, Any]:
        """Return control-plane state without waiting for a lifecycle operation."""
        learner = self.learner_manager.lifecycle_status()
        from dex_scale.lifecycle.learner_session import LearnerSession
        from dex_scale.lifecycle.modification import modification_status
        status = {
            "modification": modification_status(LearnerSession(self.learner_manager.buffer_name), learner["generation"]),
            "experiment_name": self.experiment_name, "run_name": self.run_name,
            "orchestrator_pid": os.getpid(), "node_rank": self.rank, "node_world_size": self.world_size,
            "learner_gpus": self.learner_gpus, "learner_pid": learner["pid"],
            "rollout_gpus": sorted({request.assigned_gpu for request in self.rollout_manager.get_active_rollouts()},
                                   key=lambda gpu: int(gpu.split(":")[1])),
            "learner_alive": learner["alive"], "monitor_paused": self._learner_monitor_paused,
            "state": learner["state"], "generation": learner["generation"],
            "training_started": learner["training_started"],
            "learner_exit_code": self.learner_manager.get_exit_code(),
            "error": self._failure_reason,
            "restart_supported": learner["restart_supported"], "rollout_stage": self.rollout_stage,
        }
        if self.elastic:
            status["elastic"] = learner["elastic"]
        return status

    def resize(self, *, gpus: list[str], server: str | None = None, shrink: bool = False,
               collectors: list[str] | None = None, task: str | None = None) -> dict[str, Any]:
        """Add or remove the listed learner GPUs; omit server to resize locally.

        Data never crosses nodes, so a node is useful to the job only with both
        roles present. Expanding to a node that has no learner of this job yet
        must name at least one collector GPU there (``collectors``, running
        ``task`` or the job's lead task); the collectors are submitted first so
        they attach the moment the node's allocation appears, and are removed
        again if the learner admission fails. Shrinking a node's last learner
        while the job still has collectors on that node is refused: remove them
        first with ``rollout remove --server``.
        """
        if not self.elastic:
            raise ValueError("Start the experiment with elastic=True to resize its learners")
        if not self.running or self.shutdown_requested:
            raise RuntimeError("Cannot resize an orchestrator that is not running")
        manager = cast("ElasticLearnerManager", self.learner_manager)
        node = "local" if server is None else server
        learners_on_node = [p for p in manager.topology.learners if p.node == node]
        collectors_on_node = [r for r in tuple(self.rollout_manager.rollout_assignments.values())
                              if r.dex_worker.get("server") == server]
        if shrink:
            if collectors:
                raise ValueError("collectors are admitted with a node's first learner, not on shrink")
            if collectors_on_node and {p.slot for p in learners_on_node} <= set(gpus):
                raise ValueError(
                    f"shrinking the last learner of {node} would strand {len(collectors_on_node)} collector(s) "
                    f"there; remove them first with `rollout remove"
                    + (f" --server {server}`" if server else "`"))
        elif not learners_on_node:
            if not collectors:
                raise ValueError(
                    f"{node} has no learner of this job yet: expanding to a new node needs at least one learner "
                    f"and one collector there; pass collectors=[cuda:M, ...] (and task)")
        elif collectors:
            raise ValueError(f"{node} already runs a learner of this job; add collectors with `rollout add`")
        admitted: list[dict] = []
        warnings: list[str] = []
        with self._learner_lifecycle_lock:
            try:
                if collectors and not shrink:
                    task = task or self.rollout_manager.tasks[0]
                    # The cohort trains in lockstep: a learner whose node's collectors cannot
                    # fill one batch per horizon makes every rank wait for its extra horizons.
                    batch = self.learner_batch_slots or 0
                    per_horizon = len(collectors) * self.rollout_manager.envs_per_rollout
                    if batch and per_horizon * 1 < batch * len(gpus):
                        warnings.append(
                            f"{node}: {len(collectors)} collector(s) deliver {per_horizon} slots per horizon for "
                            f"{len(gpus)} learner(s) needing {batch} each per update; the whole cohort will pace at "
                            f"{-(-batch * len(gpus) // per_horizon)} horizons per update")
                        print(f"[{self._LOG_PREFIX}] resize: {warnings[-1]}")
                    for gpu in collectors:
                        # Collectors first: they wait for the node's allocation and attach when it appears.
                        admitted.append(self.add_rollout(task, gpu, server=server, wait_seconds=0.0))
                result = manager.resize(gpus=gpus, server=server, shrink=shrink)
                return {**result, "warnings": warnings} if warnings else result
            except BaseException:
                for record in admitted:
                    try:
                        self.remove_rollout(worker_id=record["worker_id"], server=server)
                    except (ValueError, RuntimeError) as error:
                        print(f"[{self._LOG_PREFIX}] could not withdraw collector {record['worker_id']} "
                              f"after a failed expansion: {error}")
                raise
            finally:
                self._write_state_file()

    def modify_learner(self, request: dict) -> dict:
        """Enqueue once on the global coordinator; learner ranks own validation/apply."""
        from dex_scale.lifecycle.learner_session import LearnerSession
        from dex_scale.lifecycle.modification import ModificationMailbox

        if self.elastic:
            raise ValueError("Live learner modification requires fixed learner membership")
        if self.learner_name != "dex_rl":
            raise ValueError("live modification is supported by the dex_rl adapter only")
        if self.rank != 0:
            raise ValueError("live modification must be submitted to node rank zero")
        status = self.learner_status()
        if not status["learner_alive"] or status["state"] != "ready" or self._learner_monitor_paused:
            raise RuntimeError("live modification requires a ready, running learner cohort")
        if request["generations"].get("0") != status["generation"]:
            raise ValueError("learner generation changed; refresh status")
        session = LearnerSession(self.learner_manager.buffer_name)
        return ModificationMailbox(session, status["generation"]).submit(
            request, timeout=request.get("wait_seconds", 120.0))

    def prepare_learner_change(self, *, intent: str, checkpoint: str | None = None,
                               fresh_start: bool = False,
                               learner_config: str | None = None) -> tuple[bool, str | None]:
        """Validate locally and pause monitoring before any node signals its learner."""
        if intent not in {"stop", "start", "restart"}:
            raise ValueError("learner intent must be stop, start or restart")
        if self.elastic:
            raise ValueError("Elastic jobs use resize; learner stop/start is not supported for an elastic cohort")
        config_digest = None
        with self._learner_lifecycle_lock:
            if not self.running or self.shutdown_requested:
                raise RuntimeError("orchestrator is not running")
            if intent == "start":
                learner = self.learner_manager.lifecycle_status()
                if learner["alive"] or learner["state"] != "waiting":
                    raise RuntimeError("start requires a stopped learner with a confirmed client drain")
            was_monitor_paused = self._learner_monitor_paused
            was_pruning_paused = self.learner_manager.set_checkpoint_pruning_paused(True)
            self._learner_monitor_paused = True
            try:
                # The pruning fence precedes validation: a periodic save between
                # prepare and stop must not remove the selected checkpoint.
                if intent in {"start", "restart"}:
                    config_digest = self.learner_manager.validate_restart(
                        checkpoint=checkpoint, fresh_start=fresh_start, learner_config=learner_config)
                self._write_state_file()
            except BaseException:
                self._learner_monitor_paused = was_monitor_paused
                self.learner_manager.set_checkpoint_pruning_paused(was_pruning_paused)
                raise
            self._learner_pruning_was_paused = was_pruning_paused
            return was_monitor_paused, config_digest

    def start_replacement_learner(self, *, checkpoint: str | None = None, fresh_start: bool = False,
                                  learner_config: str | None = None,
                                  expected_learner_config_digest: str | None = None) -> bool:
        """Start this node after the cohort drained; keep monitoring paused until all are ready."""
        with self._learner_lifecycle_lock:
            if not self.running or self.shutdown_requested or not self._learner_monitor_paused:
                raise RuntimeError("replacement requires a prepared, running orchestrator")
            try:
                if not cast(LearnerManager, self.learner_manager).start_replacement(
                    checkpoint=checkpoint, fresh_start=fresh_start, learner_config=learner_config,
                    expected_learner_config_digest=expected_learner_config_digest):
                    return False
                # A replacement joins a fresh rendezvous and, under the barrier,
                # waits for every node again: same bound as the first boot.
                ready = self.learner_manager.wait_for_ready(
                    timeout=self.effective_startup_timeout, abort_check_fn=lambda: self.shutdown_requested)
                return bool(ready and not self.shutdown_requested)
            finally:
                self._write_state_file()

    def finish_learner_change(self, *, resume: bool, abort: bool = False) -> None:
        """Resume monitoring only once the coordinator verified readiness on every node."""
        with self._learner_lifecycle_lock:
            if self.shutdown_requested:
                raise RuntimeError("experiment is shutting down")
            if resume:
                learner = self.learner_manager.lifecycle_status()
                if not learner["alive"] or learner["state"] != "ready":
                    raise RuntimeError("cannot resume monitoring before learner readiness")
            self._learner_monitor_paused = not resume
            self._write_state_file()
            if abort:
                self.learner_manager.set_checkpoint_pruning_paused(self._learner_pruning_was_paused)
            elif resume:
                self.learner_manager.set_checkpoint_pruning_paused(False)

    def stop_learner(self) -> bool:
        """Stop training while loaded rollout scripts wait for a replacement.

        Unlike final shutdown, this preserves the experiment session. The gap
        may be arbitrarily long; call restart_learner when its checkpoint is ready.
        """
        if self.elastic:
            raise ValueError("Elastic jobs use resize; learner stop/start is not supported for an elastic cohort")
        with self._learner_lifecycle_lock:
            if not self.running or self.shutdown_requested:
                raise RuntimeError("cannot stop a learner after its orchestrator has stopped")
            if self.world_size > 1 and not self._learner_monitor_paused:
                raise ValueError("multi-node learners must stop together through dex_scale learner stop")
            self.learner_manager.set_checkpoint_pruning_paused(True)
            self._learner_monitor_paused = True
            stopped = self.learner_manager.stop(sigint_timeout=60.0)
            self._write_state_file()
            return stopped

    def restart_learner(self, *, checkpoint: str | None = None, fresh_start: bool = False,
                        **overrides: Any) -> bool:
        """Restart training while rollout scripts keep their simulator state.

        The old learner drains its IPC clients before exiting. Those clients
        await the replacement session and reconnect to its new allocations.
        The restart keeps the original environment and model configuration.
        """
        if self.world_size > 1:
            raise ValueError("multi-node learners must restart together through dex_scale learner restart")
        self.learner_manager.validate_restart(checkpoint=checkpoint, fresh_start=fresh_start, **overrides)
        with self._learner_lifecycle_lock:
            if not self.running or self.shutdown_requested:
                raise RuntimeError("cannot restart a learner after its orchestrator has stopped")
            # Keep rollouts alive if replacement setup fails so the caller can
            # repair it and retry. Only a ready replacement ends the pause.
            self._learner_monitor_paused = True
            try:
                if not cast(LearnerManager, self.learner_manager).restart(
                    checkpoint=checkpoint, fresh_start=fresh_start, **overrides):
                    return False
                ready = self.learner_manager.wait_for_ready(
                    timeout=self.effective_startup_timeout,     # fresh rendezvous + barrier: first-boot bound
                    abort_check_fn=lambda: self.shutdown_requested,
                )
                if not ready or self.shutdown_requested:
                    return False
                self.learner_manager.set_checkpoint_pruning_paused(False)
                self._learner_monitor_paused = False
                return True
            finally:
                self._write_state_file()

    def get_learner_pid(self) -> Optional[int]:
        return self.learner_manager.get_info().pid

    def get_rollout_pids(self) -> dict:
        return {
            req.worker_id: req.dex_worker.get('pid')
            for req in tuple(self.rollout_manager.rollout_assignments.values())
        }

    def print_status(self, force: bool = False) -> None:
        learner_info = self.learner_manager.get_info()
        self.status_reporter.print_status(
            learner_info=learner_info,
            rollout_assignments=self.rollout_manager.rollout_assignments,
            force=force,
        )

    def _remote_collector_claims(self) -> dict[str, list[int]]:
        """GPUs this run claimed on other nodes' DexScaleServers for its collectors."""
        claims: dict[str, set[int]] = {}
        for request in tuple(self.rollout_manager.rollout_assignments.values()):
            server = request.dex_worker.get("server")
            if server:
                claims.setdefault(server, set()).add(int(request.assigned_gpu.split(':')[-1]))
        return {server: sorted(gpus) for server, gpus in claims.items()}

    def _release_remote_claims(self, claims: dict[str, list[int]]) -> None:
        """The local DexScaleServer releases this run's claims when its script ends; remote ones must be told."""
        for server, gpus in claims.items():
            try:
                for request in tuple(self.rollout_manager.rollout_assignments.values()):
                    if request.dex_worker.get("server") == server:
                        self.rollout_manager.remove_rollout(request.worker_id)
                response = self._claims_client(server).release_workers(self.run_name, gpu_ids=gpus)
                if response.get("status") != "success":
                    raise RuntimeError(f"claim release was not confirmed: {response}")
                print(f"[{self._LOG_PREFIX}] released collector claims {gpus} on {server}")
            except Exception as error:  # noqa: BLE001 - best effort at shutdown
                print(f"[{self._LOG_PREFIX}] could not release collector claims {gpus} on {server}: {error}")

    def _claims_client(self, server: str | None = None):
        """DexServer claim client for a managed run; None for an unmanaged orchestrator.

        ``server`` selects another node's DexScaleServer for a collector placed there.
        """
        if server is None and not os.environ.get('DEX_SCRIPT_NAME'):
            return None
        from dex_scale.cluster.client import DexScaleClient
        return DexScaleClient(server or f"localhost:{self.dex_server_port}", timeout=5)

    def add_rollout(
        self,
        task: str,
        gpu: str,
        worker: dict | None = None,
        per_task_args: list[str] | None = None,
        wait_seconds: float = 0.0,
        server: str | None = None,
        asset_trees: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Admit a collector to the running job on this node, or on another node of the job.

        ``server`` names another node's DexScaleServer (``HOST:PORT``): its idle worker on
        ``gpu`` is discovered and claimed there, and the collector writes into THAT node's
        replay allocation (data never crosses nodes), so the node must already run a
        learner of this job (``learner resize --server``). Health, interruption and
        removal reach a remote collector only through its worker's HTTP endpoints.

        The new rollout joins the existing buffer (and, for an elastic job, the current
        replay routes) and begins collecting immediately. The worker's GPU is claimed for
        the run first so no other launch can take it; a failed submission releases it.

        Args:
            task: Task name to run on the new rollout worker.
            gpu:  GPU device string for the new rollout (e.g. "cuda:0").
            worker: Optional pre-selected dex worker dict.  If not provided,
                    an idle worker on ``gpu`` is discovered automatically.
            per_task_args: Override tokens for ``task`` (fixed per task for the run).
            wait_seconds: Hold the request until the collector reports running or fails at
                startup (then the admission fails with the worker's error and the collector
                is dropped); 0 returns right after submission with status ``starting``.
            asset_trees: Commit-pinned trees the task reads (``ExperimentConfig.asset_trees``
                form). They are validated here without fetching; the collector fetches them
                before construction. A tree the run already reads must keep its root. Once the
                collector is admitted they join the run's trees: later submissions carry them
                and the launch record lists them, so checkpoints record them.

        Returns:
            The admitted rollout's record (see :meth:`rollout_status`).

        Raises:
            ValueError: no idle worker on ``gpu``, or the request is inconsistent.
            RuntimeError: the orchestrator is not running, the GPU is claimed by another
                job, or the worker refused the script.
        """
        with self._rollout_mutation_lock:
            pfx = self._LOG_PREFIX

            if not self.running or self.shutdown_requested:
                raise RuntimeError("add_rollout: orchestrator is not running")
            # Task slot / override conflicts first: a busy GPU must not mask them.
            self.rollout_manager.validate_task_admission(task, per_task_args)
            if asset_trees:
                from dex_scale.utils.asset_trees import check_asset_trees

                self.rollout_manager.check_asset_trees(asset_trees)
                check_asset_trees(asset_trees, pinned_by=f"rollout add {task}")

            # Discover an idle worker if the caller didn't supply one
            if worker is None:
                from dex_scale.server import DexScaleServer
                gpu_id = gpu.split(':')[-1] if ':' in gpu else gpu

                if server is not None:
                    host, port = server.rsplit(":", 1)
                    all_workers = DexScaleServer.discover_sim_workers(server_ports=[int(port)], hosts=host)
                elif self.enable_http:
                    all_workers = DexScaleServer.discover_sim_workers(
                        server_ports=[self.dex_server_port], hosts="localhost"
                    )
                else:
                    all_workers = DexScaleServer.discover_sim_workers(include_stale=False)

                worker = next(
                    (
                        w for w in all_workers
                        if w.get('gpu_pool') == gpu_id and w.get('status') == 'idle'
                        and w.get('role', 'collector') == 'collector'
                    ),
                    None,
                )

                if worker is None:
                    raise ValueError(f"add_rollout: no idle collector worker on {gpu}"
                                     + (f" of {server}" if server else ""))

                print(f"[{pfx}] add_rollout: auto-selected worker PID={worker.get('pid')} on GPU {gpu}"
                      + (f" of {server}" if server else ""))
            if server is not None:
                worker = {**worker, "server": server}

            claims = self._claims_client(server)
            gpu_index = int(gpu.split(':')[-1])
            if claims is not None:
                # Idempotent for GPUs this run already holds; 409 when another job owns the worker.
                response = claims.claim_workers([gpu_index], self.run_name)
                if response.get('status') != 'success':
                    raise RuntimeError(f"add_rollout: could not claim {gpu} for {self.run_name}: {response.get('message')}")
            try:
                request = self.rollout_manager.add_rollout(
                    task=task,
                    gpu=gpu,
                    worker=worker,
                    script_template_path=self._get_rollout_script_path(),
                    per_task_args=per_task_args,
                    asset_trees=asset_trees,
                )
            except Exception:
                if claims is not None and not any(
                    req.assigned_gpu == gpu and req.dex_worker.get("server") == server
                    for req in tuple(self.rollout_manager.rollout_assignments.values())
                ):
                    claims.release_workers(self.run_name, gpu_ids=[gpu_index])
                raise

            print(f"[{pfx}] ✓ add_rollout: submitted rollout {request.worker_id} "
                  f"(task={task}, gpu={gpu}, idx={request.rollout_idx}" + (f", server={server})" if server else ")"))
            if server is None:
                self._restart_pool_add(gpu)  # restarts re-discover only this node's workers
            self._write_state_file()  # keep next_rollout_idx current
            request.probation = wait_seconds > 0
            if asset_trees and wait_seconds <= 0:
                self._commit_asset_trees(request)
        if wait_seconds > 0:
            self._await_admission(request, wait_seconds)
            if asset_trees:
                with self._rollout_mutation_lock:
                    self._commit_asset_trees(request)
        return self._rollout_record(request)

    def _commit_asset_trees(self, request: RolloutAssignment) -> None:
        """Add an admitted collector's trees to the run's and to its launch record.

        A collector dropped before admission takes its trees with it (they were only
        pending on its tracked request). The learner reads the record at checkpoint save.
        """
        if self.rollout_manager.rollout_assignments.get(request.worker_id) is not request:
            return  # removed while its admission was awaited
        if self.rollout_manager.commit_asset_trees(request):
            from dex_scale.cluster.launch_provenance import record_asset_trees

            record_asset_trees(self.logdir, self.run_name, self.rollout_manager.asset_trees)

    def replace_rollout(
        self, *, gpu: str | None = None, worker_id: int | None = None,
        server: str | None = None, reload_modules: list[str] | None = None,
        deps_config: dict[str, Any] | None = None,
        wait_seconds: float = 90.0,
    ) -> dict[str, Any]:
        """Replace a collector without releasing its claim or restarting the learner.

        Task arguments and replay remain unchanged. The worker reloads selected
        task modules after old environment cleanup, before reconstructing it.
        """
        from dex_scale.utils.event_journal import record_event
        from dex_scale.utils.task_reload import validate_reload_modules

        if reload_modules is not None:
            validate_reload_modules(reload_modules)
        if not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= 1800:
            raise ValueError("wait_seconds must be in [0, 1800]")
        with self._rollout_mutation_lock:
            if not self.running or self.shutdown_requested:
                raise RuntimeError("replace_rollout: orchestrator is not running")
            learner = self.learner_status()
            if not learner["learner_alive"] or learner["state"] != "ready" or learner["monitor_paused"]:
                raise RuntimeError("replace_rollout: learner must be ready")
            if (gpu is None) == (worker_id is None):
                raise ValueError("replace_rollout: specify exactly one of gpu or worker_id")
            candidates = [req for req in self.rollout_manager.rollout_assignments.values()
                          if req.dex_worker.get("server") == server
                          and (req.worker_id == worker_id if worker_id is not None else req.assigned_gpu == gpu)]
            if len(candidates) != 1:
                raise ValueError("replace_rollout: selector must match exactly one collector; use --worker_id")
            previous = candidates[0]
            record_event("rollout_replacing", run=self.run_name,
                         cause=f"worker={previous.worker_id} rollout_idx={previous.rollout_idx} "
                               f"reload_modules={reload_modules}; replay retained")
            try:
                request = self.rollout_manager.replace_rollout(
                    previous.worker_id, self._get_rollout_script_path(), reload_modules=reload_modules,
                    deps_config=deps_config)
            finally:
                self._write_state_file()
            # There is no untracked interval visible to the monitor: the new
            # STARTING assignment replaces the old one under the same lock.
        try:
            if wait_seconds > 0:
                self._await_admission(request, wait_seconds, remove_on_failure=False)
        finally:
            self._write_state_file()
        record = self._rollout_record(request)
        record_event("rollout_replaced", run=self.run_name,
                     cause=f"worker={request.worker_id} rollout_idx={request.rollout_idx} "
                           f"status={record['status']} reload_revisions={request.reload_revisions}; replay retained")
        return record

    def remove_rollout(
        self,
        gpu: str | None = None,
        worker_id: int | None = None,
        server: str | None = None,
    ) -> dict[str, Any]:
        """
        Preempt and remove a running rollout worker.

        Exactly one of ``gpu`` or ``worker_id`` must be provided.  When
        ``gpu`` is given the first rollout assigned to that GPU is selected.
        The run's claim on the GPU is released once no rollout of the run
        remains on it; launch cannot claim the worker before it is idle again.

        Returns:
            The removed rollout's record.

        Raises:
            ValueError: no such rollout, or neither selector given.
            RuntimeError: the orchestrator is not running.
        """
        with self._rollout_mutation_lock:
            pfx = self._LOG_PREFIX

            if not self.running or self.shutdown_requested:
                raise RuntimeError("remove_rollout: orchestrator is not running")

            if (gpu is None) == (worker_id is None):
                raise ValueError("remove_rollout: must specify gpu or worker_id")

            # Find the matching request
            target = None
            for req in tuple(self.rollout_manager.rollout_assignments.values()):
                if req.dex_worker.get("server") != server:
                    continue  # a GPU index names a worker only together with its node
                if worker_id is not None and req.worker_id == worker_id:
                    target = req
                    break
                if gpu is not None and req.assigned_gpu == gpu:
                    target = req
                    break

            if target is None:
                raise ValueError(f"remove_rollout: no rollout found for gpu={gpu} worker_id={worker_id}")

            record = self._rollout_record(target)
            if not self.rollout_manager.remove_rollout(target.worker_id):
                raise ValueError(f"remove_rollout: rollout {target.worker_id} is no longer tracked")
            print(f"[{pfx}] ✓ remove_rollout: removed rollout {target.worker_id} "
                  f"(task={target.task}, gpu={target.assigned_gpu})")
            claims = self._claims_client(target.dex_worker.get("server"))
            if claims is not None and not any(
                req.assigned_gpu == target.assigned_gpu and req.dex_worker.get("server") == target.dex_worker.get("server")
                for req in tuple(self.rollout_manager.rollout_assignments.values())
            ):
                claims.release_workers(self.run_name, gpu_ids=[int(target.assigned_gpu.split(':')[-1])])
            from dex_scale.utils.event_journal import record_event
            record_event("rollout_removed", run=self.run_name,
                         cause=f"task={target.task} worker={target.worker_id} gpu={target.assigned_gpu}: "
                               f"{target.last_error or 'collector removed'}")
            self._restart_pool_prune()
            self._write_state_file()
            return record

    def _lost_learner_nodes(self, requests: list[RolloutAssignment]) -> list[str]:
        """Node-local replay cannot feed learners after every producer exhausts recovery."""
        if not getattr(self, "elastic", False):
            return []
        lost = []
        for node in sorted({p.node for p in self.learner_manager.topology.learners}):
            group = [r for r in requests if (r.dex_worker.get("server") or "local") == node]
            if not any(r.status == ProcessStatus.FAILED for r in group):
                continue
            if any(r.probation or r.status not in (ProcessStatus.FAILED, ProcessStatus.STOPPED)
                   or (r.status == ProcessStatus.FAILED
                       and r.can_restart(self.rollout_manager.max_restarts)) for r in group):
                continue
            lost.append(node)
        return lost

    def _drop_failed_admitted_tasks(self, requests: list[RolloutAssignment]) -> None:
        """Forget collectors of a non-authored task once none of them can run or restart."""
        authored = set(self.rollout_manager.tasks)
        by_task: dict[str, list[RolloutAssignment]] = {}
        for request in requests:
            if request.task and request.task not in authored:
                by_task.setdefault(request.task, []).append(request)
        for task, group in by_task.items():
            if getattr(self, "elastic", False):
                nodes = {p.node for p in self.learner_manager.topology.learners}
                if any((r.dex_worker.get("server") or "local") not in nodes for r in group):
                    # Admission submits collectors before committing their learner node.
                    # Keep failures visible to the node check after that commit.
                    continue
            if any(request.probation or request.status not in (ProcessStatus.FAILED, ProcessStatus.STOPPED)
                   or (request.status == ProcessStatus.FAILED
                       and request.can_restart(self.rollout_manager.max_restarts))
                   for request in group):
                continue
            print(f"[{self._LOG_PREFIX}] ✗ Admitted task {task!r} lost all its collectors; dropping them, training continues")
            for request in group:
                if request.worker_id in self.rollout_manager.rollout_assignments:
                    try:
                        self.remove_rollout(worker_id=request.worker_id, server=request.dex_worker.get('server'))
                    except (ValueError, RuntimeError) as error:
                        print(f"[{self._LOG_PREFIX}] could not drop collector {request.worker_id}: {error}")

    def _restart_pool_add(self, gpu: str) -> None:
        if gpu not in self.worker_discovery.rollout_gpus:
            self.worker_discovery.rollout_gpus = [*self.worker_discovery.rollout_gpus, gpu]

    def _restart_pool_prune(self) -> None:
        """Keep authored GPUs and every GPU that still hosts a collector in the restart pool."""
        live = {req.assigned_gpu for req in tuple(self.rollout_manager.rollout_assignments.values())}
        authored = set(self.rollout_gpus or [])
        self.worker_discovery.rollout_gpus = [
            gpu for gpu in self.worker_discovery.rollout_gpus if gpu in authored or gpu in live
        ]

    def _await_admission(
        self, request: RolloutAssignment, wait_seconds: float, *, remove_on_failure: bool = True,
    ) -> None:
        """Hold the admission until the collector runs, fails at startup, or the wait expires.

        The monitor thread keeps probing health; a request under probation is not restarted
        there. A startup failure is the operator's error (bad task, overrides, GPU), so it is
        reported on the add request and the collector is dropped instead of restarted.
        """
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if not self.running or self.shutdown_requested:
                raise RuntimeError("collector admission interrupted by experiment shutdown")
            if request.status == ProcessStatus.RUNNING and request.setup_complete:
                request.probation = False
                return
            if request.status in (ProcessStatus.FAILED, ProcessStatus.STOPPED):
                error = (request.last_error or "the worker reported no error text").strip().splitlines()
                detail = " | ".join(error[-3:])
                if remove_on_failure:
                    self.remove_rollout(worker_id=request.worker_id, server=request.dex_worker.get('server'))
                    request.probation = False
                else:
                    request.mark_failed()
                raise RuntimeError(f"collector for {request.task!r} on {request.assigned_gpu} "
                                   f"{'exited' if request.status == ProcessStatus.STOPPED else 'failed'} "
                                   f"at startup: {detail}")
            time.sleep(0.5)
        if remove_on_failure:
            request.probation = False

    def _rollout_record(self, req: RolloutAssignment) -> dict[str, Any]:
        return {
            "worker_id": req.worker_id,
            "worker_index": req.dex_worker.get("worker_index"),
            "port": req.dex_worker.get("port"),
            "server": req.dex_worker.get("server"),
            "gpu": req.assigned_gpu,
            "task": req.task,
            "task_index": (self.rollout_manager.task_index_map or {}).get(req.task),
            "rollout_idx": req.rollout_idx,
            "status": req.status.value,
            "setup_complete": req.setup_complete,
            "held_for_retry": req.replacement and req.probation,
            "submission_uncertain": req.submission_uncertain,
            "restart_count": req.restart_count,
            "reload_modules": (self.rollout_manager.reload_modules if req.reload_modules is None else req.reload_modules),
            "reload_revisions": dict(req.reload_revisions),
            "dependency_revisions": dict(req.dependency_revisions),
            "script_name": Path(req.script_path).name if req.script_path else None,
            **({"error": req.last_error} if req.last_error else {}),
        }

    def rollout_status(self) -> list[dict[str, Any]]:
        """Every collector this node's orchestrator tracks, in admission order."""
        return [self._rollout_record(req) for req in tuple(self.rollout_manager.rollout_assignments.values())]

    def get_shared_objects(self) -> tuple:
        learner_info = self.learner_manager.get_info()
        return (learner_info.buffer_name, learner_info.policy_name)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reconcile_rollout_submissions(self) -> None:
        import requests

        for request in self.rollout_manager.reconcile_submissions():
            try:
                self.remove_rollout(worker_id=request.worker_id, server=request.dex_worker.get('server'))
            except (RuntimeError, requests.RequestException) as error:
                print(f"[{self._LOG_PREFIX}] Collector cleanup still unconfirmed: {error}")

    def _monitor_loop(self) -> None:
        """Background loop: health-check rollouts and restart failed ones."""
        pfx = self._LOG_PREFIX
        print(f"[{pfx}] Started monitoring loop")

        while self.running and not self.shutdown_requested:
            try:
                if self.evaluation_manager is not None and self.evaluation_manager.poll() is not None:
                    self._write_state_file()

                with self._rollout_mutation_lock:
                    self._reconcile_rollout_submissions()
                    failed_rollouts = self.rollout_manager.check_rollout_health()

                    # A held collector belongs to its operator command, not automatic recovery.
                    failed_rollouts = [request for request in failed_rollouts if not request.probation]
                    if failed_rollouts:
                        available_workers = self.worker_discovery.discover_workers(for_restart=True)
                        for request in failed_rollouts:
                            success = self.rollout_manager.restart_rollout_assignment(
                                request,
                                self._get_rollout_script_path(),
                                available_workers=available_workers,
                            )
                            if success:
                                # Discovery is one snapshot for the whole recovery pass.
                                # Do not submit another request to the worker just assigned.
                                available_workers = [
                                    worker for worker in available_workers
                                    if worker["pid"] != request.dex_worker["pid"]
                                ]
                            else:
                                print(f"[{pfx}] Rollout {request.worker_id} recovery attempt failed")

                    requests = list(self.rollout_manager.rollout_assignments.values())
                    lost_nodes = self._lost_learner_nodes(requests)
                    if lost_nodes:
                        self._failure_reason = (
                            f"Learner nodes lost all collectors after recovery: {lost_nodes}; "
                            "node-local replay has no remaining producers")
                        from dex_scale.utils.event_journal import record_event
                        record_event('failure', run=self.run_name, cause=self._failure_reason)
                        print(f"[{pfx}] ✗ {self._failure_reason}")
                        self._monitor_triggered_shutdown = True
                        self.shutdown_requested = True
                        break
                    # Only AUTHORED tasks are owed collectors. A task admitted on the go whose
                    # collectors all failed is dropped (claims released) and the job goes on;
                    # the operator sees the failure in `rollout status` and the orchestrator log.
                    self._drop_failed_admitted_tasks(requests)
                    requests = list(self.rollout_manager.rollout_assignments.values())
                    authored = set(self.rollout_manager.tasks)
                    lost_tasks = sorted({request.task for request in requests if request.task in authored}
                                        - {request.task for request in requests
                                           if request.probation
                                           or request.status not in (ProcessStatus.FAILED, ProcessStatus.STOPPED)
                                           or (request.status == ProcessStatus.FAILED
                                               and request.can_restart(self.rollout_manager.max_restarts))})
                    # Each node requires its assigned contribution to remain available.
                    # Losing it is a failed run, even if another node serves that task.
                    if lost_tasks and (
                        any(request.status == ProcessStatus.FAILED and request.task in lost_tasks
                            for request in requests)
                        or any(request.status not in (ProcessStatus.FAILED, ProcessStatus.STOPPED)
                               for request in requests)
                    ):
                        self._failure_reason = f"Tasks lost all local collectors after recovery: {lost_tasks}"
                        from dex_scale.utils.event_journal import record_event
                        record_event('failure', run=self.run_name, cause=self._failure_reason)
                        print(f"[{pfx}] ✗ {self._failure_reason}")
                        self._monitor_triggered_shutdown = True
                        self.shutdown_requested = True
                        break

                    total_rollouts = len(self.rollout_manager.rollout_assignments)
                    completed_rollouts = sum(
                        1 for req in tuple(self.rollout_manager.rollout_assignments.values())
                        if req.status == ProcessStatus.STOPPED and not req.probation
                    )
                    failed_rollouts_count = sum(
                        1 for req in tuple(self.rollout_manager.rollout_assignments.values())
                        if req.status == ProcessStatus.FAILED and not req.probation
                        and not req.can_restart(self.rollout_manager.max_restarts)
                    )

                    if total_rollouts > 0 and (completed_rollouts + failed_rollouts_count) == total_rollouts:
                        if failed_rollouts_count > 0:
                            print(f"\n[{pfx}] ✗ All {total_rollouts} rollouts stopped "
                                  f"(completed: {completed_rollouts}, failed: {failed_rollouts_count})")
                        else:
                            print(f"\n[{pfx}] ✓ All {total_rollouts} rollouts completed successfully")
                        self._monitor_triggered_shutdown = True
                        self.shutdown_requested = True
                        break

                time.sleep(self.health_check_interval)

            except Exception as e:
                print(f"[{pfx}] Monitor loop error: {e}")
                time.sleep(self.health_check_interval)

    def _get_rollout_script_path(self) -> str:
        import dex_scale.runners as runners
        return str(Path(runners.__file__).parent / "rollout.py")

    # ------------------------------------------------------------------
    # State file: diagnostics only; collector changes use the control server.
    # ------------------------------------------------------------------

    def _state_file_path(self) -> Path:
        state_dir = Path(self.logdir) / self.run_name
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir / "orchestrator.json"

    def _write_state_file(self) -> None:
        script_name = os.environ.get('DEX_SCRIPT_NAME', self.run_name)
        state = {
            "name": script_name,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "buffer_name": self.buffer_name,
            "envs_per_rollout": self.envs_per_rollout,
            "learner_name": self.learner_name,
            "rollout_name": self.rollout_name,
            "error": self._failure_reason,
            "setup_scripts": self.rollout_setup_script or [],
            "task_args": self.rollout_manager.task_args,
            "per_task_args": self.rollout_manager.per_task_args or {},
            "config_file": self.rollout_manager.config_file,
            "enable_http": self.enable_http,
            "dex_server_port": self.dex_server_port,
            "total_rollouts": self.rollout_manager.total_rollouts,
            "next_rollout_idx": self.rollout_manager._next_rollout_idx,
            "max_num_tasks": getattr(self.rollout_manager, 'max_num_tasks', 0),
            "task_index_map": getattr(self.rollout_manager, 'task_index_map', None),
            "learner_gpus": self.learner_gpus,
            "learner_task": self.learner_task,
            "evaluation": self.evaluation_manager.state() if self.evaluation_manager is not None else None,
            "recorder": (
                {"slot": f"{self._recorder_worker.get('gpu_pool')}:{self._recorder_worker.get('worker_index')}",
                 "pid": self._recorder_worker.get("pid"), "port": self._recorder_worker.get("port"),
                 "gpu": self._recorder_worker.get("gpu_pool"), "visualizer": self._recorder_worker.get("visualizer"),
                 "rerun_web_port": self._recorder_worker.get("rerun_web_port"),
                 "rerun_grpc_port": self._recorder_worker.get("rerun_grpc_port")}
                if self._recorder_worker is not None else None
            ),
            "learner_monitor_paused": self._learner_monitor_paused,
            "learner": self.learner_status(),
            "pid": os.getpid(),
            "rollouts": self.rollout_status(),
        }
        path = self._state_file_path()
        path.write_text(json.dumps(state, indent=2))
        print(f"[{self._LOG_PREFIX}] State file written: {path}")

    def _signal_handler(self, signum, frame) -> None:
        print(f"\n[{self._LOG_PREFIX}] Received signal {signum}")
        self.shutdown_requested = True

    def _atexit_cleanup(self) -> None:
        if not self.shutdown_requested:
            self.shutdown()

    def _print_process_output(self, stream, name: str) -> None:
        try:
            for line in stream:
                if line:
                    line = line.rstrip()
                    if "Policy updated:" in line:
                        continue
                    print(f"[{name}] {line}")
        except Exception:
            pass
