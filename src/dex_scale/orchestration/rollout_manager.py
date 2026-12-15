"""
Rollout assignment management for distributed training.

This module handles the lifecycle of rollout assignments including:
- Submission to dex workers
- Health monitoring
- Auto-restart on failure
- Cleanup
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from dex_scale.cluster.config import DepsConfig
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment
from dex_scale.server.worker_pool_manager import parse_per_worker_map
from dex_scale.sim_worker.script_executor import CREATE_NEW_STAGE_MARKER, REUSE_SIM_MARKER
from dex_scale.utils.env_info_sharing import EnvInfoSharing, MetadataConnection
from dex_scale.utils.event_journal import record_event
from dex_scale.utils.paths import project_root
from dex_scale.utils.script_utils import finished_script_marker, inject_cli_args, publish_script
from dex_scale.utils.startup_budgets import STARTUP_TIMEOUT_S
from dex_scale.utils.surgery_metadata import validate_obs_stats
from dex_scale.utils.task_reload import validate_reload_modules

# Per-node stride for cross-node seed uniqueness; max 1000 rollouts/node.
GLOBAL_ROLLOUT_STRIDE = 1000


def parse_preset_spec(flag: str, tokens: list[str] | None) -> tuple[str | None, dict[str, str]]:
    """Split a rollout preset flag's tokens into (name for every worker, per-slot map).

    One bare name applies to every rollout worker; ``GPU:IDX:NAME`` tokens select
    per pool worker slot. The two forms do not mix, so a stray bare token cannot
    silently become a global default. ``flag`` names the offending option in errors.
    """
    if not tokens:
        return None, {}
    per_slot = [token for token in tokens if token.count(":") >= 2]
    if not per_slot:
        if len(tokens) != 1 or not tokens[0].strip():
            raise ValueError(f"{flag} takes one preset name for all workers, got {tokens}")
        return tokens[0], {}
    if len(per_slot) != len(tokens):
        raise ValueError(f"{flag} mixes a bare name with GPU:IDX:NAME tokens: {tokens}")
    return None, parse_per_worker_map(tokens)


def parse_physics_spec(tokens: list[str] | None) -> tuple[str | None, dict[str, str]]:
    """``--physics`` tokens as (name for every worker, per-slot map); see :func:`parse_preset_spec`."""
    return parse_preset_spec("--physics", tokens)


def parse_camera_renderer_spec(tokens: list[str] | None) -> tuple[str | None, dict[str, str]]:
    """``--enable_cameras`` tokens as (name for every worker, per-slot map); see :func:`parse_preset_spec`."""
    default, by_slot = parse_preset_spec("--enable_cameras", tokens)
    if default is None and not by_slot:
        return default, by_slot
    from dex_scale.utils.camera_presets import renderer_needs_kit

    for name in ([default] if default is not None else by_slot.values()):
        renderer_needs_kit(name)
    return default, by_slot


IDLE_WITHOUT_MARKER_S = 30.0


class RolloutManager:
    """Manages rollout worker requests and their lifecycle."""
    
    def __init__(
        self,
        tasks: List[str],
        envs_per_rollout: int,
        buffer_name: str,
        rollout: str | None = None,
        max_restarts: int = 3,
        task_args: Optional[List[str]] = None,
        per_task_args: Optional[Dict[str, List[str]]] = None,
        hooks_json: Optional[str] = None,
        asset_trees_json: str | None = None,
        logdir: Optional[str] = None,
        run_name: Optional[str] = None,
        config_file: Optional[str] = None,
        setup_script: Optional[List[str]] = None,
        seed: Optional[int] = None,
        random_rollout_seeds: bool = True,
        rank: int = 0,
        enable_http: bool = False,
        startup_timeout: float = STARTUP_TIMEOUT_S,
        # Rollout policy transport (async PPO): "auto"/"alias"/"copy".
        policy_sync_strategy: str = "auto",
        elastic: bool = False,
        physics: list[str] | None = None,
        camera_renderer: list[str] | None = None,
        reuse_sim: bool = False,
        reload_modules: list[str] | None = None,
        world_size: int = 1,
        teacher_obs_stats: Optional[Dict[str, str]] = None,
        metadata_connection: Callable[[], MetadataConnection] | None = None,
    ):
        """
        Initialize rollout manager.

        Args:
            tasks: Task(s) to cycle across rollout workers round-robin.
                   Pass a single-element list for single-task mode.
                   Pass multiple tasks for multi-task (foundational model) mode.
            envs_per_rollout: Number of environments per rollout worker
            buffer_name: Shared buffer name for learner connection
            rollout: Registered rollout implementation (default: "dex_rl")
            max_restarts: Maximum restart attempts per rollout
            task_args: Additional task arguments (Hydra overrides)
            config_file: Path to RL algorithm config file
            setup_script: Optional list of setup scripts to run before implementation initialization (executed in order)
            seed: Base random seed
            random_rollout_seeds: If True, each rollout gets seed+rollout_idx for diverse exploration.
                                  If False, all rollouts use the same seed.
            rank: Rank in distributed training (0 = master, only rank 0 discovers info tensors)
            enable_http: Enable HTTP-based health checks (default: False)
            physics: ``--physics`` tokens, see :func:`parse_physics_spec`. None leaves
                each rollout on the task's own configuration.
            camera_renderer: ``--enable_cameras`` tokens, see
                :func:`parse_camera_renderer_spec`. None keeps the task's renderer.
            reuse_sim: Submit every rollout with ``reuse_sim`` (NodeConfig.rollout_stage="reuse")
                       to adopt a compatible retained context and stage at startup. Otherwise,
                       replace them before starting. Successful rollouts retain their simulation.
            teacher_obs_stats: ``{channel: "teacher" | "own"}`` published with the initial collector
                       tasks (:meth:`declare_collector_tasks`); the learner reconciles the collectors'
                       ``teacher_obs_slices`` under it. None declares nothing.
        """
        if not tasks:
            raise ValueError("tasks must contain at least one task")
        self.tasks = tasks
        self.teacher_obs_stats = validate_obs_stats(teacher_obs_stats)
        self.envs_per_rollout = envs_per_rollout
        self.buffer_name = buffer_name
        from dex_scale.utils.role_selection import resolve_roles
        self.rollout_name = resolve_roles(rollout=rollout)[1]
        self.max_restarts = max_restarts
        self.task_args = task_args or []
        self.per_task_args: Dict[str, List[str]] = per_task_args or {}
        self.hooks_json = hooks_json
        # The run's trees: the launch's, extended by each admitted rollout add (append-only).
        self.asset_trees: dict[str, str] = json.loads(asset_trees_json) if asset_trees_json else {}
        self.logdir = logdir
        self.run_name = run_name
        self.metadata_connection = metadata_connection
        self.config_file = config_file
        self.setup_script = setup_script
        self.seed = seed
        self.random_rollout_seeds = random_rollout_seeds
        self.rank = rank
        self.world_size = world_size
        self.enable_http = enable_http
        self.startup_timeout = startup_timeout
        self.policy_sync_strategy = policy_sync_strategy
        self.elastic = elastic
        self.physics_default, self.physics_by_slot = parse_physics_spec(physics)
        self.camera_renderer_default, self.camera_renderer_by_slot = parse_camera_renderer_spec(camera_renderer)
        self.reuse_sim = reuse_sim
        self.reload_modules = [] if reload_modules is None else list(reload_modules)
        validate_reload_modules(self.reload_modules)

        # Track rollout assignments (keyed by worker PID)
        self.rollout_assignments: Dict[int, RolloutAssignment] = {}

        # Total number of rollout workers (set when assignments are created)
        self.total_rollouts: int = 0
        # Indices are never reused: a collector admitted after a removal must not
        # share a seed offset or metric slot with a live one.
        self._next_rollout_idx: int = 0

        # Multi-task identification (set by MultiTaskOrchestrator after init)
        self.task_index_map: Optional[Dict[str, int]] = None  # task name -> index
        # Reporting declarations stay fixed even when add_rollout assigns new tasks.
        self._metric_task_index_map: Optional[Dict[str, int]] = None
        self.max_num_tasks: int = 0  # 0 = disabled (single-task mode)
        self.task_map_pinned: bool = False  # declared task_slots: add_rollout never invents a slot
    
    def create_rollout_assignments(
        self,
        dex_workers: List[Dict],
        rollout_gpu: Optional[str] = None,
    ) -> List[RolloutAssignment]:
        """
        Create rollout assignments for the discovered dex workers.
        
        Args:
            dex_workers: List of available dex workers. Each worker dict can optionally 
                        have '_assigned_gpu' key for per-worker GPU assignment.
            rollout_gpu: Default GPU device for rollouts (used if worker doesn't have '_assigned_gpu')
        
        Returns:
            List of created RolloutAssignment objects
        """
        requests = []
        
        # CRITICAL: Set total_rollouts based on actual number of dex workers
        # This is used for NUM_ROLLOUTS environment variable
        self.total_rollouts = len(dex_workers)
        print(f"[Rollout] Total rollout workers (NUM_ROLLOUTS): {self.total_rollouts}")
        if len(self.tasks) > 1:
            print(f"[Rollout] Multi-task mode: cycling {len(self.tasks)} tasks across {self.total_rollouts} workers")
            for i, t in enumerate(self.tasks):
                print(f"[Rollout]   Task {i}: {t}")

        for rollout_idx, worker in enumerate(dex_workers):
            # Use the DexScaleSimWorker PID as the worker_id
            worker_pid = worker.get('pid')
            if worker_pid is None:
                print(f"[Rollout] ⚠️  Worker missing PID, skipping: {worker}")
                continue

            # Get GPU assignment (per-worker override or default)
            gpu = worker.get('_assigned_gpu', rollout_gpu)
            if gpu is None:
                print(f"[Rollout] ⚠️  Worker {worker_pid} has no GPU assigned, skipping")
                continue

            worker_seed = self._rollout_seed(rollout_idx)

            request = RolloutAssignment(
                worker_id=worker_pid,
                assigned_gpu=gpu,
                dex_worker=worker,
                status=ProcessStatus.IDLE,
                seed=worker_seed,
                rollout_idx=rollout_idx,
                task=self.tasks[rollout_idx % len(self.tasks)],
            )
            
            self.rollout_assignments[worker_pid] = request
            requests.append(request)
        self._next_rollout_idx = len(dex_workers)
        
        return requests


    def physics_for(self, worker: dict[str, Any]) -> str | None:
        """The experiment's physics selection for this slot; None keeps the task default."""
        return self._preset_for("physics", self.physics_default, self.physics_by_slot, worker)

    def camera_renderer_for(self, worker: dict[str, Any]) -> str | None:
        """The experiment's camera renderer for this slot; None keeps the task default."""
        return self._preset_for("camera renderer", self.camera_renderer_default, self.camera_renderer_by_slot, worker)

    def _preset_for(
        self, label: str, default: str | None, by_slot: dict[str, str], worker: dict[str, Any]
    ) -> str | None:
        """Per-slot selection keys by the pool slot ``gpu_pool:worker_index``; only the
        DexScaleServer HTTP discovery reports ``worker_index``, so a per-slot spec with a
        registry-discovered worker is a configuration error, not a silent default.
        """
        if not by_slot:
            return default
        worker_index = worker.get('worker_index')
        if worker_index is None:
            raise RuntimeError(
                f"Per-worker {label} needs the pool worker slot, but worker PID "
                f"{worker.get('pid')} was discovered without worker_index: only DexScaleServer HTTP "
                f"discovery reports it, the filesystem registry does not. Run the orchestrator "
                f"without --disable_http and check that --dex_server_port is the port the pool serves.")
        return by_slot.get(f"{worker.get('gpu_pool')}:{worker_index}")

    def presets_for(self, worker: dict[str, Any]) -> tuple[str | None, str | None]:
        """Experiment selections used for submission, capability checks and restart matching."""
        return self.physics_for(worker), self.camera_renderer_for(worker)

    def playback_presets(self) -> dict[str, str | None]:
        """Selections the submitted collectors run, recorded for standalone playback.

        A selector maps to its name when every collector shares it and to None when they
        differ; a selector every collector leaves to the task default is omitted.
        """
        presets: dict[str, str | None] = {}
        for selector, explicit in (("physics", self.physics_for), ("renderer", self.camera_renderer_for)):
            values: set[str | None] = set()
            for request in self.rollout_assignments.values():
                tokens = [*self.task_args, *self.per_task_args.get(request.task, [])]
                inherited = next((token.split("=", 1)[1] for token in reversed(tokens)
                                  if token.startswith(f"{selector}=")), None)
                values.add(explicit(request.dex_worker) or inherited)
            if len(values) > 1:
                presets[selector] = None
            elif values and None not in values:
                presets[selector] = values.pop()
        return presets

    def slot_map_names(self, worker: dict[str, Any]) -> bool:
        """Whether a per-slot preset entry names this worker's pool slot."""
        slot = f"{worker.get('gpu_pool')}:{worker.get('worker_index')}"
        return slot in self.physics_by_slot or slot in self.camera_renderer_by_slot

    def _supports_cameras(self, worker: dict[str, Any]) -> bool:
        """Older discovery protocols defer capability validation to env construction."""
        renderer = self.presets_for(worker)[1]
        if renderer is None:
            return True
        from dex_scale.utils.camera_presets import renderer_needs_kit

        return (not renderer_needs_kit(renderer)
                or worker.get("kit_cameras_enabled") is not False)

    def _check_camera_capability(self, worker: dict[str, Any]) -> None:
        if not self._supports_cameras(worker):
            raise ValueError(
                f"Worker {worker['pid']} was started without Kit camera support. "
                "Restart the pool with dex_scale serve --enable_cameras before selecting RTX cameras.")

    def order_workers_for_presets(self, dex_workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Discovered workers with the ones a per-slot entry names first.

        A run uses the first ``num_rollout_workers`` discovered workers, so without this a
        pinned slot could fall off the end of a larger pool and the entry would apply to
        nobody, depending on discovery order and which slots happened to be idle."""
        if not (self.physics_by_slot or self.camera_renderer_by_slot):
            return list(dex_workers)
        return sorted(dex_workers, key=lambda worker: not self.slot_map_names(worker))

    def declare_collector_tasks(self) -> None:
        """Publish the submitted collectors' tasks and ``teacher_obs_stats`` beside the env info.

        The learner seeds only once a collector of every one of these tasks has published its env
        extras, and reconciles them under this declaration.
        """
        EnvInfoSharing.expect_tasks(
            self.buffer_name, [request.task for request in tuple(self.rollout_assignments.values())],
            self.teacher_obs_stats)

    def check_worker_presets(self, dex_workers: list[dict[str, Any]]) -> None:
        """Fail loud before any submission on a preset that would apply to nobody.

        Resolves every worker's presets and pins each per-slot entry to a worker this run
        uses.

        Raises:
            RuntimeError: A per-slot spec is active and a worker was discovered without its
                pool slot (see :meth:`physics_for`).
            ValueError: A per-slot entry names a slot none of ``dex_workers`` occupies.
        """
        for worker in dex_workers:
            self.physics_for(worker)
            self.camera_renderer_for(worker)
            self._check_camera_capability(worker)
        if not (self.physics_by_slot or self.camera_renderer_by_slot):
            return
        slots = {f"{worker.get('gpu_pool')}:{worker.get('worker_index')}" for worker in dex_workers}
        for field, by_slot in (("physics", self.physics_by_slot), ("camera_renderer", self.camera_renderer_by_slot)):
            unmatched = sorted(set(by_slot) - slots)
            if unmatched:
                flag = "enable_cameras" if field == "camera_renderer" else field
                raise ValueError(
                    f"NodeConfig.{field} / --{flag} names worker slot(s) {unmatched} that no rollout worker "
                    f"of this run occupies; the run's slots (gpu_pool:worker_index) are {sorted(slots)}.")

    def _script_args(
        self,
        *,
        task: str,
        worker: dict[str, Any],
        worker_id: int,
        device: str,
        envs_per_rollout: int,
        rollout_idx: int,
        seed: Optional[int],
        rollout: str,
        policy_sync_strategy: str,
    ) -> List[str]:
        """``runners/rollout.py`` arguments shared by collectors and the clip recorder."""
        args = [
            "--task", task,
            "--worker_id", str(worker_id),  # Pass unique worker ID for logging
            "--envs_per_rollout", str(envs_per_rollout),
            "--device", device,
            "--buffer_name", self.buffer_name,
            "--num_rollouts", str(self.total_rollouts),  # Total number of rollout workers
            "--rollout_idx", str(rollout_idx),  # This rollout's index (0, 1, 2, ...)
            # Node rank — the rollout uses this together with
            # ROLLOUT_IDX as a global rank_offset so concurrent
            # ``set_seed(-1)`` calls across nodes don't all resolve to
            # the same ``int(time.time())``. Multi-node configs would
            # otherwise hit a cross-node seed collision identical to
            # the within-node one we just fixed.
            "--node_rank", str(self.rank),
            "--startup_timeout", str(self.startup_timeout),
            "--rollout_policy_sync_strategy", policy_sync_strategy,
        ]
        if self.elastic:
            if self.metadata_connection is None:
                raise RuntimeError("Elastic collectors require the job's metadata Store connection")
            args.extend(["--metadata_connection", json.dumps(asdict(self.metadata_connection()))])
        if self.elastic and self._is_remote(worker):
            environment = EnvInfoSharing.try_load_env_info(self.buffer_name)
            if environment is None:
                raise RuntimeError("Remote collector admission requires the running learner's environment schema")
            seal = EnvInfoSharing.load_seal(self.buffer_name)
            if seal is None:
                raise RuntimeError("Remote collector admission requires the running learner's metadata seal")
            args.extend(["--published_info_specs", json.dumps(environment[6] or {})])
            args.extend(["--env_info_name", EnvInfoSharing.job_env_info_name(self.buffer_name, self.run_name),
                         "--metadata_seal", json.dumps(asdict(seal))])
        physics = self.physics_for(worker)
        if physics is not None:
            args.extend(["--physics", physics])
        camera_renderer = self.camera_renderer_for(worker)
        if camera_renderer is not None:
            args.extend(["--enable_cameras", camera_renderer])

        # Multi-task: pass task index and max_num_tasks for one-hot task ID in observations
        if self.max_num_tasks > 0 and self.task_index_map:
            task_index = self.task_index_map.get(task)
            if task_index is not None:
                args.extend(["--task_index", str(task_index)])
                args.extend(["--max_num_tasks", str(self.max_num_tasks)])
                if self._metric_task_index_map is None:
                    self._metric_task_index_map = dict(self.task_index_map)
                args.extend(["--task_index_map", json.dumps(self._metric_task_index_map)])
        
        # Add config file (optional, will be auto-discovered if not provided)
        if self.config_file:
            args.extend(["--config", self.config_file])

        # logdir + run_name let rollout-side lifecycle hooks resolve
        # the same ``<logdir>/<run_name>`` path the learner uses, so
        # artifact-drop conventions line up across processes.
        if self.logdir:
            args.extend(["--logdir", self.logdir])
        if self.run_name:
            args.extend(["--run_name", self.run_name])

        args.extend(["--rollout", rollout])

        if seed is not None:
            args.extend(["--seed", str(seed)])

        # Add setup scripts (can be multiple)
        if self.setup_script:
            for script in self.setup_script:
                args.extend(["--setup_script", script])
        
        # Add shared task args (Hydra overrides)
        if self.task_args:
            args.extend(self.task_args)

        # Add per-task args (override or extend shared args for this task)
        if self.per_task_args and task in self.per_task_args:
            args.extend(self.per_task_args[task])

        # Lifecycle hooks (JSON-encoded HookSpec list — see
        # dex_scale.lifecycle). Same plumbing as the learner side.
        if self.hooks_json:
            args.extend(["--hooks", self.hooks_json])
        trees = self.run_asset_trees()
        if trees:
            args.extend(["--asset_trees", json.dumps(trees)])

        return args

    def submit_recorder(
        self,
        worker: dict[str, Any],
        script_template_path: str,
        *,
        envs: int,
        video_source: str,
        every_versions: int,
        video_length: int,
        wandb: bool = True,
    ) -> bool:
        """Start the dormant clip recorder (``dex_rl_recorder``) on a dedicated worker slot.

        Same environment and policy wiring as a collector, a private policy copy, no replay.
        """
        self._check_camera_capability(worker)
        from dex_scale.orchestration.evaluation_manager import video_source_needs_kit

        if video_source_needs_kit(video_source) and worker.get("kit_cameras_enabled") is False:
            raise RuntimeError(
                f"recorder video source {video_source!r} needs Kit cameras, but worker {worker['pid']} "
                f"(slot {worker['gpu_pool']}:{worker.get('worker_index')}) was started without "
                "`dex_scale serve --enable_cameras`"
            )
        args = self._script_args(
            task=self.tasks[0], worker=worker, worker_id=int(worker["pid"]), device=f"cuda:{worker['gpu_pool']}",
            envs_per_rollout=envs,
            rollout_idx=0, seed=self.seed, rollout="dex_rl_recorder", policy_sync_strategy="copy",
        )
        args.extend([
            "--recorder_video_source", video_source,
            "--recorder_every_versions", str(every_versions),
            "--recorder_video_length", str(video_length),
        ])
        if not wandb:
            args.append("--recorder_no_wandb")
        script_name = f"recorder_request_{worker['pid']}.py"
        print(f"[Recorder] Submitting clip recorder to worker {worker['pid']} "
              f"(slot {worker['gpu_pool']}:{worker.get('worker_index')}, {envs} envs, {video_source})")
        return self._submit_script(worker, script_template_path, script_name, args, label="recorder")

    def _submit_script(
        self, worker: dict[str, Any], script_template_path: str, script_name: str, args: List[str], *, label: str,
    ) -> bool:
        """Hand a worker script over HTTP or its queue directory; stage markers as for rollouts."""
        try:
            if self.enable_http and worker.get("port"):
                from dex_scale.utils.worker_requests import submit_script
                response = submit_script(
                    f"{self._worker_url(worker)}/submit",
                    json={
                        "script_path": script_template_path, "script_name": script_name, "args": args,
                        "modify_script": True, "create_new_stage": not self.reuse_sim, "reuse_sim": self.reuse_sim,
                    },
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()
                if result.get("status") != "success":
                    print(f"[{label}] ✗ submission failed: {result.get('message')}")
                    return False
                return True
            content = Path(script_template_path).read_text(encoding="utf-8")
            content = (REUSE_SIM_MARKER if self.reuse_sim else CREATE_NEW_STAGE_MARKER) + "\n" + content
            publish_script(Path(worker["script_dir"]), script_name, inject_cli_args(content, args))
            return True
        except Exception as e:
            print(f"[{label}] ✗ submission error: {e}")
            return False

    def submit_rollout_assignment(
        self,
        request: RolloutAssignment,
        script_template_path: str,
        *, deps_config: dict[str, Any] | None = None,
    ) -> bool:
        """
        Submit a rollout request to a dex worker.

        Args:
            request: RolloutAssignment to submit
            script_template_path: Path to the rollout entry script (dex_scale/runners/rollout.py)

        Returns:
            True if submitted successfully, False otherwise
        """
        reload_modules = self.reload_modules if request.reload_modules is None else request.reload_modules
        validate_reload_modules(reload_modules)
        request.start_time = time.time()
        worker = request.dex_worker
        self._check_camera_capability(worker)
        worker_pid = worker.get('pid')
        worker_port = worker.get('port')

        print(f"[Rollout] Submitting request {request.worker_id} to worker {worker_pid} (port {worker_port}, task: {request.task})")

        args = self._script_args(
            task=request.task, worker=worker, worker_id=request.worker_id, device=request.assigned_gpu,
            envs_per_rollout=self.envs_per_rollout, rollout_idx=request.rollout_idx,
            seed=request.seed, rollout=self.rollout_name, policy_sync_strategy=self.policy_sync_strategy,
        )
        if self.elastic:
            args.append("--elastic")

        # Create script content with unique name
        script_name = f"rollout_request_{worker_pid}.py"
        if self.elastic or request.dynamic_invocation or self._is_remote(worker):
            script_name = f"rollout_request_{worker_pid}_{uuid4().hex}.py"
        request.script_path = script_name

        try:
            if self.enable_http and worker_port:
                # Submit via HTTP API
                from dex_scale.utils.worker_requests import submit_script
                url = f"{self._worker_url(worker)}/submit"
                
                payload = {
                    "script_path": script_template_path,
                    "script_name": script_name,
                    "args": args,
                    "modify_script": True,
                    # A hot sim needs its stage kept; a fresh script gets a new one after it.
                    "create_new_stage": not self.reuse_sim,
                    "reuse_sim": self.reuse_sim,
                    "reload_modules": reload_modules,
                }
                
                if deps_config is not None:
                    payload["deps_config"] = deps_config
                request.submission_uncertain = True
                response = submit_script(url, json=payload, timeout=10)
                request.submission_uncertain = False
                response.raise_for_status()
                
                result = response.json()
                if result.get('status') == 'success':
                    request.script_path = result.get('script_path')
                    request.status = ProcessStatus.STARTING
                    print(f"[Rollout] ✓ Request {request.worker_id} submitted: {script_name}")
                    return True
                else:
                    print(f"[Rollout] ✗ Request {request.worker_id} failed: {result.get('message')}")
                    return False
            else:
                # Submit via filesystem (HTTP disabled)
                return self._submit_via_filesystem(request, script_template_path, script_name, args)
        
        except Exception as e:
            print(f"[Rollout] ✗ Request {request.worker_id} submission error: {e}")
            return False


    def _submit_via_filesystem(
        self,
        request: RolloutAssignment,
        script_template_path: str,
        script_name: str,
        args: List[str],
    ) -> bool:
        """Submit rollout by writing script to worker's queue directory."""
        reload_modules = self.reload_modules if request.reload_modules is None else request.reload_modules
        try:
            script_dir = Path(request.dex_worker.get('script_dir'))
            template_path = Path(script_template_path)
            
            with open(template_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # The same flags the HTTP payload carries, as the worker's leading markers.
            if self.reuse_sim:
                content = REUSE_SIM_MARKER + "\n" + content
            else:
                content = CREATE_NEW_STAGE_MARKER + "\n" + content
            
            if reload_modules:
                from dex_scale.utils.task_reload import reload_marker
                content = reload_marker(reload_modules) + "\n" + content
            if args:
                content = inject_cli_args(content, args)
            
            dest_path = publish_script(script_dir, script_name, content)
            
            request.script_path = str(dest_path)
            request.status = ProcessStatus.STARTING
            print(f"[Rollout] ✓ Request {request.worker_id} submitted: {dest_path.name}")
            return True
            
        except Exception as e:
            print(f"[Rollout] ✗ Filesystem submission error: {e}")
            return False

    _finished_marker = staticmethod(finished_script_marker)

    @staticmethod
    def _worker_host(worker: dict) -> str:
        return worker.get("host") or "localhost"

    @classmethod
    def _worker_url(cls, worker: dict) -> str:
        return f"http://{cls._worker_host(worker)}:{worker.get('port')}"

    @classmethod
    def _is_remote(cls, worker: dict) -> bool:
        """A collector on another node of the job: only its HTTP endpoints are visible here."""
        return cls._worker_host(worker) not in ("localhost", "127.0.0.1")

    def _fail_remote_startup(self, request: RolloutAssignment, status: dict) -> None:
        """Mark a STARTING remote collector failed when its worker reports the script over.

        ``status`` is the worker's idle ``/status`` reply. ``script_state`` (per-script, when the
        worker supports the query) distinguishes a crash from a clean finish; a bare idle worker
        with nothing queued after our submission is read the same way the RUNNING branch reads it.
        """
        state = status.get("script_state")
        if state in ("running", "queued") or status.get("is_busy") or status.get("queue_size"):
            return
        reason = self._remote_failure_reason(request, status)
        request.last_error = (f"remote collector ended during startup (script_state={state!r}); "
                              f"{reason or 'see the worker log on its node'}")
        print(f"[Rollout] Request {request.worker_id} {request.last_error}")
        request.mark_failed()

    @staticmethod
    def _remote_failure_reason(request: RolloutAssignment, status: dict) -> str | None:
        """Use the worker's result for this exact submission, independent of node clocks."""
        return status.get("script_error") if status.get("script_state") == "failed" else None

    def _check_filesystem_health(self, request: RolloutAssignment) -> bool:
        """Check rollout health using filesystem markers and heartbeat files."""
        if not request.script_path:
            return True
        if self._is_remote(request.dex_worker):
            # No node-local markers or heartbeat file for a remote collector: the
            # HTTP status path above is authoritative (busy = running; idle after
            # a start = finished, treated as a failure to restart).
            if request.status == ProcessStatus.STARTING:
                return time.time() - (request.start_time or 0) <= self.startup_timeout
            if request.status == ProcessStatus.RUNNING and request.last_heartbeat is not None:
                return not request.is_stale(timeout=120.0)
            return True
        
        script_path = Path(request.script_path)
        worker_pid = request.dex_worker.get('pid')
        
        # CRITICAL: Always check completed/failed directories FIRST
        # This catches immediate failures without waiting for heartbeat timeout
        logs_base = project_root() / "logs" / "dex_workers"
        # The worker renames a finished script to ``<stem>_<timestamp>.py`` when the same
        # name already sits in the folder (a re-admitted or restarted collector on the same
        # worker), so match by stem and take this attempt's newest marker.
        completed_path = self._finished_marker(logs_base / f"script_completed_{worker_pid}", script_path, request.start_time)
        failed_path = self._finished_marker(logs_base / f"script_failed_{worker_pid}", script_path, request.start_time)
        if completed_path is not None:
            print(f"[Rollout] Request {request.worker_id} completed successfully")
            request.status = ProcessStatus.STOPPED
            # Return True to indicate healthy completion (not a failure to restart)
            # The monitor loop will detect this via stopped_completed tracking
            return True
        if failed_path is not None:
            print(f"[Rollout] Request {request.worker_id} failed (found in failed folder)")
            # Read error details if available (the .error keeps the plain stem on a collision).
            error_file = self._finished_marker(failed_path.parent, script_path.with_suffix(".error"), request.start_time)
            if error_file is not None:
                try:
                    error_text = error_file.read_text().strip()
                    # Print last few lines of error for visibility
                    lines = error_text.splitlines()
                    summary = '\n'.join(lines[-5:]) if len(lines) > 5 else error_text
                    print(f"[Rollout] Error details:\n{summary}")
                    request.last_error = error_text
                except Exception:
                    pass
            request.status = ProcessStatus.FAILED
            return False
        
        # Check heartbeat file (written by rollout worker)
        heartbeat_file = Path(f"/tmp/rollout_{request.worker_id}_heartbeat")
        if heartbeat_file.exists():
            try:
                heartbeat_time = float(heartbeat_file.read_text().strip())
                if heartbeat_time >= (request.start_time or 0):
                    request.setup_complete = True
                    age = time.time() - heartbeat_time
                
                    # Update last_heartbeat for staleness checks
                    request.last_heartbeat = heartbeat_time
                
                    if age > 120:  # 2 minute timeout
                        print(f"[Rollout] Request {request.worker_id} heartbeat stale ({age:.1f}s)")
                        return False
                
                    # Healthy, mark as running
                    if request.status == ProcessStatus.STARTING:
                        request.status = ProcessStatus.RUNNING
                    return True
                
            except (ValueError, OSError):
                pass
        
        # No heartbeat yet - check if still starting
        if request.status == ProcessStatus.STARTING:
            elapsed = time.time() - (request.start_time or 0)
            # Reduced timeout for faster failure detection during startup
            if elapsed > (self.startup_timeout if request.dynamic_invocation else 30):
                print(f"[Rollout] Request {request.worker_id} startup timeout ({elapsed:.1f}s)")
                return False
            return True  # Still starting
        
        # Running but no heartbeat - check age since start
        elapsed = time.time() - (request.start_time or 0)
        if elapsed > 120:  # 2 minute timeout for running without heartbeat
            print(f"[Rollout] Request {request.worker_id} no heartbeat for {elapsed:.1f}s")
            return False
        
        return True
    
    def reconcile_submissions(self) -> list[RolloutAssignment]:
        """Recover lost submit replies using proof of this exact invocation."""
        import requests as http_requests

        finished = []
        for request in tuple(self.rollout_assignments.values()):
            if not request.submission_uncertain or not request.script_path:
                continue
            try:
                response = http_requests.get(
                    f"{self._worker_url(request.dex_worker)}/status", timeout=2.0,
                    params={"script_name": Path(request.script_path).name})
                response.raise_for_status()
                status = response.json()
            except http_requests.RequestException:
                continue
            script = Path(request.script_path)
            executing = status.get('currently_executing')
            if status.get('is_busy') and executing and Path(executing).name == script.name:
                request.submission_uncertain = False
                if not request.replacement:
                    request.probation = False
                request.status = ProcessStatus.STARTING
            elif not status.get('is_busy') and status.get('queue_size') == 0:
                if self._is_remote(request.dex_worker):
                    completed = status.get("script_state") in ("completed", "failed")
                else:
                    logs = project_root() / 'logs' / 'dex_workers'
                    completed = any(self._finished_marker(logs / f"script_{kind}_{request.dex_worker['pid']}",
                                                         script, request.start_time)
                                    for kind in ('completed', 'failed'))
                if completed:
                    if request.replacement:
                        request.submission_uncertain = False
                        request.mark_failed()
                        request.last_error = "Replacement exited before setup; inspect the worker script error"
                    else:
                        finished.append(request)
        return finished

    def _heartbeat_after_start(self, request: RolloutAssignment) -> bool:
        """True once the collector's heartbeat file is newer than this attempt's start."""
        heartbeat = Path(f"/tmp/rollout_{request.worker_id}_heartbeat")
        try:
            return float(heartbeat.read_text()) >= (request.start_time or 0)
        except (OSError, ValueError):
            return False

    def _still_executing(self, request: RolloutAssignment) -> bool | None:
        """Ask the worker itself whether this request's script is the one it is running."""
        if not request.script_path or not self.enable_http or not request.dex_worker.get('port'):
            return False
        try:
            import requests as http_requests
            response = http_requests.get(f"{self._worker_url(request.dex_worker)}/status", timeout=10)
            response.raise_for_status()
            status = response.json()
        except (http_requests.RequestException, ValueError):
            return None
        executing = status.get('currently_executing') or ''
        return bool(status.get('is_busy')) and Path(executing).name == Path(request.script_path).name

    def check_rollout_health(self) -> List[RolloutAssignment]:
        """
        Check health of all rollout assignments.
        
        Returns:
            List of failed rollout assignments
        """
        failed_requests = []
        
        for request_id, request in list(self.rollout_assignments.items()):
            if request.status == ProcessStatus.FAILED:
                if request.can_restart(self.max_restarts):
                    print(f"[Rollout] Request {request_id} is marked failed "
                          f"({request.last_error or 'no recorded error'}); scheduling a restart")
                    failed_requests.append(request)
                continue
            
            # CRITICAL: First check if worker process is still alive. A remote
            # worker's PID belongs to another node; its HTTP status is checked below.
            worker_pid = request.dex_worker.get('pid')
            if worker_pid and not self._is_remote(request.dex_worker):
                try:
                    # os.kill with signal 0 checks if process exists without killing it
                    os.kill(worker_pid, 0)
                except (OSError, ProcessLookupError):
                    # Process doesn't exist
                    print(f"[Rollout] Request {request_id} failed - worker process {worker_pid} is dead")
                    request.mark_failed()
                    failed_requests.append(request)
                    continue
            
            # For HTTP mode, check via HTTP API
            if self.enable_http:
                try:
                    import requests as http_requests
                    
                    # Use longer timeout during STARTING phase (Isaac Sim startup is slow);
                    # a remote Kit worker answers through the pod network and its own event loop.
                    timeout = 60 if request.status == ProcessStatus.STARTING else 10
                    if self._is_remote(request.dex_worker):
                        timeout = max(timeout, 30)
                    
                    response = http_requests.get(
                        f"{self._worker_url(request.dex_worker)}/status",
                        timeout=timeout,
                        params={"script_name": Path(request.script_path).name}
                        if request.script_path and self._is_remote(request.dex_worker)
                        else {},
                    )
                    
                    if response.status_code == 200:
                        status = response.json()
                        
                        # Check if our script is still running
                        if status.get('is_busy'):
                            currently_executing = status.get('currently_executing', '')
                            if request.script_path and Path(currently_executing).name == Path(request.script_path).name:
                                revisions = status.get("reload_revisions", {})
                                if revisions and revisions != request.reload_revisions:
                                    request.reload_revisions = revisions
                                    print(f"[Rollout {request_id}] Reloaded task modules: {revisions}")
                                    if self.run_name is not None:
                                        record_event("rollout_modules_reloaded", run=self.run_name,
                                                     cause=f"worker={request_id} rollout_idx={request.rollout_idx} "
                                                           f"source_sha256={revisions}")
                                dependencies = status.get("dependency_revisions", {})
                                if dependencies and dependencies != request.dependency_revisions:
                                    request.dependency_revisions = dependencies
                                    print(f"[Rollout {request_id}] Updated task checkouts: {dependencies}")
                                    if self.run_name is not None:
                                        record_event("rollout_deps_updated", run=self.run_name,
                                                     cause=f"worker={request_id} rollout_idx={request.rollout_idx} "
                                                           f"commits={dependencies}; replay retained")
                                decision = status.get("simulation_decision")
                                if decision and decision != request.simulation_decision:
                                    request.simulation_decision = decision
                                    print(f"[Rollout {request_id}] {decision}")
                                request.submission_uncertain = False
                                if not request.setup_complete:
                                    if self._is_remote(request.dex_worker):
                                        request.setup_complete = status.get("setup_complete", False)
                                    else:
                                        # A busy worker is still building its stage until the collector's
                                        # own heartbeat file is newer than this attempt. Promoting it to
                                        # RUNNING here cut the probe timeout to 10 s and let `is_stale`
                                        # restart a live collector mid-build (2026-10-11, 8063).
                                        request.setup_complete = self._heartbeat_after_start(request)
                                if request.setup_complete:
                                    request.status = ProcessStatus.RUNNING
                                    request.probation = False
                                request.last_heartbeat = time.time()
                                request.idle_since = None
                        else:
                            # Worker not busy - script has finished
                            # Check completed/failed directories to determine success vs failure.
                            # A STARTING script that already sits in the failed folder died before
                            # its first heartbeat (bad task name, overrides): report it now.
                            if request.status == ProcessStatus.STARTING and request.script_path:
                                if self._is_remote(request.dex_worker):
                                    # A remote worker has no marker folder here. Its idle /status after
                                    # this script was submitted means the script ENDED before setup
                                    # completed; the per-script state says how. Without this the
                                    # collector stayed "starting" until startup_timeout while a
                                    # lockstep cohort waited on its empty shard (c7, 2026-10-13).
                                    self._fail_remote_startup(request, status)
                                else:
                                    self._check_filesystem_health(request)
                                if request.status == ProcessStatus.FAILED:
                                    print(f"[Rollout] Request {request_id} failed during startup")
                                    failed_requests.append(request)
                            elif request.status == ProcessStatus.RUNNING:
                                # Use filesystem check to determine if completed or failed
                                self._check_filesystem_health(request)
                                
                                # If marked as FAILED, add to failed list for restart
                                if request.status == ProcessStatus.FAILED:
                                    print(f"[Rollout] Request {request_id} finished with failure")
                                    failed_requests.append(request)
                                elif request.status == ProcessStatus.STOPPED:
                                    print(f"[Rollout] Request {request_id} finished successfully")
                                    # Don't add to failed_requests - this is a clean completion
                                elif self._is_remote(request.dex_worker):
                                    request.last_error = "remote collector worker went idle"
                                    print(f"[Rollout] Request {request_id} finished on its node (idle worker)")
                                    request.mark_failed()
                                    failed_requests.append(request)
                                else:
                                    # Idle worker, no marker: the script is gone. Allow the executor
                                    # a moment to file it, then stop reporting a collector that is not there.
                                    now = time.time()
                                    if request.idle_since is None:
                                        request.idle_since = now
                                    if now - request.idle_since > IDLE_WITHOUT_MARKER_S:
                                        request.last_error = (
                                            f"worker {worker_pid} idle for {now - request.idle_since:.0f}s "
                                            "with no completed/failed marker for the script"
                                        )
                                        print(f"[Rollout] Request {request_id} vanished: {request.last_error}")
                                        request.mark_failed()
                                        failed_requests.append(request)

                except Exception as e:
                    # HTTP check failed - be lenient during STARTING
                    if request.status == ProcessStatus.STARTING:
                        # During startup, worker might be too busy to respond - this is OK
                        # Give it time (PID check above would catch worker death)
                        pass
                    else:
                        # For RUNNING requests, check staleness. A remote collector's only
                        # heartbeat is this probe, and a busy Kit worker can miss several.
                        stale_after = 300.0 if self._is_remote(request.dex_worker) else 60.0
                        if request.is_stale(timeout=stale_after):
                            print(f"[Rollout] Request {request_id} stale (no heartbeat for {stale_after:.0f}s)")
                            request.mark_failed()
                            failed_requests.append(request)
            else:
                # For non-HTTP mode, use filesystem checks
                if not self._check_filesystem_health(request):
                    request.mark_failed()
                    failed_requests.append(request)
        
            if (not request.setup_complete
                    and request.status == ProcessStatus.STARTING
                    and time.time() - (request.start_time or 0) > self.startup_timeout):
                request.last_error = f"Collector setup heartbeat missing after {self.startup_timeout}s"
                request.mark_failed()
                failed_requests.append(request)

        return failed_requests

    def restart_rollout_assignment(
        self,
        request: RolloutAssignment,
        script_template_path: str,
        available_workers: Optional[List[Dict]] = None,
    ) -> bool:
        """
        Restart a failed rollout assignment.
        
        Args:
            request: RolloutAssignment to restart
            script_template_path: Path to the rollout entry script (dex_scale/runners/rollout.py)
            available_workers: List of available workers (optional, for re-discovery)
        
        Returns:
            True if restarted successfully, False otherwise
        """
        if not request.can_restart(self.max_restarts):
            print(f"[Rollout] Request {request.worker_id} exceeded max restarts ({self.max_restarts})")
            return False

        executing = self._still_executing(request)
        if executing is None:
            print(f"[Rollout] Request {request.worker_id} liveness is unknown; not submitting a duplicate")
            return False
        if executing:
            # The collector is alive (its worker still runs this exact script); the failure was a
            # missed probe. A resubmission would queue a duplicate behind the live script.
            # Withdraw the restart.
            request.status = ProcessStatus.STARTING if not request.setup_complete else ProcessStatus.RUNNING
            request.last_heartbeat = time.time()
            request.last_error = None
            print(f"[Rollout] Request {request.worker_id} is still executing on worker "
                  f"{request.dex_worker.get('pid')}; restart withdrawn")
            return True
        request.restart_count += 1
        print(f"[Rollout] Restarting request {request.worker_id} (attempt {request.restart_count}/{self.max_restarts})")
        
        # If available workers provided, try to find a new healthy worker
        if self._is_remote(request.dex_worker):
            # A remote collector restarts on ITS node: the coordinator's list holds local workers.
            from dex_scale.server import DexScaleServer
            server = request.dex_worker["server"]
            host, port = server.rsplit(":", 1)
            try:
                available_workers = [{**w, "server": server}
                                     for w in DexScaleServer.discover_sim_workers(server_ports=[int(port)], hosts=host)]
            except Exception as error:  # noqa: BLE001 - discovery failure means no replacement right now
                print(f"[Rollout] ✗ Not restarting request {request.worker_id}: cannot discover workers on {server}: {error}")
                return False
        if available_workers is not None:
            # Extract GPU ID from assigned_gpu (e.g., "cuda:0" -> "0", "cuda:1" -> "1")
            gpu_id = request.assigned_gpu.split(':')[-1] if ':' in request.assigned_gpu else request.assigned_gpu
            
            # Filter for workers on the same GPU
            gpu_workers = [
                w for w in available_workers
                if w.get('gpu_pool') == gpu_id and w.get('status') == 'idle'
                and not any(other is not request
                            and other.dex_worker.get('pid') == w.get('pid')
                            and self._worker_host(other.dex_worker) == self._worker_host(w)
                            for other in self.rollout_assignments.values())
            ]
            
            # A restart keeps the failed rollout's backend: an idle worker whose effective
            # physics / camera renderer differ would silently retrain on another engine.
            presets = self.presets_for(request.dex_worker)
            same_backend = [w for w in gpu_workers
                            if self.presets_for(w) == presets and self._supports_cameras(w)]

            if same_backend:
                # Use the first available worker
                new_worker = same_backend[0]
                old_worker_info = f"PID {request.dex_worker.get('pid')}, port {request.dex_worker.get('port')}"
                request.dex_worker = new_worker
                print(f"[Rollout] Re-assigned from {old_worker_info} to PID {new_worker.get('pid')}, port {new_worker.get('port')}")
            elif gpu_workers:
                print(f"[Rollout] ✗ Not restarting request {request.worker_id}: no idle worker on GPU {gpu_id} "
                      f"runs its (physics, camera renderer) {presets}, and a restart must keep the backend")
                return False
            else:
                print(f"[Rollout] No idle replacement on GPU {gpu_id}; not resubmitting to the old endpoint")
                return False
        
        # Reset request state for restart
        request.status = ProcessStatus.IDLE
        request.setup_complete = False
        request.script_path = None
        request.simulation_decision = None
        request.reload_revisions = {}
        request.last_heartbeat = None  # Reset heartbeat to avoid stale detection
        request.start_time = None
        request.last_error = None
        request.idle_since = None

        # Re-submit
        success = self.submit_rollout_assignment(request, script_template_path)
        if not success:
            request.mark_failed()
        return success


    def stop_all_rollouts(self, wait_for_idle: bool = True) -> None:
        """
        Stop all running rollout assignments.
        
        Args:
            wait_for_idle: If True, wait for workers to finish current scripts
        """
        print("[Rollout] Stopping all rollout requests...")

        for request_id, request in list(self.rollout_assignments.items()):
            if request.status in [ProcessStatus.RUNNING, ProcessStatus.STARTING] or request.probation:
                try:
                    if wait_for_idle:
                        # Just mark as stopped, let scripts finish naturally
                        request.status = ProcessStatus.STOPPING
                    else:
                        self._interrupt_rollout(request)
                        request.status = ProcessStatus.STOPPING
                        print(f"[Rollout] Interrupt requested for {request_id}; completion is not yet confirmed")
                
                except Exception as e:
                    print(f"[Rollout] Error stopping request {request_id}: {e}")

    def _interrupt_rollout(self, request: RolloutAssignment) -> None:
        import requests as http_requests

        options = {}
        if self.elastic or request.dynamic_invocation:
            if request.script_path is None:
                return  # No submission exists for this job to interrupt.
            options['json'] = {'script_name': Path(request.script_path).name}
        response = http_requests.post(f"{self._worker_url(request.dex_worker)}/kill", timeout=5, **options)
        response.raise_for_status()
        result = response.json()
        if result["status"] != "success":
            raise RuntimeError(result.get("message", "Worker did not accept the interrupt"))

    def all_failed_on_disk(self) -> bool:
        """Check if all rollout scripts have been moved to failure directories.

        This is a side-effect-free filesystem check used during the learner
        wait_for_ready phase (before the monitor loop starts) to detect that
        no rollout will ever provide env_info to the learner.
        """
        if not self.rollout_assignments:
            return False

        logs_base = project_root() / "logs" / "dex_workers"

        for req in tuple(self.rollout_assignments.values()):
            worker_pid = req.dex_worker.get('pid')
            if self._is_remote(req.dex_worker):
                return False  # no node-local marker can prove a remote collector failed
            if worker_pid is None or req.script_path is None:
                return False
            expected_script = Path(req.script_path).name
            failed_path = logs_base / f"script_failed_{worker_pid}" / expected_script
            if not failed_path.exists() or (
                req.start_time is not None and failed_path.stat().st_ctime < req.start_time
            ):
                # Only this submission can cancel its readiness wait.
                return False

        return True

    def remove_rollout(self, worker_id: int) -> bool:
        """
        Preempt and remove a running rollout worker.

        Sends an interrupt signal to the dex worker's currently-executing
        script (via HTTP /kill), then removes the request from tracking.
        The dex worker itself stays alive and becomes idle again.

        Args:
            worker_id: The worker_id of the rollout to remove.

        Returns:
            True if the rollout was found and its worker is confirmed idle,
            False if no such rollout exists.
        """
        request = self.rollout_assignments.get(worker_id)
        if request is None:
            print(f"[Rollout] ✗ remove_rollout: no request with worker_id={worker_id}")
            return False

        worker_port = request.dex_worker.get('port')
        print(f"[Rollout] Removing rollout {worker_id} (task={request.task}, gpu={request.assigned_gpu})")

        if not self.enable_http or not worker_port:
            raise RuntimeError(f"Cannot confirm rollout {worker_id} removal without a worker endpoint")
        import requests as http_requests

        deadline = time.monotonic() + 30.0
        interrupted = False
        while True:
            try:
                # A worker building its environment answers slowly; a remote one adds network latency.
                response = http_requests.get(f"{self._worker_url(request.dex_worker)}/status",
                                             timeout=10.0 if self._is_remote(request.dex_worker) else 2.0,
                                             params={"script_name": Path(request.script_path).name}
                                             if request.submission_uncertain else None)
                response.raise_for_status()
                status = response.json()
            except http_requests.RequestException as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Rollout {worker_id} status unreachable; removal unconfirmed: {error}") from error
                time.sleep(0.5)
                continue
            if request.submission_uncertain:
                executing = status.get('currently_executing')
                name = Path(request.script_path).name
                if self._is_remote(request.dex_worker):
                    visible = status.get("script_state") in ("running", "queued")
                    completed = status.get("script_state") in ("completed", "failed")
                else:
                    logs = project_root() / 'logs' / 'dex_workers'
                    visible = (executing and Path(executing).name == name) or (
                        logs / f'script_queue_{request.dex_worker["pid"]}' / name).exists()
                    completed = any(self._finished_marker(logs / f'script_{kind}_{request.dex_worker["pid"]}',
                                                         Path(name), request.start_time)
                                    for kind in ('completed', 'failed'))
                if not visible and not completed:
                    raise RuntimeError("Collector submission is still unconfirmed; retaining tracking and GPU claim")
                request.submission_uncertain = False
            if not status['is_busy'] and status['queue_size'] == 0:
                break
            if not interrupted:
                self._interrupt_rollout(request)
                interrupted = True
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Rollout {worker_id} did not become idle after interrupt; removal unconfirmed")
            time.sleep(0.1)

        del self.rollout_assignments[worker_id]
        self.total_rollouts -= 1
        print(f"[Rollout] ✓ Removed rollout {worker_id} (total_rollouts → {self.total_rollouts})")
        return True

    def _rollout_seed(self, rollout_idx: int) -> int | None:
        if self.seed is None or self.seed == -1 or not self.random_rollout_seeds:
            return self.seed
        return self.seed + self.rank * GLOBAL_ROLLOUT_STRIDE + rollout_idx

    def replace_rollout(
        self, worker_id: int, script_template_path: str, *, reload_modules: list[str] | None = None,
        deps_config: dict[str, Any] | None = None,
    ) -> RolloutAssignment:
        """Replace one invocation on its existing worker after confirmed cleanup.

        The caller holds the orchestrator mutation lock and retains the GPU claim.
        A failed submission stays tracked; a lost reply must never launch twice.
        """
        if deps_config is not None:
            deps_config = DepsConfig.model_validate(deps_config).model_dump(mode="json")
            if not reload_modules:
                raise ValueError("deps_config requires explicit reload_modules")
        previous = self.rollout_assignments[worker_id]
        modules = previous.reload_modules if reload_modules is None else reload_modules
        validate_reload_modules(self.reload_modules if modules is None else modules)
        if not self.enable_http or not previous.dex_worker.get("port"):
            raise ValueError("collector replacement requires an HTTP worker endpoint")
        if deps_config is not None:
            import requests as http_requests
            response = http_requests.get(f"{self._worker_url(previous.dex_worker)}/status", timeout=10)
            response.raise_for_status()
            if response.json().get("supports_deps_update") is not True:
                raise ValueError("Worker does not support replacement deps updates; update and restart it first")
        self.remove_rollout(worker_id)
        rollout_idx = self._next_rollout_idx
        self._next_rollout_idx += 1
        replacement = RolloutAssignment(
            worker_id=worker_id, assigned_gpu=previous.assigned_gpu,
            dex_worker=dict(previous.dex_worker), task=previous.task,
            seed=self._rollout_seed(rollout_idx),
            rollout_idx=rollout_idx, admitted=previous.admitted, replacement=True, probation=True,
            reload_modules=None if modules is None else list(modules),
        )
        self.rollout_assignments[worker_id] = replacement
        self.total_rollouts += 1
        try:
            options = {} if deps_config is None else {"deps_config": deps_config}
            if not self.submit_rollout_assignment(replacement, script_template_path, **options):
                raise RuntimeError(replacement.last_error or "replacement submission was not acknowledged")
        except Exception as error:
            replacement.mark_failed()
            replacement.last_error = str(error)
            raise RuntimeError(
                f"collector replacement failed: {error}; tracking and GPU claim retained; "
                "inspect rollout status before retrying or removing it"
            ) from error
        return replacement

    def validate_task_admission(self, task: str, per_task_args: Optional[List[str]] = None) -> None:
        """Refuse a task the run cannot host, before any worker is looked up or claimed.

        Raises ValueError: a foreign task in single-task mode, a new task with no free
        slot under ``max_num_tasks``, or per-task args that differ from the task's.
        """
        known = task in self.tasks or task in (self.task_index_map or {})
        if not known and self.world_size > 1:
            raise ValueError("New task admission is not supported for multi-node jobs; "
                             "declare the task at launch to establish its fleet-wide task index")
        if known and per_task_args is not None:
            existing = self.per_task_args.get(task, [])
            if list(existing) != list(per_task_args):
                raise ValueError(
                    f"task {task!r} already runs with per-task args {existing}; a task's overrides are fixed for the run"
                )
        if self.max_num_tasks > 0 and self.task_index_map is not None:
            if task not in self.task_index_map and self.task_map_pinned:
                raise ValueError(f"task {task!r} is not in the declared task_slots {self.task_index_map}")
            if task not in self.task_index_map and len(self.task_index_map) >= self.max_num_tasks:
                raise ValueError(
                    f"add_rollout: task {task!r} would exceed max_num_tasks ({self.max_num_tasks}); "
                    "launch with a larger max_num_tasks to reserve task slots"
                )
        elif task not in self.tasks:
            raise ValueError(f"add_rollout: single-task run cannot admit task {task!r}; launch with max_num_tasks > 1")

    def run_asset_trees(self) -> dict[str, str]:
        """The trees collectors are submitted with: the run's, plus those of adds still under admission."""
        trees = dict(self.asset_trees)
        for request in tuple(self.rollout_assignments.values()):
            trees.update(request.asset_trees)
        return trees

    def check_asset_trees(self, trees: dict[str, str]) -> None:
        """Refuse added trees the run cannot host, before any worker is looked up or claimed.

        Raises ValueError: a tree the run already reads at another root, or a new tree on a
        multi-node job (its other nodes' collectors and learners were prepared at launch).
        """
        from dex_scale.utils.asset_trees import merge_asset_trees

        current = self.run_asset_trees()
        merge_asset_trees(current, trees, source="rollout add")
        new = sorted(set(trees) - set(current))
        if new and self.world_size > 1:
            raise ValueError(
                f"asset trees {new} are not in this multi-node run; declare them in "
                "ExperimentConfig.asset_trees at launch"
            )

    def commit_asset_trees(self, request: RolloutAssignment) -> bool:
        """Add an admitted collector's trees to the run's; True when the run's trees grew."""
        from dex_scale.utils.asset_trees import merge_asset_trees

        grown = merge_asset_trees(self.asset_trees, request.asset_trees, source="rollout add")
        if grown == self.asset_trees:
            return False
        self.asset_trees = grown
        return True

    def add_rollout(
        self,
        task: str,
        gpu: str,
        worker: dict,
        script_template_path: str,
        per_task_args: list[str] | None = None,
        asset_trees: dict[str, str] | None = None,
    ) -> RolloutAssignment:
        """
        Add a new rollout worker to an already-running system.

        Args:
            task: Task name for the new rollout worker.
            gpu: GPU device string (e.g., "cuda:0").
            worker: DexScale simulation worker dict (must contain 'pid' and optionally 'port').
            script_template_path: Path to the rollout entry script (dex_scale/runners/rollout.py).
            per_task_args: Override tokens for ``task``. A task's overrides are fixed for the
                run (they define the task's index and metrics), so they may only be declared
                for a task that has none yet.
            asset_trees: Trees the new task reads beyond the run's (see :meth:`check_asset_trees`).
                They reach every later submission once :meth:`commit_asset_trees` admits them;
                until then only while this request is tracked.

        Returns:
            The new RolloutAssignment.

        Raises:
            ValueError: the request cannot be honoured as stated (no PID, worker busy,
                task slots exhausted, conflicting per-task args).
            RuntimeError: the worker refused or failed the submission.
        """
        worker_pid = worker.get('pid')
        if worker_pid is None:
            raise ValueError("add_rollout: worker missing PID")

        if any(assignment.dex_worker.get("pid") == worker_pid
               and self._worker_host(assignment.dex_worker) == self._worker_host(worker)
               for assignment in self.rollout_assignments.values()):
            raise ValueError(f"add_rollout: worker {worker_pid} already has a request")

        self.validate_task_admission(task, per_task_args)
        if asset_trees:
            self.check_asset_trees(asset_trees)

        # Multi-task: auto-assign task index for new tasks
        if self.max_num_tasks > 0 and self.task_index_map is not None and task not in self.task_index_map:
            next_index = len(self.task_index_map)
            self.task_index_map[task] = next_index
            print(f"[Rollout] Multi-task: assigned new task '{task}' → index {next_index}")
        if task not in self.per_task_args:
            self.per_task_args[task] = list(per_task_args or [])

        rollout_idx = self._next_rollout_idx
        self._next_rollout_idx += 1
        self.total_rollouts += 1

        worker_seed = self._rollout_seed(rollout_idx)

        worker_id = worker_pid
        if worker_id in self.rollout_assignments:
            worker_id = max(self.rollout_assignments) + 1
        request = RolloutAssignment(
            worker_id=worker_id,
            assigned_gpu=gpu,
            dex_worker=worker,
            status=ProcessStatus.IDLE,
            seed=worker_seed,
            rollout_idx=rollout_idx,
            task=task,
            admitted=True,
            asset_trees=dict(asset_trees or {}),
        )

        self.rollout_assignments[worker_id] = request
        print(f"[Rollout] Adding rollout idx={rollout_idx}, task={task}, gpu={gpu}, worker={worker_pid}")

        if self.submit_rollout_assignment(request, script_template_path):
            return request

        # A lost HTTP reply may hide an accepted submission. Keep ownership until
        # interruption and idle are confirmed; never restart an uncertain invocation.
        request.probation = True
        request.mark_failed()
        request.last_error = "Collector submission was not acknowledged"
        if request.submission_uncertain:
            raise RuntimeError(f"collector {worker_pid} submission outcome is unknown; tracking and GPU claim retained")
        self.remove_rollout(worker_id)
        raise RuntimeError(f"add_rollout: worker {worker_pid} on {gpu} did not accept the rollout script")

    def get_active_rollouts(self) -> List[RolloutAssignment]:
        """Get list of currently active rollout assignments."""
        return [
            req for req in tuple(self.rollout_assignments.values())
            if req.status in [ProcessStatus.RUNNING, ProcessStatus.STARTING]
        ]
    
    def get_failed_rollouts(self) -> List[RolloutAssignment]:
        """Get list of failed rollout assignments."""
        return [
            req for req in tuple(self.rollout_assignments.values())
            if req.status == ProcessStatus.FAILED
        ]
    
    def collect_errors(self) -> None:
        """Read .error files for all rollouts that don't have last_error set yet."""
        logs_base = project_root() / "logs" / "dex_workers"

        for request in tuple(self.rollout_assignments.values()):
            if getattr(request, 'last_error', None):
                continue
            worker_pid = request.dex_worker.get('pid')
            if not worker_pid or not request.script_path:
                continue
            script_stem = Path(request.script_path).stem
            error_file = logs_base / f"script_failed_{worker_pid}" / f"{script_stem}.error"
            if error_file.exists() and (request.start_time is None or error_file.stat().st_mtime >= request.start_time):
                try:
                    request.last_error = error_file.read_text().strip()
                    request.status = ProcessStatus.FAILED
                except Exception:
                    pass

    def get_stats(self) -> Dict:
        """Get rollout statistics."""
        total = len(self.rollout_assignments)
        active = len(self.get_active_rollouts())
        failed = len(self.get_failed_rollouts())
        total_restarts = sum(req.restart_count for req in tuple(self.rollout_assignments.values()))
        
        return {
            'total_rollouts': total,
            'active_rollouts': active,
            'failed_rollouts': failed,
            'total_restarts': total_restarts,
        }
