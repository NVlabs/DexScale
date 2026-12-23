"""
Worker Pool Manager for DexScaleServer.

Manages GPU worker pools including:
- Worker spawning and termination
- Health monitoring and auto-respawn
- Pool reconciliation
"""

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry
from dex_scale.utils import process_manager
from dex_scale.utils.profiling_utils import parse_worker_spec, wrap_with_nsys


@dataclass
class ManagedWorker:
    """Information about a managed worker."""
    gpu_id: int
    worker_index: int
    pid: Optional[int] = None
    port: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    start_time: float = 0.0
    restart_count: int = 0
    last_health_check: float = 0.0
    is_healthy: bool = False
    last_port_check: float = 0.0
    port_check_done: bool = False
    #: Process group the worker leads; it also holds the worker's own children, such as
    #: Isaac Lab's out-of-process Rerun server, which outlive a killed or crashed worker.
    #: Cleared once the group is killed: after the reaped worker's last member exits, the
    #: system may hand the id to an unrelated group.
    process_group: int | None = None


def _kill_process_group(worker: ManagedWorker) -> None:
    """SIGKILL whatever is left in an exited worker's process group, so its ports are freed.

    Call it when the worker's exit is first seen (the poll or wait that reaps it), never later:
    a member still alive keeps the group id reserved, so killing at once cannot reach another
    group, and clearing the id makes a second call a no-op.
    """
    if worker.process_group is None:
        return
    try:
        os.killpg(worker.process_group, signal.SIGKILL)
    except ProcessLookupError:  # no member outlived the worker
        pass
    worker.process_group = None


@dataclass
class GPUPool:
    """Configuration for workers on a specific GPU."""
    gpu_id: int
    desired_count: int = 0
    auto_respawn: bool = True
    workers: List[ManagedWorker] = field(default_factory=list)


def parse_per_worker_map(tokens: list[str]) -> dict[str, str]:
    """Resolve ``GPU:IDX:VALUE`` tokens into the ``{"gpu:worker_index": value}`` map
    ``spawn_worker`` keys its per-worker settings by.

    Raises:
        ValueError: A token is not ``<int>:<int>:<non-empty value>``.
    """
    mapping: dict[str, str] = {}
    for token in tokens:
        try:
            gpu, idx, value = token.split(":", 2)
            slot = f"{int(gpu)}:{int(idx)}"
        except ValueError:
            raise ValueError(
                f"Invalid per-worker spec {token!r}. Expected GPU_ID:WORKER_IDX:VALUE") from None
        if not value.strip():
            raise ValueError(f"Invalid per-worker spec {token!r}: empty value")
        if slot in mapping:
            raise ValueError(f"Invalid per-worker spec {token!r}: slot {slot} is given twice")
        mapping[slot] = value
    return mapping


RECORDER_DEFAULT_VISUALIZER = "rerun"
# Isaac Lab RerunVisualizerCfg defaults; ``--viz`` cannot pin them per slot, so one
# rerun worker per node is the supported shape.
RERUN_WEB_PORT = 9090
RERUN_GRPC_PORT = 9876


def worker_role_info(args_cli) -> dict:
    """Role, visualizer, device and viewer ports a worker reports about itself (``/info`` and the registry)."""
    role = getattr(args_cli, "worker_role", None) or "collector"
    visualizers = getattr(args_cli, "visualizer", None) or []
    if isinstance(visualizers, str):
        visualizers = [visualizers]
    info = {
        "role": role,
        "visualizer": ",".join(visualizers) if visualizers else None,
        "device": getattr(args_cli, "device", None),
    }
    if "rerun" in visualizers:
        info["rerun_web_port"] = RERUN_WEB_PORT
        info["rerun_grpc_port"] = RERUN_GRPC_PORT
    return info


def parse_recorder_slots(tokens: list[str]) -> dict[str, str]:
    """``GPU:IDX[:VIZ]`` tokens → ``{"gpu:worker_index": visualizer}`` for recorder-role slots."""
    mapping: dict[str, str] = {}
    for token in tokens:
        parts = token.split(":", 2)
        try:
            slot = f"{int(parts[0])}:{int(parts[1])}"
        except (ValueError, IndexError):
            raise ValueError(f"Invalid recorder spec {token!r}. Expected GPU_ID:WORKER_IDX[:VISUALIZER]") from None
        viz = parts[2].strip() if len(parts) == 3 else RECORDER_DEFAULT_VISUALIZER
        if not viz:
            raise ValueError(f"Invalid recorder spec {token!r}: empty visualizer")
        if slot in mapping:
            raise ValueError(f"Invalid recorder spec {token!r}: slot {slot} is given twice")
        mapping[slot] = viz
    return mapping


class WorkerPoolManager:
    """Manages pools of DexScaleSimWorkers across GPUs.

    Every slot is a ``collector`` unless named in ``recorder``: that worker is spawned
    with the recorder's visualizer and ``--worker_role recorder``, reported as such in
    status, and left alone by collector discovery.
    """

    def __init__(
        self,
        viz: dict[str, str] | None = None,
        enable_cameras: bool = False,
        recorder: dict[str, str] | None = None,
        enable_worker_http: bool = True,
        dex_server_port: Optional[int] = None,
        monitor_interval: float = 5.0,
        respawn_delay: float = 2.0,
        spawn_delay: float = 2.0,
        enable_interrupt_trace: bool = True,
        enable_profiling: bool = False,
        profile_worker: Optional[str] = None,
        profile_delay: int = 30,
        profile_duration: int = 30,
        cpu_threads_per_worker: Optional[int] = None,
    ):
        """
        Initialize WorkerPoolManager.

        Args:
            viz: Per-worker visualizer map keyed by "gpu:worker_index". A worker
                with no entry is launched without ``--viz``, which Isaac Lab
                reads as headless.
            enable_cameras: Enable Kit camera startup support on every worker.
            enable_worker_http: Enable HTTP API on workers
            dex_server_port: Port of DexScaleServer (for worker registration)
            monitor_interval: Health check interval in seconds
            respawn_delay: Delay before respawning failed worker
            spawn_delay: Delay between spawning workers
            enable_interrupt_trace: Enable sys.settrace for Ctrl+C on workers (default: True)
            enable_profiling: Enable nsys profiling for specified worker
            profile_worker: Worker to profile in format "gpu:worker_index" (e.g., "0:0")
            cpu_threads_per_worker: CPU-thread budget applied per spawned worker.
                ``None`` (default) → auto-compute as ``cpu_count() // total_workers``
                when more than one worker is configured (otherwise no cap).
                ``0`` → disable the cap entirely (each Isaac Sim grabs all cores).
                ``N > 0`` → use ``N`` literally. The cap is applied via PhysX /
                Kit / Hydra / BLAS env vars + the carb tasking plugin's
                ``threadCount`` so two Isaac Sim instances on one host don't
                each spawn ~cpu_count() workers and thrash each other.
        """
        self.viz = viz or {}
        self.recorder = recorder or {}
        overlap = sorted(set(self.viz) & set(self.recorder))
        if overlap:
            raise ValueError(f"slots {overlap} are given both --viz and --recorder; the recorder owns its visualizer")
        if type(enable_cameras) is not bool:
            raise TypeError("enable_cameras must be a bool; select renderers in the experiment")
        self.enable_cameras = enable_cameras
        self.enable_worker_http = enable_worker_http
        self.dex_server_port = dex_server_port
        self.log_directory = Path.cwd() / "logs" / "workers" / f"server_{dex_server_port}"
        self.monitor_interval = monitor_interval
        self._monitor_stop = threading.Event()
        self.respawn_delay = respawn_delay
        self.spawn_delay = spawn_delay
        self.enable_interrupt_trace = enable_interrupt_trace
        self.enable_profiling = enable_profiling
        self.profile_worker = parse_worker_spec(profile_worker) if profile_worker else None
        self.profile_delay = profile_delay
        self.profile_duration = profile_duration
        self.cpu_threads_per_worker = cpu_threads_per_worker

        # GPU pool configurations
        self.gpu_pools: Dict[int, GPUPool] = {}

        # Track restart counts per worker slot (gpu_id, worker_index)
        self.restart_counts: Dict[tuple, int] = {}

        # Track if profiling has been completed (only profile once)
        self.profiling_completed = False

        # Worker registry for checking ports
        self.registry = DexScaleSimWorkerRegistry()

        # Monitoring
        self.running = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()

    def configure_pool(self, gpu_id: int, worker_count: int, auto_respawn: bool = True):
        """
        Configure the worker pool for a specific GPU.

        Args:
            gpu_id: GPU pool identifier
            worker_count: Desired number of workers in this pool
            auto_respawn: Whether to automatically respawn failed workers
        """
        with self.lock:
            if gpu_id not in self.gpu_pools:
                self.gpu_pools[gpu_id] = GPUPool(
                    gpu_id=gpu_id,
                    desired_count=worker_count,
                    auto_respawn=auto_respawn
                )
            else:
                pool = self.gpu_pools[gpu_id]
                pool.desired_count = worker_count
                pool.auto_respawn = auto_respawn

            print(f"[WorkerPool] Configured GPU {gpu_id}: {worker_count} workers, auto_respawn={auto_respawn}")

    def set_auto_respawn(self, gpu_id: int, enabled: bool):
        """
        Enable or disable auto-respawn for a GPU pool.

        Args:
            gpu_id: GPU pool ID
            enabled: Whether to enable auto-respawn
        """
        with self.lock:
            if gpu_id in self.gpu_pools:
                self.gpu_pools[gpu_id].auto_respawn = enabled
                print(f"[WorkerPool] GPU {gpu_id}: auto_respawn={enabled}")

    def _resolve_thread_budget(self) -> Optional[int]:
        """Return the per-worker CPU thread cap, or ``None`` to leave uncapped.

        Auto mode (constructor's default ``cpu_threads_per_worker=None``)
        only applies a cap when more than one worker is configured —
        a lone Isaac Sim doesn't need to share. The total denominator is
        the sum across every configured GPU pool, since the CPU is
        shared regardless of which GPU a worker drives.
        """
        # 0 = explicit "leave each Isaac Sim at its default (all-cores)".
        if self.cpu_threads_per_worker == 0:
            return None
        if self.cpu_threads_per_worker is not None:
            return max(1, int(self.cpu_threads_per_worker))

        total = sum(p.desired_count for p in self.gpu_pools.values())
        if total <= 1:
            return None
        cores = os.cpu_count() or 1
        return max(1, cores // total)

    def slot_visualizer(self, gpu_id: int, worker_index: int) -> str | None:
        """The ``--viz`` value this slot starts with (recorder slots own theirs)."""
        slot = f"{gpu_id}:{worker_index}"
        return self.recorder.get(slot) or self.viz.get(slot)

    def worker_role(self, gpu_id: int, worker_index: int) -> str:
        return "recorder" if f"{gpu_id}:{worker_index}" in self.recorder else "collector"

    def kit_cameras_enabled(self, gpu_id: int, worker_index: int) -> bool:
        """Whether this slot starts with Kit camera rendering or a Kit viewport."""
        visualizers = set((self.slot_visualizer(gpu_id, worker_index) or "").split(","))
        viewport = "kit" in visualizers and os.environ.get("HEADLESS", "0") == "0"
        streaming = int(os.environ.get("LIVESTREAM", "0")) > 0
        xr = os.environ.get("XR", "0") == "1"
        return self.enable_cameras or viewport or streaming or xr

    def spawn_worker(self, gpu_id: int, worker_index: int, restart_count: int = 0) -> Optional[ManagedWorker]:
        """
        Spawn a single worker in the specified GPU pool.

        Args:
            gpu_id: GPU pool identifier
            worker_index: Index of worker within this GPU pool
            restart_count: Number of times this worker slot has been restarted

        Returns:
            ManagedWorker for the spawned worker, or None if spawn failed
        """
        try:
            # Build command
            cmd = [sys.executable, "-m", "dex_scale.runners.sim_worker"]

            # Isaac Lab reads the absence of --viz as headless, so a worker with
            # no entry is launched with no visualizer flag at all.
            viz = self.slot_visualizer(gpu_id, worker_index)
            if viz:
                cmd.extend(["--viz", viz])
            role = self.worker_role(gpu_id, worker_index)
            if role != "collector":
                cmd.extend(["--worker_role", role])
            if role == "recorder":
                # rerun logs every visible body each step and blocks when a viewer lags;
                # one visible env keeps the stream light for a few-env player.
                cmd.extend(["--max_visible_envs", "1"])

            if self.enable_cameras:
                cmd.append("--enable_cameras")

            if self.enable_worker_http:
                cmd.append("--enable_http")

            # Pass interrupt trace flag
            if not self.enable_interrupt_trace:
                cmd.append("--no_interrupt_trace")

            # Pass device argument
            cmd.extend(["--device", f"cuda:{gpu_id}"])
            kit_args = f"--/renderer/activeGpu={gpu_id} --/renderer/multiGpu/enabled=false"
            thread_budget = self._resolve_thread_budget()
            if thread_budget is not None:
                # Cap Kit's internal task scheduler so two Isaac Sim
                # instances on one host don't each spawn cpu_count()
                # workers and oversubscribe the CPU.
                kit_args += f" --/plugins/carb.tasking.plugin/threadCount={thread_budget}"
            cmd.extend(["--kit_args", kit_args])

            # Pass DexScaleServer port if available
            if self.dex_server_port is not None:
                cmd.extend(["--dex_scale_server_port", str(self.dex_server_port)])

            # Setup environment
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env.pop("DEX_PHYSICS", None)
            env.pop("DEX_CAMERA_RENDERER", None)

            # Add dex_scale to PYTHONPATH
            dex_scale_src = Path(__file__).parent.parent.parent
            current_pythonpath = env.get('PYTHONPATH', '')
            if current_pythonpath:
                env['PYTHONPATH'] = f"{dex_scale_src}:{current_pythonpath}"
            else:
                env['PYTHONPATH'] = str(dex_scale_src)

            if thread_budget is not None:
                # Per-worker CPU caps for Hydra/USD + every BLAS the
                # Isaac stack pulls in. setdefault so a user-provided
                # value in the launching shell still wins.
                for key in (
                    "PXR_WORK_THREAD_LIMIT",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                ):
                    env.setdefault(key, str(thread_budget))
                print(f"[WorkerPool] CPU thread budget for this worker: "
                      f"{thread_budget} (carb taskScheduler + Hydra + BLAS)")

            # Wrap with nsys profile if enabled for this worker and not already completed
            if self.enable_profiling and self.profile_worker == (gpu_id, worker_index) and not self.profiling_completed:
                output_prefix = f"worker_gpu{gpu_id}_idx{worker_index}_profile"
                cmd, profile_output = wrap_with_nsys(
                    cmd, output_prefix,
                    delay=self.profile_delay,
                    duration=self.profile_duration,
                )
                # Enable ``debug_only=True`` NVTX zones (see
                # ``dex_scale.utils.nvtx.nvtx_range``) so the nsys trace shows
                # fine-grained bands. Without this the gated ranges are
                # no-ops and the trace only shows the always-on coarse zones.
                # ``setdefault`` so an externally-provided value still wins.
                env.setdefault("DEX_SCALE_DEBUG", "1")
                self.profiling_completed = True
                print(f"[WorkerPool] Profiling ENABLED for GPU {gpu_id}, worker {worker_index} "
                      f"(delay={self.profile_delay}s, duration={self.profile_duration}s)")
                print(f"[WorkerPool] Profile output: {profile_output}")
                print(f"[WorkerPool] Worker will respawn WITHOUT profiling after nsys completes")
            elif self.enable_profiling and self.profiling_completed:
                print(f"[WorkerPool] Profiling already completed - spawning worker normally")

            # Spawn process
            print(f"[WorkerPool] Spawning worker on GPU {gpu_id} (index {worker_index})...")
            print(f"[WorkerPool] Command: {' '.join(cmd)}")

            process = process_manager.spawn_process(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            from dex_scale.utils.worker_logs import capture_stream
            for stream, pipe, console in (("stdout", process.stdout, sys.stdout),
                                          ("stderr", process.stderr, sys.stderr)):
                path = self.log_directory / f"gpu{gpu_id}_worker{worker_index}.{stream}.log"
                threading.Thread(target=capture_stream, args=(pipe, path, console), daemon=True).start()

            # Create worker object
            worker = ManagedWorker(
                gpu_id=gpu_id,
                worker_index=worker_index,
                pid=process.pid,
                process=process,
                start_time=time.time(),
                restart_count=restart_count,
                # spawn_process starts each worker in a new session, so its pid names its group.
                process_group=process.pid,
            )

            print(f"[WorkerPool] ✓ Worker spawned: GPU {gpu_id}, PID {process.pid} (restarts: {restart_count})")
            return worker

        except Exception as e:
            print(f"[WorkerPool] ✗ Failed to spawn worker on GPU {gpu_id}: {e}")
            return None

    def start(self):
        """
        Start the worker pool manager.

        This will spawn initial workers and start health monitoring.
        """
        if self.running:
            print("[WorkerPool] Already running")
            return

        self._monitor_stop.clear()
        self.running = True

        # Spawn initial workers
        with self.lock:
            for gpu_id, pool in self.gpu_pools.items():
                self._reconcile_pool(pool)

        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

        print("[WorkerPool] Started")

    def stop(self, *, verify_exit: bool = False) -> None:
        """Stop the worker pool manager and terminate all workers."""

        print("[WorkerPool] Stopping...")
        self.running = False
        self._monitor_stop.set()

        # Wait for monitor thread
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
            if self.monitor_thread.is_alive():
                raise RuntimeError("Worker monitor has not stopped; retry after its current check exits")

        # Keep failed identities for a retry, but still stop the other workers.
        failures = []
        with self.lock:
            for pool in self.gpu_pools.values():
                for worker in list(pool.workers):
                    try:
                        self._terminate_worker(worker)
                        if verify_exit and worker.process is not None and worker.process.poll() is None:
                            raise RuntimeError("Server restart refused: worker exit was not confirmed")
                    except RuntimeError as exc:
                        failures.append(f"{worker.pid}: {exc}")
                    else:
                        pool.workers.remove(worker)
        if failures:
            raise RuntimeError("Worker termination was not confirmed: " + "; ".join(failures))

        print("[WorkerPool] Stopped")

    def _reconcile_pool(self, pool: GPUPool):
        """
        Reconcile a GPU pool to match desired state.

        Must be called with lock held.

        Args:
            pool: GPU pool configuration
        """
        # Don't reconcile if we're shutting down
        if not self.running:
            return

        # Remove dead workers and track restarts
        alive_workers = []
        for worker in pool.workers:
            if worker.process and worker.process.poll() is None:
                alive_workers.append(worker)
            else:
                # Worker died - increment restart count. The exit code is the only
                # clue the pool has about WHY, and it separates the two cases that
                # look identical here: a crash worth respawning, and a startup
                # failure that repeats forever (argparse exits 2 on an unrecognized
                # argument, so a flag the worker cannot parse respawns endlessly).
                worker_slot = (pool.gpu_id, worker.worker_index)
                exit_code = worker.process.poll() if worker.process else None
                self.restart_counts[worker_slot] = worker.restart_count + 1
                print(f"[WorkerPool] Worker died: GPU {pool.gpu_id}, PID {worker.pid}, "
                      f"index {worker.worker_index}, exit code {exit_code} "
                      f"(total restarts: {self.restart_counts[worker_slot]})")
                _kill_process_group(worker)

        pool.workers = alive_workers

        # Spawn new workers if needed (only if not shutting down)
        while self.running and len(pool.workers) < pool.desired_count:
            # Find the first missing worker index
            existing_indices = {w.worker_index for w in pool.workers}
            worker_index = None
            for i in range(pool.desired_count):
                if i not in existing_indices:
                    worker_index = i
                    break

            if worker_index is None:
                worker_index = len(pool.workers)

            worker_slot = (pool.gpu_id, worker_index)
            restart_count = self.restart_counts.get(worker_slot, 0)

            worker = self.spawn_worker(pool.gpu_id, worker_index, restart_count)
            if worker:
                pool.workers.append(worker)
                self._monitor_stop.wait(self.spawn_delay)
            else:
                break

        # Terminate excess workers if needed
        while len(pool.workers) > pool.desired_count:
            worker = pool.workers.pop()
            self._terminate_worker(worker)

    def _terminate_worker(self, worker: ManagedWorker):
        """
        Terminate a worker process.

        Args:
            worker: Worker to terminate
        """
        if worker.process:
            try:
                print(f"[WorkerPool] Terminating worker: GPU {worker.gpu_id}, PID {worker.pid}")
                worker.process.terminate()
                try:
                    worker.process.wait(timeout=10.0)
                    print(f"[WorkerPool] ✓ Worker {worker.pid} terminated")
                except subprocess.TimeoutExpired:
                    print(f"[WorkerPool] Worker {worker.pid} did not respond to SIGTERM, force killing...")
                    worker.process.kill()
                    # A SIGKILLed worker holding a 4096-env stage can take well over 2 s to be reaped; a timeout here
                    # aborts the whole pool restart with one dead, unrespawned worker per call (8046, 2026-10-16).
                    worker.process.wait(timeout=60.0)
                    print(f"[WorkerPool] ✓ Worker {worker.pid} killed")
                _kill_process_group(worker)
            except Exception as e:
                raise RuntimeError(f"Worker {worker.pid} termination was not confirmed") from e

    def _check_worker_health(self, worker: ManagedWorker) -> bool:
        """
        Check if a worker is healthy.

        Args:
            worker: Worker to check

        Returns:
            True if worker is healthy, False otherwise
        """
        # Check if process is still running
        if not worker.process:
            return False
        if worker.process.poll() is not None:
            # The monitor sees every pool's exits, auto-respawn or not: free the dead
            # worker's ports now rather than when the pool next stops.
            _kill_process_group(worker)
            return False

        # Check if worker has a port registered (query registry if not cached)
        if worker.port is None and not worker.port_check_done:
            current_time = time.time()

            if current_time - worker.last_port_check > 10.0:
                worker.last_port_check = current_time

                if self.registry:
                    all_workers = self.registry.get_all_servers()
                    for reg_worker in all_workers:
                        if reg_worker['pid'] == worker.pid:
                            worker.port = reg_worker.get('port')
                            if worker.port:
                                print(f"[WorkerPool] Worker {worker.pid} registered with port {worker.port}")
                            worker.port_check_done = True
                            break

            # If still no port after registry check
            if worker.port is None:
                elapsed = time.time() - worker.start_time
                if elapsed > 180.0:
                    worker.port_check_done = True
                return True

        # Could add HTTP health check here if needed
        return True

    def _monitor_loop(self):
        """
        Main monitoring loop.

        Periodically checks worker health and reconciles pools.
        """
        while self.running:
            try:
                if self._monitor_stop.wait(self.monitor_interval):
                    return
                with self.lock:
                    for gpu_id, pool in self.gpu_pools.items():
                        # Check worker health
                        for worker in pool.workers:
                            worker.is_healthy = self._check_worker_health(worker)
                            worker.last_health_check = time.time()

                        # Reconcile pool if auto-respawn is enabled
                        if pool.auto_respawn:
                            self._reconcile_pool(pool)

            except Exception as e:
                print(f"[WorkerPool] Error in monitor loop: {e}")

    def _rerun_ports(self, gpu_id: int, worker_index: int) -> Dict[str, int]:
        visualizers = set((self.slot_visualizer(gpu_id, worker_index) or "").split(","))
        if "rerun" not in visualizers:
            return {}
        return {'rerun_web_port': RERUN_WEB_PORT, 'rerun_grpc_port': RERUN_GRPC_PORT}

    def get_status(self) -> Dict:
        """
        Get status of all worker pools.

        Returns:
            Dictionary with pool status information
        """
        with self.lock:
            pools_status = []
            for gpu_id, pool in self.gpu_pools.items():
                workers_status = []
                for worker in pool.workers:
                    workers_status.append({
                        'worker_index': worker.worker_index,
                        'pid': worker.pid,
                        'port': worker.port,
                        'is_healthy': worker.is_healthy,
                        'restart_count': worker.restart_count,
                        'uptime': time.time() - worker.start_time,
                        'kit_cameras_enabled': self.kit_cameras_enabled(gpu_id, worker.worker_index),
                        'role': self.worker_role(gpu_id, worker.worker_index),
                        'visualizer': self.slot_visualizer(gpu_id, worker.worker_index),
                        **self._rerun_ports(gpu_id, worker.worker_index),
                    })

                pools_status.append({
                    'gpu_id': gpu_id,
                    'desired_count': pool.desired_count,
                    'actual_count': len(pool.workers),
                    'auto_respawn': pool.auto_respawn,
                    'workers': workers_status,
                })

            return {
                'running': self.running,
                'pools': pools_status,
            }

    def print_status(self):
        """Print formatted status of all worker pools."""
        status = self.get_status()

        print("\n" + "=" * 80)
        print("Worker Pool Status")
        print("=" * 80)
        print(f"Running: {status['running']}")
        print()

        for pool in status['pools']:
            print(f"GPU {pool['gpu_id']}: {pool['actual_count']}/{pool['desired_count']} workers "
                  f"(auto_respawn: {pool['auto_respawn']})")

            for worker in pool['workers']:
                health = "✓" if worker['is_healthy'] else "✗"
                print(f"  {health} Worker {worker['worker_index']}: "
                      f"PID {worker['pid']}, Port {worker['port']}, "
                      f"Uptime {worker['uptime']:.1f}s, Restarts {worker['restart_count']}")

            if not pool['workers']:
                print("  (no workers)")
            print()

        print("=" * 80)
