"""
DexScaleServer - Cluster manager for coordinating DexScaleSimWorkers.

Provides functionality to discover dex workers on the network,
query their status, submit scripts for execution, and manage
worker pools across GPUs.
"""

import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union
from uuid import uuid4

import requests

from dex_scale.server.worker_pool_manager import WorkerPoolManager
from dex_scale.utils import gpu_layout
from dex_scale.utils.event_journal import record_event
from dex_scale.utils.run_names import matches_run as _matches_run
from dex_scale.utils.run_names import script_run_name as _run_name
from dex_scale.utils.worker_requests import submit_script

_MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$")


@dataclass
class _ScriptStop:
    job_id: str
    process: subprocess.Popen | None
    claims: dict[int, str]
    workers: list[dict]
    signals_finished: bool = False
    confirmed: bool = False


def _as_module_name(script_path: Union[str, Path]) -> Optional[str]:
    """Return ``script_path`` as a dotted module name, or None if it is a file path."""
    text = str(script_path)
    if "/" in text or text.endswith((".py", ".sh")):
        return None
    if _MODULE_NAME_RE.match(text):
        return text
    return None

class DexScaleServer:
    """Cluster manager for discovering and coordinating DexScaleSimWorkers."""

    def __init__(
        self,
        viz: dict[str, str] | None = None,
        enable_cameras: bool = False,
        recorder: dict[str, str] | None = None,
        enable_http: bool = False,
        http_host: str = "0.0.0.0",
        http_port: int = 9000,
        enable_worker_http: bool = True,
        monitor_interval: float = 5.0,
        respawn_delay: float = 2.0,
        spawn_delay: float = 2.0,
        enable_interrupt_trace: bool = True,
        enable_profiling: bool = False,
        profile_worker: Optional[str] = None,
        profile_delay: int = 30,
        profile_duration: int = 30,
        cpu_threads_per_worker: Optional[int] = None,
        warm_learners: bool = True,
        restart_command: list[str] | None = None,
    ):
        """
        Initialize DexScaleServer with worker pool management.

        Args:
            viz: Per-worker visualizer map keyed by "gpu:worker_index". A worker
                with no entry is launched without ``--viz``, which Isaac Lab
                reads as headless.
            enable_cameras: Enable cameras in Isaac Sim (passed to AppLauncher)
            enable_http: Enable HTTP API for DexScaleServer management
            http_host: Host for DexScaleServer HTTP API (default: 0.0.0.0)
            http_port: Port for DexScaleServer HTTP API (default: 9000)
            warm_learners: Preload CPU Torch for learner launches (default: True).
            enable_worker_http: Enable HTTP API on spawned workers (default: True)
            monitor_interval: Health check interval in seconds
            respawn_delay: Delay before respawning failed worker
            spawn_delay: Delay between spawning workers (default: 2.0s, reduces resource contention)
            enable_interrupt_trace: Enable sys.settrace for Ctrl+C on workers (default: True)
            enable_profiling: Enable nsys profiling for specified worker
            profile_worker: Worker to profile in format "gpu:worker_index" (e.g., "0:0")
        """
        self.enable_http = enable_http
        self.http_port = http_port
        from dex_scale.utils.warm_broker import WarmBroker

        self.warm_broker = WarmBroker() if warm_learners else None
        if self.warm_broker is not None:
            print(f"[DexScaleServer] Learner imports ready (CPU forkserver PID {self.warm_broker.preload_pid})")
        self.gpu_layout: gpu_layout.GPULayout | None = None

        # Create worker pool manager
        self.worker_pool = WorkerPoolManager(
            viz=viz,
            enable_cameras=enable_cameras,
            recorder=recorder,
            enable_worker_http=enable_worker_http,
            dex_server_port=http_port if enable_http else None,
            monitor_interval=monitor_interval,
            respawn_delay=respawn_delay,
            spawn_delay=spawn_delay,
            enable_interrupt_trace=enable_interrupt_trace,
            enable_profiling=enable_profiling,
            profile_worker=profile_worker,
            profile_delay=profile_delay,
            profile_duration=profile_duration,
            cpu_threads_per_worker=cpu_threads_per_worker,
        )

        # Standalone processes (for orchestrators, etc.)
        self.standalone_processes: Dict[str, subprocess.Popen] = {}
        self._script_job_tokens: dict[str, str] = {}
        self._script_stop_records: dict[str, _ScriptStop] = {}
        self._script_errors: Dict[str, str] = {}  # name -> last N lines of stderr
        self.lock = threading.Lock()

        # Set by POST /pool/stop; the process that owns this server
        # (the ``dex_scale serve`` main loop) watches it and runs the full
        # teardown on the main thread — the same path as Ctrl+C.
        self.shutdown_requested = threading.Event()

        # Worker claims: gpu_id -> job_name (for concurrent orchestrator support)
        # Protects against two orchestrators claiming the same GPU workers
        self._worker_claims: Dict[int, str] = {}  # gpu_id -> job_name
        self._cancelled_launches: set[str] = set()

        # HTTP API server
        self.http_server = None

        # Start HTTP server if enabled
        if enable_http:
            try:
                from dex_scale.server.http_api import DexScaleServerHTTPAPI
                self.http_server = DexScaleServerHTTPAPI(
                    self, host=http_host, port=http_port, restart_command=restart_command,
                )
                self.http_server.start()
                print(f"[DexScaleServer] HTTP API started on {http_host}:{http_port}")
            except ImportError as e:
                print(f"[WARNING] Failed to import DexScaleServer HTTP API (Flask not installed?): {e}")
                print(f"[WARNING] DexScaleServer HTTP API disabled")
            except Exception as e:
                print(f"[WARNING] Failed to start DexScaleServer HTTP API: {e}")
                print(f"[WARNING] DexScaleServer HTTP API disabled")

            # Register in local server registry for discovery
            try:
                from dex_scale.server import server_registry
                server_registry.register(port=http_port)
                print(f"[DexScaleServer] Registered in /tmp/dex_servers/ (port {http_port})")
            except Exception as e:
                print(f"[WARNING] Failed to register in server registry: {e}")

    @staticmethod
    def discover_sim_workers(
        server_ports: Optional[List[int]] = None,
        include_stale: bool = False,
        hosts: Union[str, List[str]] = "localhost"
    ) -> List[Dict]:
        """
        Discover dex workers running on the network.

        Can discover workers in two ways:
        1. From filesystem registry (default): Discovers all workers registered in /tmp/dex_workers/
        2. From specific DexScaleServer instances: Queries DexScaleServer HTTP APIs at specified ports/hosts

        Args:
            server_ports: List of DexScaleServer HTTP API ports to query (e.g., [9000, 9001]).
                         If None, discovers from filesystem registry.
            include_stale: If True, include workers with stale heartbeats (filesystem mode only)
            hosts: Hostname(s) for DexScaleServer instances. Can be:
                  - Single string: "localhost" (query this host only)
                  - List of strings: ["192.168.1.10", "192.168.1.11"] (query multiple hosts)
                  Default: "localhost"

        Returns:
            List of worker info dictionaries with status

        Examples:
            # Discover all workers from filesystem registry (local node only)
            workers = DexScaleServer.discover_sim_workers()

            # Discover workers from specific DexScaleServer on localhost
            workers = DexScaleServer.discover_sim_workers(server_ports=[9000])

            # Discover workers from multiple nodes
            workers = DexScaleServer.discover_sim_workers(
                server_ports=[9000],
                hosts=["192.168.1.10", "192.168.1.11", "192.168.1.12"]
            )
        """
        # If server_ports specified, query DexScaleServer HTTP APIs
        if server_ports is not None:
            all_workers = []

            # Normalize hosts to list
            if isinstance(hosts, str):
                hosts = [hosts]

            # Query each host:port combination
            for host in hosts:
                for port in server_ports:
                    try:
                        # Query the DexScaleServer's pool status to get managed workers
                        response = requests.get(
                            f"http://{host}:{port}/pool/status",
                            timeout=5
                        )

                        if response.status_code == 200:
                            data = response.json()
                            pool_status = data.get('pool', {})

                            # Extract worker information from pool status
                            # DexScaleServer already queried each worker for complete info
                            for gpu_id, pool_info in pool_status.get('gpu_pools', {}).items():
                                for worker_info in pool_info.get('workers', []):
                                    # Always use localhost for same-node workers
                                    # Workers on the same node should be accessed via localhost
                                    worker_hostname = worker_info.get('hostname', 'localhost')
                                    if worker_hostname in ['localhost', '127.0.0.1'] or host in ['localhost', '127.0.0.1']:
                                        worker_hostname = 'localhost'

                                    worker_dict = {
                                        'pid': worker_info.get('pid'),
                                        'port': worker_info.get('port'),
                                        'host': 'localhost' if host in ['localhost', '127.0.0.1'] else host,
                                        'hostname': worker_hostname,
                                        'device': f"cuda:{gpu_id}",
                                        'status': worker_info.get('status', 'unknown'),
                                        'is_busy': worker_info.get('is_busy', False),
                                        'is_ready': worker_info.get('is_ready', False),
                                        'gpu_pool': str(gpu_id),
                                        # The slot routes experiment selections; camera capability
                                        # constrains which renderers the worker can host.
                                        'worker_index': worker_info.get('worker_index'),
                                        'kit_cameras_enabled': worker_info.get('kit_cameras_enabled'),
                                        'role': worker_info.get('role', 'collector'),
                                        'visualizer': worker_info.get('visualizer'),
                                        'rerun_web_port': worker_info.get('rerun_web_port'),
                                        'rerun_grpc_port': worker_info.get('rerun_grpc_port'),
                                        'dex_server_host': host,  # Track which DexScaleServer manages this worker
                                        'dex_server_port': port,
                                        'uptime': worker_info.get('uptime'),
                                        'restarts': worker_info.get('restart_count', 0),
                                        'script_dir': worker_info.get('script_dir'),
                                        'completed_dir': worker_info.get('completed_dir'),
                                        'failed_dir': worker_info.get('failed_dir'),
                                        'queue_size': worker_info.get('queue_size', 0),
                                        'currently_executing': worker_info.get('currently_executing'),
                                    }

                                    # Include GPU memory info if available
                                    if 'gpu' in worker_info:
                                        worker_dict['gpu'] = worker_info['gpu']

                                    all_workers.append(worker_dict)
                        else:
                            print(f"[Warning] Failed to query DexScaleServer at {host}:{port}: HTTP {response.status_code}")

                    except requests.exceptions.ConnectionError:
                        print(f"[Warning] Could not connect to DexScaleServer at {host}:{port}")
                    except Exception as e:
                        print(f"[Warning] Error querying DexScaleServer at {host}:{port}: {e}")

            return all_workers

        # Otherwise, use filesystem registry (original behavior)
        from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry

        registry = DexScaleSimWorkerRegistry()
        workers = registry.get_all_servers(include_stale=include_stale)

        # Enrich with live status and detailed info from HTTP endpoints
        for worker in workers:
            port = worker.get('port')
            if port:
                try:
                    status = DexScaleServer.get_status(port)
                    if status:
                        worker['live_status'] = status
                except Exception:
                    pass

                try:
                    info = DexScaleServer.get_info(port)
                    if info:
                        # Add GPU memory info if available
                        if 'gpu' in info:
                            worker['gpu'] = info['gpu']
                except Exception:
                    pass

        return workers

    @staticmethod
    def get_status(port: int, host: str = "localhost") -> Optional[Dict]:
        """
        Get status of a specific dex worker.

        Args:
            port: HTTP port of the dex worker
            host: Hostname (default: localhost)

        Returns:
            Status dictionary or None if request fails
        """
        try:
            response = requests.get(f"http://{host}:{port}/status", timeout=2.0)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return None

    @staticmethod
    def is_busy(port: int, host: str = "localhost") -> Optional[bool]:
        """
        Check if a dex worker is busy executing a script.

        Args:
            port: HTTP port of the dex worker
            host: Hostname (default: localhost)

        Returns:
            True if busy, False if idle, None if request fails
        """
        status = DexScaleServer.get_status(port, host)
        if status:
            return status.get('is_busy', None)
        return None

    @staticmethod
    def get_info(port: int, host: str = "localhost") -> Optional[Dict]:
        """
        Get detailed info about a dex worker.

        Args:
            port: HTTP port of the dex worker
            host: Hostname (default: localhost)

        Returns:
            Info dictionary or None if request fails
        """
        try:
            response = requests.get(f"http://{host}:{port}/info", timeout=2.0)
            response.raise_for_status()
            return response.json()
        except Exception:
            return None

    @staticmethod
    def health_check(port: int, host: str = "localhost") -> bool:
        """
        Check if a dex worker is responding.

        Args:
            port: HTTP port of the dex worker
            host: Hostname (default: localhost)

        Returns:
            True if server is healthy, False otherwise
        """
        try:
            response = requests.get(f"http://{host}:{port}/health", timeout=2.0)
            return response.status_code == 200
        except Exception:
            return False

    @staticmethod
    def find_idle_worker() -> Optional[Dict]:
        """
        Find an idle dex worker on the local node.

        Returns:
            Worker info dictionary or None if no idle worker found
        """
        workers = DexScaleServer.discover_sim_workers(include_stale=False)

        for worker in workers:
            port = worker.get('port')
            if port:
                status = DexScaleServer.get_status(port)
                if status and not status.get('is_busy', True):
                    return worker

        return None

    @staticmethod
    def get_all_idle_workers() -> List[Dict]:
        """
        Get all idle dex workers on the local node.

        Returns:
            List of idle worker info dictionaries
        """
        workers = DexScaleServer.discover_sim_workers(include_stale=False)
        idle_workers = []

        for worker in workers:
            port = worker.get('port')
            if port:
                status = DexScaleServer.get_status(port)
                if status and not status.get('is_busy', True):
                    idle_workers.append(worker)

        return idle_workers

    @staticmethod
    def submit_script(
        server: Dict,
        script_path: Optional[str] = None,
        script_content: Optional[str] = None,
        script_name: Optional[str] = None,
        args: Optional[List[str]] = None,
        modify_script: bool = True,
        create_new_stage: bool = True,
        reuse_sim: bool = False,
    ) -> Optional[Dict]:
        """
        Submit a script to a dex worker for execution.

        Args:
            server: Worker dict from find_idle_worker() or discover_sim_workers()
            script_path: Path to script file (optional if script_content provided)
            script_content: Script content as string (optional if script_path provided)
            script_name: Name for the script (required if using script_content)
            args: List of CLI arguments to pass to the script
            modify_script: If True, inject arguments into script (default: True)
            create_new_stage: If True, create a fresh stage before script execution.
            reuse_sim: If True, adopt a compatible retained simulation at startup.
                Successful rollouts retain their simulation while idle in either mode.

        Returns:
            Response dictionary with status and script_path, or None if request fails

        Example:
            # Find idle worker and submit
            worker = DexScaleServer.find_idle_worker()
            if worker:
                result = DexScaleServer.submit_script(
                    server=worker,
                    script_path="/path/to/script.py",
                    args=["--worker_id", "0", "--num_envs", "4096"],
                    create_new_stage=False  # For long-running scripts
                )
        """
        try:
            port = server.get('port')
            # Always use localhost for same-node connections
            # Workers register with 'localhost' in hostname field
            host = 'localhost'

            if not port:
                print("Error: Server dict missing 'port' field")
                return None

            # Prepare request data
            data = {
                'script_path': script_path,
                'script_content': script_content,
                'script_name': script_name,
                'args': args or [],
                'modify_script': modify_script,
                'create_new_stage': create_new_stage,
                'reuse_sim': reuse_sim,
            }

            # Remove None values
            data = {k: v for k, v in data.items() if v is not None}

            response = submit_script(
                f"http://{host}:{port}/submit",
                json=data,
                timeout=60.0  # Longer timeout for Isaac Sim worker initialization
            )
            response.raise_for_status()
            return response.json()

        except Exception as e:
            print(f"Error submitting script: {e}")
            return None

    @staticmethod
    def print_sim_workers(workers: List[Dict]) -> None:
        """
        Pretty print dex worker information.

        Args:
            workers: List of worker info dictionaries
        """
        if not workers:
            print("No dex workers found")
            return

        print(f"\nFound {len(workers)} dex worker(s):")
        print("=" * 80)

        for i, worker in enumerate(workers, 1):
            print(f"\nWorker {i}:")
            print(f"  PID:         {worker.get('pid')}")
            print(f"  Hostname:    {worker.get('hostname')}")
            print(f"  Port:        {worker.get('port')}")
            print(f"  GPU:         {worker.get('device', worker.get('gpu_pool'))}")

            # Show GPU memory if available
            gpu_info = worker.get('gpu')
            if gpu_info:
                memory_used_mb = gpu_info.get('memory_used_mb', 0)
                print(f"  GPU Memory:  {memory_used_mb:.1f} MB used")

            # Show DexScaleServer location
            dex_server_host = worker.get('dex_server_host', worker.get('hostname', 'localhost'))
            dex_server_port = worker.get('dex_server_port', 'N/A')
            print(f"  DexScaleServer:   {dex_server_host}:{dex_server_port}")

            print(f"  Status:      {worker.get('status', 'unknown')}")
            print(f"  Script Dir:  {worker.get('script_dir')}")

            # Show queue size from live status if available
            live_status = worker.get('live_status')
            if live_status:
                print(f"  Queue Size:  {live_status.get('queue_size', 0)}")
            elif worker.get('queue_size') is not None:
                print(f"  Queue Size:  {worker.get('queue_size', 0)}")

        print("=" * 80)

    # ========================================================================
    # Standalone Script Execution Methods
    # ========================================================================

    def run_script(
        self,
        script_path: str,
        args: Optional[List[str]] = None,
        name: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        show_output: bool = True,
        shell: bool = False
    ) -> Optional[str]:
        """
        Run a Python or shell script as a standalone process.

        This is different from submit_script which submits to a worker.
        This method spawns a script directly as a subprocess, useful for
        running orchestrators or other management scripts.

        Args:
            script_path: Path to the script to run, or a dotted module name
                (``dex_scale.runners.single_task_orchestrator``) started with
                ``python -m``. Module names resolve on the server's install,
                so a client never has to know where the package lives.
            args: List of command-line arguments
            name: Optional name to identify this process (default: script
                filename, or the last component of the module name)
            env: Optional environment variables (merged with current env)
            cwd: Optional working directory
            show_output: If True, inherit stdout/stderr (default: True)
            shell: If True, run as shell script; if False, run as Python script (default: False)

        Returns:
            Process name/ID on success, None on failure

        Examples:
            # Run Python script (single task orchestrator)
            dex_server.run_script(
                script_path="orchestrator.py",
                args=["--task", "Isaac-Ant", "--num_envs", "4096"],
                name="orchestrator"
            )

            # Run shell script
            dex_server.run_script(
                script_path="setup.sh",
                args=["--verbose"],
                name="setup",
                shell=True
            )
        """
        module_name = _as_module_name(script_path)
        if module_name is not None:
            if importlib.util.find_spec(module_name) is None:
                print(f"[DexScaleServer] ✗ Module not found: {module_name}")
                return None
            if shell:
                print(f"[DexScaleServer] ✗ Module {module_name} cannot run as a shell script")
                return None
            if name is None:
                name = module_name.rsplit(".", 1)[-1]
        else:
            script_path = Path(script_path)
            if not script_path.exists():
                print(f"[DexScaleServer] ✗ Script not found: {script_path}")
                return None
            if name is None:
                name = script_path.stem

        with self.lock:
            if self._launch_cancelled(name):
                print(f"[DexScaleServer] ✗ Launch {name!r} was cancelled; use a new run name")
                return None
            if self._stop_pending(name):
                print(f"[DexScaleServer] ✗ Job {name!r} has unconfirmed cleanup; complete its stop first")
                return None

            # Check and remove an old identity under the same stop/launch fence.
            if name in self.standalone_processes:
                proc = self.standalone_processes[name]
                if proc.poll() is None:
                    print(f"[DexScaleServer] ✗ Process '{name}' is already running (PID {proc.pid})")
                    return None
                # A dead orchestrator can leave learners in separate sessions.
                from dex_scale.utils.job_processes import job_processes
                token = self._script_job_tokens[name]
                if job_processes(token):
                    raise RuntimeError(f"Job {name!r} still owns child processes; stop it before relaunch")
                del self.standalone_processes[name]
                del self._script_job_tokens[name]

        try:
            # Build command based on script type
            if shell:
                # For shell scripts, check if executable, otherwise use bash
                if os.access(script_path, os.X_OK):
                    # Script is executable, run directly
                    cmd = [str(script_path)]
                else:
                    # Not executable, use bash to run it
                    cmd = ["/bin/bash", str(script_path)]

                if args:
                    cmd.extend(args)
            else:
                # Python script or module - use current Python interpreter
                if module_name is not None:
                    cmd = [sys.executable, "-m", module_name]
                else:
                    cmd = [sys.executable, str(script_path)]
                if args:
                    cmd.extend(args)

                # Workers and orchestrators expose different canonical port options.
                worker_script = Path(__file__).resolve().parents[1] / "runners" / "sim_worker.py"
                is_worker = module_name == "dex_scale.runners.sim_worker" or (
                    module_name is None and Path(script_path).resolve() == worker_script
                )
                port_flag = "--dex_scale_server_port" if is_worker else "--dex_server_port"
                if not any(arg == port_flag or arg.startswith(port_flag + "=") for arg in (args or [])):
                    cmd.extend([port_flag, str(self.http_port)])

            # Prepare environment
            process_env = os.environ.copy()
            if env:
                process_env.update(env)

            # Export sys.path additions to PYTHONPATH so subprocesses inherit them
            # This ensures orchestrators and learners can import packages added via ``dex_scale server add_path``
            current_pythonpath = process_env.get('PYTHONPATH', '')
            pythonpath_entries = [current_pythonpath] if current_pythonpath else []
            pythonpath_entries.extend(sys.path)
            process_env['PYTHONPATH'] = os.pathsep.join(pythonpath_entries)
            process_env['DEX_SCRIPT_NAME'] = name
            from dex_scale.utils.job_processes import JOB_TOKEN_ENV
            job_token = uuid4().hex
            process_env[JOB_TOKEN_ENV] = job_token

            # Start process
            script_type = "shell script" if shell else "Python script"
            print(f"[DexScaleServer] Running {script_type}: {name}")
            print(f"[DexScaleServer] Command: {' '.join(cmd)}")

            # Default cwd to project root (where dex_scale is installed)
            if cwd is None:
                cwd = str(Path(__file__).parent.parent.parent.parent)

            # Log stdout and stderr to files
            log_dir = Path(cwd) / "logs" / "scripts"
            log_dir.mkdir(parents=True, exist_ok=True)
            stdout_log = log_dir / f"{name}.stdout.log"
            stderr_log = log_dir / f"{name}.stderr.log"
            stdout_file = open(stdout_log, 'w')
            stderr_file = open(stderr_log, 'w')

            if not shell:
                from dex_scale.utils.warm_process import COLD_ENV, WARM_ENV

                if self.warm_broker is None:
                    process_env.pop(WARM_ENV, None)
                    process_env[COLD_ENV] = "1"
                else:
                    process_env.pop(COLD_ENV, None)
                    process_env[WARM_ENV] = self.warm_broker.address
            try:
                with self.lock:
                    if self._launch_cancelled(name):
                        raise ValueError(f"Launch {name!r} was cancelled; use a new run name")
                    if self._stop_pending(name):
                        raise ValueError(f"Job {name!r} has unconfirmed cleanup; complete its stop first")
                    if name in self.standalone_processes:
                        raise ValueError(f"Job {name!r} was submitted concurrently")
                    process = subprocess.Popen(cmd, env=process_env, cwd=cwd,
                                               stdout=stdout_file, stderr=stderr_file)
                    self.standalone_processes[name] = process
                    self._script_job_tokens[name] = job_token
                    self._script_stop_records.pop(name, None)
            finally:
                stdout_file.close()
                stderr_file.close()

            record_event('launch', run=name, cause=f'pid={process.pid}')

            # Tail both logs to console with prefixes. ``errors='replace'`` so
            # a stray non-UTF-8 byte in the tailed log (e.g. an em-dash from a
            # progress bar) doesn't kill the tail thread mid-rollout.
            def _tail_log(log_path, prefix):
                with open(log_path, 'r', errors='replace') as f:
                    while process.poll() is None:
                        line = f.readline()
                        if line:
                            print(f"[{prefix}] {line}", end='', flush=True)
                        else:
                            time.sleep(0.1)
                    for line in f:
                        print(f"[{prefix}] {line}", end='', flush=True)
                # Store last 50 lines of stderr for API access
                if 'ERR' in prefix:
                    try:
                        with open(log_path, 'r', errors='replace') as f:
                            lines = f.readlines()
                            self._script_errors[name] = ''.join(lines[-50:])
                            record_event('process_exited', run=name, cause=f'exit={process.returncode}: {self._script_errors[name]}')
                    except Exception:
                        pass

            if show_output:
                threading.Thread(target=_tail_log, args=(stdout_log, name), daemon=True).start()
            threading.Thread(target=_tail_log, args=(stderr_log, f"{name}-ERR"), daemon=True).start()

            print(f"[DexScaleServer] ✓ Script started: {name} (PID {process.pid})")
            print(f"[DexScaleServer]   logs: {log_dir}/{name}.{{stdout,stderr}}.log")
            return name

        except Exception as e:
            record_event("launch_failed", run=name, cause=str(e))
            print(f"[DexScaleServer] ✗ Failed to run script: {e}")
            return None

    def stop_script(self, name: str, timeout: float = 30.0, *, expected_job_id: str | None = None) -> bool:
        """
        Stop a running standalone script.

        Args:
            name: Process name from run_script()
            timeout: Seconds to wait for graceful termination before force-kill.
                Default 30s gives the orchestrator's own shutdown chain enough
                budget — it has to /kill all rollouts, then run
                ``LearnerManager.stop()`` which itself escalates SIGINT →
                SIGTERM → SIGKILL with multi-second waits at each step
                (~12s upper bound for DDP cleanup). Anything shorter risks
                cutting off the learner's final ``buffer.close`` /
                ``policy_manager.close`` and leaks shared memory across runs.

        Returns:
            True if stopped successfully, False otherwise
        """
        with self.lock:
            previous = self._script_stop_records.get(name)
            if previous is not None and not previous.signals_finished:
                return False
            process = self.standalone_processes.get(name)
            token = self._script_job_tokens.get(name)
            if process is None or (expected_job_id is not None and token != expected_job_id):
                print(f"[DexScaleServer] ✗ No matching job '{name}' is running")
                return False
            claims = {gpu: owner for gpu, owner in self._worker_claims.items()
                      if _matches_run(name, owner)}
            if previous is not None and not previous.confirmed and previous.job_id == token:
                claims.update(previous.claims)
            workers = self._stop_workers(set(claims)) if claims else []
            stopped = _ScriptStop(token, process, claims, workers)
            self._script_stop_records[name] = stopped

        record_event('stop_requested', run=name)

        from dex_scale.utils.job_processes import stop_job_processes
        try:
            if process.poll() is None:
                print(f"[DexScaleServer] Stopping process '{name}' (PID {process.pid})...")
                process.terminate()
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)
            # Child identities survive a crashed/reaped parent and setsid().
            if not stop_job_processes(token):
                record_event("stop_unconfirmed", run=name, cause="Job descendants still running")
                print(f"[DexScaleServer] ✗ Job '{name}' still owns running processes")
                return False
            if claims and not self.stop_worker_scripts(timeout=timeout, gpu_ids=set(claims), workers=workers):
                record_event("stop_unconfirmed", run=name, cause="Rollout scripts not confirmed idle")
                print(f"[DexScaleServer] ✗ Job '{name}' still has unconfirmed rollout scripts")
                return False
        except Exception as exc:
            record_event('stop_unconfirmed', run=name, cause=str(exc))
            print(f"[DexScaleServer] ✗ Error stopping job '{name}': {exc}")
            return False
        finally:
            # No observer may release workers while this attempt can still
            # interrupt them. A later explicit retry may start a new attempt.
            with self.lock:
                stopped.signals_finished = True
        if not self._confirm_script_stop(name, stopped):
            return False
        print(f"[DexScaleServer] ✓ Job '{name}' stopped, including descendants")
        return True

    def _stop_pending(self, name: str) -> bool:
        """Called under self.lock to fence all ranks of an unconfirmed stop."""
        run = _run_name(name)
        return any(not stopped.confirmed and _run_name(script) == run
                   for script, stopped in self._script_stop_records.items())

    def _stopping_gpus(self) -> set[int]:
        """Captured GPU ownership survives a lost reply or an emptied claim map."""
        return {gpu for stopped in self._script_stop_records.values()
                if not stopped.confirmed for gpu in stopped.claims}

    def _confirm_script_stop(self, name: str, stopped: _ScriptStop) -> bool:
        with self.lock:
            if (self._script_stop_records.get(name) is not stopped
                    or not stopped.signals_finished
                    or self._script_job_tokens.get(name) not in (None, stopped.job_id)
                    or any(self._worker_claims.get(gpu) not in (None, owner)
                           for gpu, owner in stopped.claims.items())):
                return False
            self.standalone_processes.pop(name, None)
            self._script_job_tokens.pop(name, None)
            # Keep release in the same identity-fenced critical section. A
            # later name-only release could free a newly submitted job's claim.
            for gpu, owner in stopped.claims.items():
                siblings = any(_matches_run(script, owner)
                               for script in self.standalone_processes)
                if not siblings and self._worker_claims.get(gpu) == owner:
                    del self._worker_claims[gpu]
            stopped.confirmed = True
            stopped.process = None
            stopped.workers = []
            # Lost replies need receipts, but not an unbounded process history.
            confirmed = [key for key, value in self._script_stop_records.items() if value.confirmed]
            for key in confirmed[:-1024]:
                del self._script_stop_records[key]
        record_event('stop_confirmed', run=name)
        return True

    def script_stop_status(self, name: str, job_id: str) -> dict:
        """Reconcile cleanup and release confirmed claims without resending stop signals."""
        from dex_scale.utils.job_processes import job_processes

        result = {"job_id": job_id, "confirmed": False}
        with self.lock:
            stopped = self._script_stop_records.get(name)
            if (stopped is None or stopped.job_id != job_id
                    or self._script_job_tokens.get(name) not in (None, job_id)):
                return {**result, "message": "No matching stop receipt"}
            if stopped.confirmed:
                return {**result, "confirmed": True}
            if not stopped.signals_finished:
                return {**result, "message": "Stop interrupts are still in progress"}
            process, workers = stopped.process, stopped.workers
        if process.poll() is None or job_processes(job_id):
            return {**result, "message": "Job still owns running processes"}
        with ThreadPoolExecutor(max_workers=max(1, len(workers))) as executor:
            idle = all(executor.map(self._worker_idle, workers))
        if not idle:
            return {**result, "message": "Rollout scripts not confirmed idle"}
        return {**result, "confirmed": self._confirm_script_stop(name, stopped)}

    def get_script_status(self, name: str) -> Optional[Dict]:
        """
        Get status of a standalone script.

        Args:
            name: Process name from run_script()

        Returns:
            Status dict or None if not found
        """
        with self.lock:
            process = self.standalone_processes.get(name)
            if process is None:
                return None
            job_id = self._script_job_tokens[name]
            return_code = process.poll()

        status = {
            "name": name,
            "pid": process.pid,
            "running": return_code is None,
            "return_code": return_code,
            "job_id": job_id,
        }
        # Include last stderr lines for failed scripts
        if return_code is not None and return_code != 0 and name in self._script_errors:
            status["error"] = self._script_errors[name]
        return status

    def list_scripts(self) -> List[Dict]:
        """
        List all running standalone scripts.

        Returns:
            List of status dictionaries
        """
        scripts = []
        for name in list(self.standalone_processes.keys()):
            status = self.get_script_status(name)
            if status:
                scripts.append(status)
        return scripts

    def stop_all_scripts(self) -> bool:
        """Stop jobs and confirm worker scripts have exited, including orphans."""
        print("[DexScaleServer] Stopping all standalone scripts...")
        stopped = True
        for name in list(self.standalone_processes):
            stopped = self.stop_script(name) and stopped
        return self.stop_worker_scripts() and stopped

    def stop_worker_scripts(self, timeout: float = 30.0, gpu_ids: set[int] | None = None,
                            *, workers: list[dict] | None = None) -> bool:
        """Interrupt managed workers and confirm idle before reporting success."""

        if workers is None:
            workers = self._stop_workers(gpu_ids)
        if not workers:
            return True

        def stop_worker(worker: dict) -> bool:
            port = worker['port']
            if port is None:
                print(f"[DexScaleServer] Cannot confirm stop of worker {worker['pid']}: no endpoint")
                return False
            url = f"http://localhost:{port}"
            deadline = time.monotonic() + timeout
            try:
                response = requests.get(f"{url}/status", timeout=2.0)
                response.raise_for_status()
                status = response.json()
                if status['pid'] != worker['pid']:
                    raise ValueError("worker endpoint belongs to a different process")
                generation = status['submission_generation']
                if not isinstance(generation, str) or not generation:
                    raise ValueError("worker has no submission generation; update/restart the worker")
                worker['stop_generation'] = uuid4().hex
                response = requests.post(f"{url}/fence-submissions", json={
                    "expected_generation": generation, "generation": worker['stop_generation'],
                }, timeout=2.0)
                response.raise_for_status()
                execution_id = response.json()['execution_id']
                if execution_id is not None and (not isinstance(execution_id, str) or not execution_id):
                    raise ValueError("worker fence returned an invalid execution identity")
            except (requests.RequestException, ValueError, KeyError) as exc:
                print(f"[DexScaleServer] Cannot identify worker {worker['pid']} execution: {exc}")
                return False
            try:
                if execution_id is not None:
                    response = requests.post(f"{url}/kill", json={"execution_id": execution_id}, timeout=2.0)
                    response.raise_for_status()
            except requests.RequestException as exc:
                # The interrupt may have arrived even when its reply did not.
                # The execution token makes even a delayed request harmless to
                # a later job; observe cleanup without sending another interrupt.
                print(f"[DexScaleServer] Worker {worker['pid']} interrupt reply unconfirmed: {exc}")
            while True:
                if self._worker_idle(worker):
                    return True
                if time.monotonic() >= deadline:
                    print(f"[DexScaleServer] Worker {worker['pid']} still not confirmed idle")
                    return False
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))

        with ThreadPoolExecutor(max_workers=len(workers)) as executor:
            return all(list(executor.map(stop_worker, workers)))

    def _stop_workers(self, gpu_ids: set[int] | None) -> list[dict]:
        return [worker for pool in self.worker_pool.get_status()['pools']
                if gpu_ids is None or pool['gpu_id'] in gpu_ids for worker in pool['workers']]

    @staticmethod
    def _worker_idle(worker: dict) -> bool:
        if worker['port'] is None:
            return False
        try:
            response = requests.get(f"http://localhost:{worker['port']}/status", timeout=2.0)
            response.raise_for_status()
            status = response.json()
            return (status['pid'] == worker['pid'] and status['is_busy'] is False and status['queue_size'] == 0
                    and 'stop_generation' in worker
                    and status['submission_generation'] == worker['stop_generation'])
        except (requests.RequestException, ValueError, KeyError) as exc:
            print(f"[DexScaleServer] Cannot confirm stop of worker {worker['pid']}: {exc}")
            return False

    # ========================================================================
    # Worker Pool Management Methods
    # ========================================================================

    def configure_gpu_pool(self, gpu_id: int, worker_count: int, auto_respawn: bool = True):
        """
        Configure the worker pool for a specific GPU.

        Note: Workers can see all GPUs (CUDA_VISIBLE_DEVICES is not set) to enable
        CUDA IPC for distributed training. The gpu_id is used for organization only.
        Scripts executed by workers specify which GPU to actually use via --device flag.

        Args:
            gpu_id: GPU pool identifier (0, 1, 2, etc.) - for organization/tracking only
            worker_count: Desired number of workers in this pool
            auto_respawn: Whether to automatically respawn failed workers
        """
        self.worker_pool.configure_pool(gpu_id, worker_count, auto_respawn)

    def set_auto_respawn(self, gpu_id: int, enabled: bool):
        """
        Enable or disable auto-respawn for a GPU pool.

        Args:
            gpu_id: CUDA GPU ID
            enabled: Whether to enable auto-respawn
        """
        self.worker_pool.set_auto_respawn(gpu_id, enabled)

    def get_gpu_layout(self) -> gpu_layout.GPULayout:
        """Return cached GPU inventory, retrying unavailable queries on demand."""
        if self.gpu_layout is not None:
            return self.gpu_layout
        layout = gpu_layout.collect_gpu_layout()
        if layout["gpus"]:
            self.gpu_layout = layout
        return layout

    def start_worker_pool(self):
        """
        Start the worker pool manager.

        This will spawn initial workers and start health monitoring.
        """
        if self.gpu_layout is None:
            layout = self.get_gpu_layout()
            print(f"[DexScaleServer] GPU layout: {layout['summary']}")
            for gpu in layout["gpus"]:
                print(f"[DexScaleServer] SMI GPU {gpu['smi_index']}: {gpu['name']} "
                      f"PCI={gpu['pci_bus_id']} UUID={gpu['uuid']}")
            print(f"[DexScaleServer] GPU visibility: {layout['visibility']}")
            print(f"[DexScaleServer] nvidia-smi topo -m:\n{layout['topology']}")
            for error in layout["errors"]:
                print(f"[DexScaleServer] {error}")
        self.worker_pool.start()

    def restart_worker_pool(self, timeout: float = 540.0) -> None:
        """Recycle processes without shutting down the server; wait for ready endpoints."""

        unconfirmed = [name for name in list(self.standalone_processes)
                       if not self.stop_script(name)]
        self.stop_worker_scripts()
        # A busy or tainted worker must be replaced, even if /kill cannot finish.
        self.worker_pool.stop()
        for name in unconfirmed:
            if not self.stop_script(name):
                raise RuntimeError(f"Cannot restart pool: job {name!r} did not stop")
        self.worker_pool.start()
        deadline = time.monotonic() + timeout
        while True:
            status = self.worker_pool.get_status()
            if status['running'] and all(
                len(pool['workers']) == pool['desired_count']
                and all(worker['port'] is not None and worker['is_healthy']
                        for worker in pool['workers'])
                for pool in status['pools']
            ):
                workers = [worker for pool in status['pools'] for worker in pool['workers']]
                if not workers:
                    return
                with ThreadPoolExecutor(max_workers=len(workers)) as executor:
                    endpoints = list(executor.map(
                        self.get_status, [worker['port'] for worker in workers]))
                if all(endpoint is not None and endpoint.get('pid') == worker['pid']
                       and endpoint.get('is_busy') is False and endpoint.get('queue_size') == 0
                       for worker, endpoint in zip(workers, endpoints, strict=True)):
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError("Restarted worker pool did not become ready; inspect worker logs")
            time.sleep(0.2)

    def assert_restart_idle(self) -> None:
        """Refuse server replacement while jobs or queued worker scripts remain."""
        from dex_scale.utils.job_processes import job_processes

        self.get_worker_claims()  # Release claims belonging to fully cleaned-up jobs.
        with self.lock:
            if self._worker_claims:
                raise ValueError("Workers are claimed; stop their jobs before restarting the server")
            if any(process.poll() is None for process in self.standalone_processes.values()):
                raise ValueError("Scripts are running; stop their jobs before restarting the server")
            if any(job_processes(token) for token in self._script_job_tokens.values()):
                raise ValueError("Job children remain alive; complete job cleanup before restarting")
        for pool in self.get_worker_pool_status()["gpu_pools"].values():
            for worker in pool["workers"]:
                port = worker.get("port")
                status = self.get_status(port) if port else None
                if (not status or status.get("status") != "idle"
                        or status.get("is_busy") is not False or status.get("queue_size") != 0):
                    raise ValueError("Workers must be reachable, idle and have empty queues before restarting")

    def stop_worker_pool(self, *, verify_exit: bool = False) -> None:
        """Stop the worker pool manager and terminate all workers."""
        # Stop worker pool
        if verify_exit:
            self.worker_pool.stop(verify_exit=True)
        else:
            self.worker_pool.stop()

        # Stop standalone scripts
        self.stop_all_scripts()

        if self.warm_broker is not None:
            self.warm_broker.close()
            self.warm_broker = None

        # Stop HTTP server if running
        if self.http_server:
            try:
                self.http_server.stop()
                print("[DexScaleServer] HTTP API stopped")
            except Exception as e:
                print(f"[WARNING] Error stopping HTTP server: {e}")

    def get_worker_pool_status(self) -> Dict:
        """
        Get current status of all worker pools.

        Enriches worker info with port numbers from registry and queries each
        worker's HTTP endpoint for complete status information (hostname, script_dir, etc.).

        Worker enrichment is parallel and budgeted: an idle worker responds in
        ~10ms but a worker mid-Isaac-Sim-scene-load can hold its GIL for
        seconds, missing every HTTP poll until init finishes. Calling each
        worker's ``/status`` + ``/info`` serially with a 2s timeout makes a
        3-worker pool take up to 12s when all are loading; the outer
        ``/workers/discover`` self-call has a 5s timeout, so the discovery
        used to come back as ``workers: []`` even though the workers were
        alive and well. Running the enrichments through a
        :class:`ThreadPoolExecutor` reduces the wall time to ~max-per-worker
        instead of sum-per-worker, so a 3-worker pool finishes in ~2s
        worst-case and the discovery succeeds.

        Returns:
            Dictionary with pool status information
        """
        # Get base status from WorkerPoolManager (fast, no HTTP)
        status = self.worker_pool.get_status()

        # Get discovered workers for port enrichment
        discovered_workers = {}
        try:
            from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry
            registry = DexScaleSimWorkerRegistry()
            workers = registry.get_all_servers(include_stale=False)
            for worker in workers:
                pid = worker.get('pid')
                if pid:
                    discovered_workers[pid] = worker
        except Exception:
            pass  # If discovery fails, continue without enrichment

        # First pass: add port from registry if missing (no HTTP).
        worker_infos_with_port = []
        for pool in status.get('pools', []):
            for worker_info in pool.get('workers', []):
                pid = worker_info.get('pid')
                if pid and pid in discovered_workers:
                    discovered = discovered_workers[pid]
                    # The registry is the first signal that the worker
                    # finished DexScaleSimWorker initialization and has queue
                    # directories. Copy those fields before HTTP
                    # enrichment so a live-but-still-starting Isaac
                    # process is not mistaken for an idle job target.
                    for key in (
                        'hostname',
                        'port',
                        'script_dir',
                        'completed_dir',
                        'failed_dir',
                        'status',
                        'gpu_pool',
                        'dex_server_port',
                    ):
                        value = discovered.get(key)
                        if value is not None:
                            worker_info[key] = value
                    port = discovered.get('port')
                    if port:
                        worker_info['port'] = port
                if worker_info.get('port'):
                    worker_infos_with_port.append(worker_info)

        # Second pass: parallel HTTP enrichment. Two requests per worker
        # (``/status`` + ``/info``) issued concurrently; the per-call
        # timeout is small (2s) so a stuck worker is quickly written off
        # without holding up its siblings.
        def _enrich_one(worker_info):
            port = worker_info['port']
            try:
                worker_status = DexScaleServer.get_status(port, host="localhost")
                if not worker_status:
                    # The registry row carries the status the worker REGISTERED with ('idle', never
                    # updated). A worker too busy to answer within 2 s must not inherit it, or
                    # discovery hands a running collector's worker out as a restart target.
                    worker_info["status"] = "unresponsive"
                    worker_info["is_busy"] = None
                if worker_status:
                    worker_info.update({
                        "hostname": worker_status.get('hostname'),
                        "status": worker_status.get('status', 'unknown'),
                        "is_busy": worker_status.get('is_busy', False),
                        "script_dir": worker_status.get('script_dir'),
                        "completed_dir": worker_status.get('completed_dir'),
                        "failed_dir": worker_status.get('failed_dir'),
                        "queue_size": worker_status.get('queue_size', 0),
                        "currently_executing": worker_status.get('currently_executing'),
                        "last_failure": worker_status.get('last_failure'),
                    })
                worker_detailed_info = DexScaleServer.get_info(port, host="localhost")
                if worker_detailed_info and 'gpu' in worker_detailed_info:
                    worker_info['gpu'] = worker_detailed_info['gpu']
            except Exception:
                # Worker unresponsive — keep the base info (pid/port/
                # is_healthy from worker_pool) so discovery still sees it.
                pass

        if worker_infos_with_port:
            # Cap concurrency at the worker count — these are HTTP roundtrips
            # to localhost so the thread overhead is negligible.
            max_workers = min(len(worker_infos_with_port), 32)
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                # Wait for all to complete (each is bounded by the
                # underlying 2s requests timeout).
                wait([ex.submit(_enrich_one, wi) for wi in worker_infos_with_port])

        # Final pass: mark job readiness explicitly. A spawned Isaac Sim
        # process is healthy from the pool manager's perspective before
        # DexScaleSimWorker has initialized its queue directories, but it cannot
        # accept rollout scripts yet. Treat that phase as "starting"
        # instead of "idle".
        ready_statuses = {'idle', 'busy'}
        required_dirs = ('script_dir', 'completed_dir', 'failed_dir')
        for pool in status.get('pools', []):
            for worker_info in pool.get('workers', []):
                dirs_ready = all(worker_info.get(field) for field in required_dirs)
                status_value = worker_info.get('status')
                is_ready = (
                    worker_info.get('is_healthy', False)
                    and dirs_ready
                    and status_value in ready_statuses
                )
                worker_info['is_ready'] = bool(is_ready)
                if not is_ready:
                    worker_info.setdefault('queue_size', 0)
                    worker_info.setdefault('currently_executing', None)
                    if worker_info.get('is_healthy', False):
                        worker_info['status'] = 'starting'
                    else:
                        worker_info['status'] = 'unhealthy'
                    worker_info['is_busy'] = False

        # Convert to old format for backward compatibility
        gpu_pools = {}
        for pool in status.get('pools', []):
            gpu_id = pool['gpu_id']
            gpu_pools[gpu_id] = {
                "gpu_id": gpu_id,
                "desired_count": pool['desired_count'],
                "current_count": pool['actual_count'],
                "auto_respawn": pool['auto_respawn'],
                "workers": pool['workers']
            }

        return {
            "running": status['running'],
            "gpu_pools": gpu_pools
        }

    def _idle_ready_worker_gpus(self) -> set[int]:
        """Return GPU IDs with at least one initialized idle worker."""
        try:
            pool = self.get_worker_pool_status()
        except Exception:
            return set()

        ready_gpus = set()
        for gpu_id, gpu_pool in pool.get("gpu_pools", {}).items():
            try:
                gpu_index = int(gpu_id)
            except (TypeError, ValueError):
                continue
            for worker in gpu_pool.get("workers", []):
                if (
                    worker.get("is_ready", False)
                    and worker.get("status") == "idle"
                    and not worker.get("is_busy", False)
                ):
                    ready_gpus.add(gpu_index)
                    break
        return ready_gpus

    def claim_workers(self, gpu_ids: List[int], job_name: str) -> Dict:
        """Atomically claim idle workers on specified GPUs for a job.

        Args:
            gpu_ids: GPU indices to claim (e.g. [0, 1, 2])
            job_name: Name of the job claiming the workers

        Returns:
            Dict with 'claimed' (list of claimed GPU IDs) and 'unavailable' (already claimed)

        Raises:
            ValueError if any requested GPU is already claimed by another job
        """
        ready_gpus = self._idle_ready_worker_gpus()

        # Purge claims held by dead jobs first (get_worker_claims takes the
        # lock itself, so call it before ours) — a crashed or killed run
        # must not block relaunch until something happens to read claims.
        self.get_worker_claims()

        with self.lock:
            # Check which GPUs are available. A live process is not enough:
            # DexScaleSimWorker must have initialized its queue directories and be
            # idle before launch can safely submit jobs to it.
            if job_name in self._cancelled_launches:
                return {"claimed": [], "unavailable": {str(gpu): "cancelled" for gpu in gpu_ids}}
            if self._stop_pending(job_name):
                return {"claimed": [], "unavailable": {str(gpu): "stopping" for gpu in gpu_ids}}
            stopping_gpus = self._stopping_gpus()
            unavailable = {}
            for gpu_id in gpu_ids:
                if gpu_id in stopping_gpus:
                    unavailable[gpu_id] = "stopping"
                    continue
                if gpu_id in self._worker_claims:
                    existing = self._worker_claims[gpu_id]
                    if existing != job_name:
                        unavailable[gpu_id] = existing
                    continue
                if gpu_id not in ready_gpus:
                    unavailable[gpu_id] = "not_ready"

            if unavailable:
                return {
                    "claimed": [],
                    "unavailable": {str(k): v for k, v in unavailable.items()},
                }

            # All available — claim atomically
            for gpu_id in gpu_ids:
                self._worker_claims[gpu_id] = job_name

            print(f"[DexScaleServer] Workers claimed: GPU {gpu_ids} → {job_name}")
            return {
                "claimed": gpu_ids,
                "unavailable": {},
            }

    def _launch_cancelled(self, name: str) -> bool:
        return name in self._cancelled_launches or _run_name(name) in self._cancelled_launches

    def cancel_pending_launch(self, job_name: str) -> list[int]:
        """Cancel a never-submitted run, fencing delayed claims and submissions.

        A submitted job must use ordinary stop and confirmed cleanup instead.
        Cancellation is idempotent and retained for this server's lifetime.
        """
        if not isinstance(job_name, str) or not job_name.strip():
            raise ValueError("job_name must be non-empty")
        with self.lock:
            if self._stop_pending(job_name):
                raise ValueError(f"Job {job_name!r} has unconfirmed cleanup; complete its stop first")
            for name in self.standalone_processes:
                if _matches_run(name, job_name):
                    raise ValueError(f"Job {job_name!r} was already submitted; stop it and confirm cleanup")
            self._cancelled_launches.add(job_name)
            released = [gpu for gpu, owner in self._worker_claims.items() if owner == job_name]
            for gpu in released:
                del self._worker_claims[gpu]
            return released


    def release_workers(self, job_name: str, gpu_ids: list[int] | None = None) -> List[int]:
        """Release the job's claims on selected GPUs, or all GPUs when omitted.

        Args:
            job_name: Name of the job releasing workers
            gpu_ids: Optional GPU subset; claims belonging to other jobs are preserved.

        Returns:
            List of GPU IDs that were released
        """
        if gpu_ids is not None and (
            not isinstance(gpu_ids, list) or any(type(gpu) is not int or gpu < 0 for gpu in gpu_ids)
        ):
            raise ValueError("gpu_ids must be a list of nonnegative GPU indices")
        with self.lock:
            requested = {gpu for gpu, owner in self._worker_claims.items()
                         if owner == job_name and (gpu_ids is None or gpu in gpu_ids)}
            pending = [f"{name} (job {stopped.job_id})"
                       for name, stopped in self._script_stop_records.items()
                       if not stopped.confirmed and (
                           _run_name(name) == _run_name(job_name) or requested.intersection(stopped.claims))]
            if pending:
                raise RuntimeError(
                    f"Cannot release workers for {job_name}: waiting for process and worker cleanup "
                    f"confirmation for {', '.join(pending)}. Inspect stop status; if cleanup cannot "
                    "be confirmed, recover with dex_scale pool restart."
                )
            released = sorted(requested)
            for gpu_id in released:
                del self._worker_claims[gpu_id]

            if released:
                print(f"[DexScaleServer] Workers released: GPU {released} (was {job_name})")
            return released

    def get_worker_claims(self) -> Dict[int, str]:
        """Release exited jobs only after their children are gone and workers are idle."""
        from dex_scale.utils.job_processes import job_processes

        with self.lock:
            completed = {
                name for name, proc in self.standalone_processes.items()
                if proc.poll() is not None and not job_processes(self._script_job_tokens[name])
            }
            candidates = {}
            stopping_gpus = self._stopping_gpus()
            for gpu_id, job in self._worker_claims.items():
                if gpu_id in stopping_gpus or self._stop_pending(job):
                    continue
                matching = {name: proc for name, proc in self.standalone_processes.items()
                            if _matches_run(name, job)}
                if matching and all(name in completed for name in matching):
                    candidates[gpu_id] = (job, matching)
            if not candidates:
                return dict(self._worker_claims)

        # Persistent workers are not descendants of the job. A terminal parent exit
        # alone cannot establish that its rollout scripts have finished.
        pools = self.get_worker_pool_status()["gpu_pools"]
        with self.lock:
            stopping_gpus = self._stopping_gpus()
            for gpu_id, (job, matching) in candidates.items():
                if gpu_id in stopping_gpus or self._stop_pending(job):
                    continue
                workers = pools.get(gpu_id, pools.get(str(gpu_id), {})).get("workers", [])
                idle = workers and all(
                    worker.get("is_ready") and worker.get("is_busy") is False
                    and worker.get("queue_size") == 0 for worker in workers
                )
                if (idle and self._worker_claims.get(gpu_id) == job
                        and all(self.standalone_processes.get(name) is proc
                                for name, proc in matching.items())):
                    del self._worker_claims[gpu_id]
            return dict(self._worker_claims)

    def print_worker_pool_status(self):
        """Print a formatted status report."""
        status = self.get_worker_pool_status()

        print("\n" + "="*60)
        print("DEXSERVER WORKER POOL STATUS")
        print("="*60)
        print(f"Pool Running: {status['running']}")
        print()

        for gpu_id, pool_status in status["gpu_pools"].items():
            print(f"GPU {gpu_id}:")
            print(f"  Desired: {pool_status['desired_count']}, Current: {pool_status['current_count']}")
            print(f"  Auto-respawn: {pool_status['auto_respawn']}")
            print(f"  Workers:")

            for worker in pool_status["workers"]:
                uptime_str = f"{worker['uptime']:.1f}s"
                health = "✓" if worker["is_healthy"] else "✗"
                port_str = f"Port {worker['port']}" if worker['port'] else "Port N/A"
                print(f"    [{health}] Worker {worker['worker_index']}: PID {worker['pid']} | {port_str} | "
                      f"Uptime {uptime_str} | Restarts {worker['restart_count']}")

            if not pool_status["workers"]:
                print("    (no workers)")
            print()

        print("="*60)
