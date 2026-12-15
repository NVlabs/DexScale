"""
HTTP server for DexScale simulation worker discovery and status API.

Provides REST endpoints for worker status and script submission.
"""

import importlib
import json
import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import psutil
from flask import Flask, jsonify, request

from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry
from dex_scale.sim_worker.script_executor import CREATE_NEW_STAGE_MARKER, REUSE_SIM_MARKER, ScriptRequest
from dex_scale.utils import gpu_utils
from dex_scale.utils.build_info import loaded_builds
from dex_scale.utils.http_helpers import (
    bad_request,
    error,
    get_request_json,
    health_check,
    not_found,
    success,
)
from dex_scale.utils.paths import checkout_import_root
from dex_scale.utils.script_utils import finished_script_marker, inject_cli_args


class DexScaleSimWorkerHTTP:
    """
    HTTP server for dex worker discovery and status API.

    Runs Flask in a separate thread alongside the main dex worker loop.
    """

    def __init__(self, dex_worker, host: str = "0.0.0.0", port: int = 0, gpu_pool: Optional[str] = None, dex_server_port: Optional[int] = None):
        """
        Initialize HTTP server.

        Args:
            dex_worker: DexScaleSimWorker instance to monitor
            host: Host to bind to (default: 0.0.0.0 for all interfaces)
            port: Port to bind to (default: 0 for auto-assignment)
            gpu_pool: GPU pool ID this worker belongs to (optional)
            dex_server_port: Port of DexScaleServer managing this worker (optional)
        """
        self.dex_worker = dex_worker
        self.host = host
        self.port = port
        self.actual_port = None
        self.gpu_pool = gpu_pool.split(':')[1] if gpu_pool and ':' in gpu_pool else gpu_pool
        self.dex_worker_port = dex_server_port
        self.registry = DexScaleSimWorkerRegistry()

        # Create Flask app
        self.app = Flask('dex_scale_sim_worker_api')
        self.app.json.sort_keys = False  # Preserve key order
        self._setup_routes()

        # Thread control
        self._server_thread = None
        self._shutdown_flag = threading.Event()
        self._heartbeat_thread = None

    def _get_worker_status(self) -> Dict:
        """Get current worker status information."""
        return {
            "supports_deps_update": True,
            **self.dex_worker.executor.get_status(),
            'last_failure': self._last_failure(),
        }

    def _last_failure(self) -> Optional[Dict]:
        """The newest failed script's error, so a UI can show why the worker went idle."""
        failed_dir = getattr(self.dex_worker, 'failed_dir', None)
        try:
            errors = sorted(Path(str(failed_dir)).glob('*.error'), key=lambda p: p.stat().st_mtime)
        except (OSError, TypeError):
            return None
        if not errors:
            return None
        newest = errors[-1]
        try:
            lines = [line for line in newest.read_text(errors='replace').splitlines() if line.strip()]
        except OSError:
            return None
        return {
            'script': newest.stem + '.py',
            'at': newest.stat().st_mtime,
            'error': lines[-1][:400] if lines else '',
            'tail': '\n'.join(lines[-12:])[:3000],
        }

    def _pool_role_info(self) -> Dict:
        """Role, visualizer and viewer ports a directly addressed worker reports about itself."""
        from dex_scale.server.worker_pool_manager import worker_role_info

        return worker_role_info(getattr(self.dex_worker, 'args_cli', None))

    def _get_gpu_info(self) -> Optional[Dict]:
        """
        Get GPU memory usage information.

        Returns:
            Dictionary with GPU info, or None if not available
        """
        return gpu_utils.get_detailed_gpu_memory_info(self.gpu_pool)

    def _setup_routes(self):
        """Setup Flask routes."""

        @self.app.route('/health', methods=['GET'])
        def health():
            """Basic health check endpoint."""
            return jsonify(health_check()[0])

        @self.app.route('/submit', methods=['POST'])
        def submit_script():
            try:
                with self.dex_worker.executor.submission(request.headers.get("X-Dex-Submission-Generation", "")):
                    return prepare_submission()
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=409)[0]), 409

        @self.app.route('/fence-submissions', methods=['POST'])
        def fence_submissions():
            data = get_request_json()
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            expected, generation = data.get("expected_generation"), data.get("generation")
            if not all(isinstance(value, str) and value for value in (expected, generation)) or expected == generation:
                return jsonify(bad_request("Distinct nonempty submission generations are required")[0]), 400
            try:
                execution_id = self.dex_worker.executor.fence_submissions(expected, generation)
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=409)[0]), 409
            return jsonify(success("Submissions fenced", submission_generation=generation, execution_id=execution_id)[0])

        def prepare_submission():
            """
            Submit a script for execution.

            Request body (JSON):
            {
                "script_path": "/path/to/script.py",  # Path to script file
                "script_content": "...",  # Or script content directly
                "script_name": "my_script.py",  # Optional: script filename
                "args": ["--arg1", "value1"],  # Optional: CLI arguments
                "modify_script": true,  # Optional: modify script to include args
                "create_new_stage": true,  # Optional: create a stage before this script; defaults to not reuse_sim
                "reuse_sim": false  # Optional: adopt a compatible retained simulation at startup.
                                    # Successful rollouts retain their simulation while idle in either mode.
            }

            Note:
                create_new_stage and reuse_sim add special marker comments to the script
                instead of passing them as arguments, so they won't interfere with the
                script's argparser.

            Returns:
            {
                "status": "success",
                "script_path": "/path/to/queued/script.py",
                "message": "Script submitted successfully"
            }
            """
            # Get and validate request data
            data = get_request_json()
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            script_path = data.get('script_path')
            script_content = data.get('script_content')
            script_name = data.get('script_name')
            args = data.get('args', [])
            modify_script = data.get('modify_script', True)
            reuse_sim = data.get('reuse_sim', False)
            reload_modules = data.get('reload_modules', [])
            deps_config = data.get('deps_config')
            create_new_stage = data.get('create_new_stage', not reuse_sim)

            # Validate input
            if not script_path and not script_content:
                return jsonify(bad_request('Either script_path or script_content must be provided')[0])

            # Determine script name
            if not script_name:
                if script_path:
                    script_name = Path(script_path).name
                else:
                    return jsonify(bad_request('script_name is required when providing script_content')[0])

            # Ensure .py extension
            if not script_name.endswith('.py'):
                script_name += '.py'

            try:
                ScriptRequest(Path(script_name), create_new_stage=create_new_stage, reuse_sim=reuse_sim, reload_modules=reload_modules, deps_config=deps_config)
            except ValueError as e:
                body, code = bad_request(str(e))
                return jsonify(body), code

            # Get script content
            try:
                if script_path:
                    script_path_obj = Path(script_path)
                    if not script_path_obj.exists():
                        return jsonify(not_found(f'Script file not found: {script_path}')[0])

                    with open(script_path_obj, 'r') as f:
                        content = f.read()
                else:
                    content = script_content

                # Request flags travel as leading marker comments
                if reuse_sim:
                    content = REUSE_SIM_MARKER + "\n" + content
                if create_new_stage:
                    content = CREATE_NEW_STAGE_MARKER + "\n" + content

                if reload_modules:
                    from dex_scale.utils.task_reload import reload_marker
                    content = reload_marker(reload_modules) + "\n" + content

                if deps_config is not None:
                    from dex_scale.utils.collector_deps import DEPS_MARKER
                    content = DEPS_MARKER + json.dumps(deps_config) + "\n" + content

                # Modify script to include CLI arguments if requested
                if args and modify_script:
                    content = inject_cli_args(content, args)

                dest_path = self.dex_worker.executor.publish_submission(
                    request.headers.get("X-Dex-Submission-Generation", ""), script_name, content,
                )

                return jsonify(success(
                    'Script submitted successfully',
                    script_path=str(dest_path),
                    script_name=dest_path.name,
                    args_injected=bool(args and modify_script),
                    create_new_stage=create_new_stage,
                    reuse_sim=reuse_sim,
                )[0])

            except ValueError as e:
                return jsonify(error(str(e), status_code=409)[0]), 409
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/restart', methods=['POST'])
        def restart():
            """
            Restart this worker process.

            Schedules a graceful shutdown so the DexScaleServer pool manager
            can respawn the worker (when auto_respawn is enabled).
            """
            def _schedule_exit():
                time.sleep(0.5)  # allow HTTP response to be sent
                self.dex_worker.shutdown_requested = True
                self.dex_worker.running = False

            threading.Thread(target=_schedule_exit, daemon=True).start()
            return jsonify(success("Worker restart requested")[0])

        @self.app.route('/status', methods=['GET'])
        def status():
            """
            Detailed status endpoint.

            Returns current server status including:
            - Whether server is busy
            - Currently executing script
            - Queue size
            - GPU information
            """
            worker_status = self._get_worker_status()
            is_busy = worker_status['is_busy']

            status_info = {
                'pid': os.getpid(),
                'hostname': socket.gethostname(),
                'status': 'busy' if is_busy else 'idle',
                'port': self.actual_port,
                'script_dir': str(self.dex_worker.script_dir.absolute()),
                'completed_dir': str(self.dex_worker.completed_dir.absolute()),
                'failed_dir': str(self.dex_worker.failed_dir.absolute()),
                'timestamp': time.time(),
                **worker_status  # Include is_busy, currently_executing, queue_size, queued_scripts
            }

            script_name = request.args.get("script_name")
            if script_name is not None:
                if not script_name or Path(script_name).name != script_name or script_name in (".", ".."):
                    return jsonify(bad_request("script_name must be a nonempty filename")[0]), 400
                script = Path(script_name)
                executing = worker_status["currently_executing"]
                state = "unknown"
                if executing and Path(executing).name == script_name:
                    state = "running"
                elif (self.dex_worker.script_dir / script_name).is_file():
                    state = "queued"
                else:
                    for kind, directory in (("completed", self.dex_worker.completed_dir),
                                            ("failed", self.dex_worker.failed_dir)):
                        if finished_script_marker(directory, script, None):
                            state = kind
                            if kind == "failed":
                                error_path = finished_script_marker(directory, script.with_suffix(".error"), None)
                                if error_path is not None:
                                    try:
                                        status_info["script_error"] = error_path.read_text(errors="replace")[-8192:]
                                    except OSError:
                                        logging.getLogger(__name__).warning("Cannot read crash details from %s", error_path, exc_info=True)
                            break
                status_info["script_state"] = state

            return jsonify(status_info)

        @self.app.route('/kill', methods=['POST'])
        def kill_script():
            """
            Kill the currently executing script.

            Optional JSON ``script_name`` limits the interrupt to that submission.
            ``execution_id`` from /status also fences reuse of the same filename.

            Returns:
                200: Script interrupt requested successfully
                404: No script currently running
            """
            data = request.get_json() if request.is_json else {}
            if not isinstance(data, dict):
                return jsonify(bad_request('Expected a JSON object')[0]), 400
            script_name = data.get('script_name')
            execution_id = data.get('execution_id')
            if 'execution_id' in data and (not isinstance(execution_id, str) or not execution_id):
                return jsonify(bad_request('execution_id must be a nonempty string')[0]), 400
            if script_name is not None and (
                not isinstance(script_name, str) or not script_name or Path(script_name).name != script_name
            ):
                return jsonify(bad_request('script_name must be a nonempty filename')[0]), 400
            if self.dex_worker.executor.currently_executing is None:
                return jsonify(not_found('No script currently running')[0])

            currently_running = str(self.dex_worker.executor.currently_executing)

            # Set interrupt flag - the trace function will raise KeyboardInterrupt
            interrupted = self.dex_worker.executor.request_interrupt(script_name=script_name, execution_id=execution_id)

            return jsonify(success(
                f'Interrupt requested for script: {currently_running}',
                script=currently_running, interrupted=interrupted
            )[0])

        @self.app.route('/discover', methods=['GET'])
        def discover():
            """
            Discover all dex workers on the local node.

            Returns list of all registered workers with their status.
            """
            include_stale = request.args.get('include_stale', 'false').lower() == 'true'
            servers = self.registry.get_all_servers(include_stale=include_stale)

            return jsonify(success(
                node=socket.gethostname(),
                count=len(servers),
                servers=servers
            )[0])

        @self.app.route('/info', methods=['GET'])
        def info():
            """
            Get detailed worker information.

            Includes process info, system resources, etc.
            """
            process = psutil.Process(os.getpid())

            info_data = {
                'pid': os.getpid(),
                'hostname': socket.gethostname(),
                'port': self.actual_port,
                'script_dir': str(self.dex_worker.script_dir.absolute()),
                'completed_dir': str(self.dex_worker.completed_dir.absolute()),
                'failed_dir': str(self.dex_worker.failed_dir.absolute()),
                'polling_interval': self.dex_worker.polling_interval,
                'process': {
                    'cpu_percent': process.cpu_percent(),
                    'memory_mb': process.memory_info().rss / 1024 / 1024,
                    'num_threads': process.num_threads(),
                    'create_time': process.create_time(),
                },
                'gpu': self._get_gpu_info(),
                'status': self._get_worker_status(),
                'timestamp': time.time(),
                **self._pool_role_info(),
                'builds': loaded_builds(),
            }

            return jsonify(info_data)

        @self.app.route('/add_path', methods=['POST'])
        def add_path():
            """
            Add a directory to sys.path for this worker.

            Auto-detects src/ layout: if <path>/src holds a package, adds <path>/src instead.

            Request body:
            {
                "path": "/tmp/shared_packages_123/site-packages",
                "reload_modules": true   # Optional: invalidate import caches
                                         #          so failed-import sentinels
                                         #          don't block the new path.
            }

            ``reload_modules`` (default True) handles the foot-gun where a
            long-running worker previously tried ``import X`` *before* the
            path was added, leaving a stale ``None`` entry in
            ``sys.modules`` (Python's "failed-import sentinel"). Without
            clearing those, the next ``import X`` raises
            ``ImportError: import of 'X' halted; None in sys.modules``
            even though ``sys.path`` now contains the right directory.
            Also calls :func:`importlib.invalidate_caches` so newly-
            added sys.path entries get scanned by path finders that
            cached their search results.
            """

            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']
            reload_modules = data.get('reload_modules', True)

            try:
                path = checkout_import_root(path)

                # Add to sys.path if not already there
                if path not in sys.path:
                    sys.path.insert(0, path)
                    added = True
                else:
                    added = False

                cleared_modules: list = []
                if reload_modules:
                    # Drop stale ``None`` sentinels from sys.modules.
                    # These get planted by Python on every failed
                    # ``import X`` attempt and persist for the lifetime
                    # of the process — short-circuiting all future
                    # imports of that name without re-resolution.
                    for name, mod in list(sys.modules.items()):
                        if mod is None:
                            del sys.modules[name]
                            cleared_modules.append(name)
                    # Force path-finders to re-scan sys.path. Without this
                    # the import system's MetaPathFinder cache can still
                    # claim "module not found" for the new path entry.
                    importlib.invalidate_caches()

                result_kwargs = {
                    'path': path,
                    'sys_path_length': len(sys.path),
                    'pid': os.getpid(),
                }
                if reload_modules:
                    result_kwargs['cleared_modules'] = cleared_modules
                    result_kwargs['cleared_count'] = len(cleared_modules)

                return jsonify(success(
                    'Path added to sys.path' if added else 'Path already in sys.path',
                    **result_kwargs
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/remove_path', methods=['POST'])
        def remove_path():
            """
            Remove a directory from sys.path for this worker.

            Request body:
            {
                "path": "/tmp/shared_packages_123/site-packages",
                "reload_modules": true  # Optional: unload modules from this path
            }
            """

            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']
            reload_modules = data.get('reload_modules', False)

            try:
                # Unload modules from this path first (if requested)
                unloaded_modules = []
                if reload_modules:
                    module_root = Path(path).absolute()
                    resolved_module_root = module_root.resolve()
                    modules_to_remove = []

                    # Find all modules loaded from this path
                    for module_name, module in list(sys.modules.items()):
                        if module is None:
                            continue

                        # Skip dex_scale and system packages
                        if module_name.startswith('dex_scale'):
                            continue

                        try:
                            module_file = getattr(module, '__file__', None)
                            if not module_file:
                                continue
                            module_path = Path(module_file)
                            # Synthetic library paths do not identify files relative to our cwd.
                            if not module_path.is_absolute():
                                continue
                            # Sync may have replaced the recorded file with an external symlink.
                            if (
                                module_path.is_relative_to(module_root)
                                or module_path.resolve().is_relative_to(resolved_module_root)
                            ):
                                modules_to_remove.append(module_name)
                        except:
                            continue

                    # Remove modules from sys.modules
                    for module_name in modules_to_remove:
                        del sys.modules[module_name]
                        unloaded_modules.append(module_name)

                # Remove from sys.path if present
                if path in sys.path:
                    sys.path.remove(path)
                    removed = True
                else:
                    removed = False

                # Build result with optional reload info
                result_kwargs = {
                    'path': path,
                    'sys_path_length': len(sys.path),
                    'pid': os.getpid()
                }

                if reload_modules:
                    result_kwargs['unloaded_modules'] = unloaded_modules
                    result_kwargs['unloaded_count'] = len(unloaded_modules)

                return jsonify(success(
                    'Path removed from sys.path' if removed else 'Path not in sys.path',
                    **result_kwargs
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/paths', methods=['GET'])
        def list_paths():
            """List this worker's sys.path entries."""
            return jsonify(success(paths=sys.path, count=len(sys.path), pid=os.getpid())[0])

        @self.app.route('/reload_prefixes', methods=['GET'])
        def list_reload_prefixes():
            """List the current hot-reload include prefixes."""
            prefixes = sorted(self.dex_worker.executor.reload_prefixes)
            return jsonify(success(prefixes=prefixes, count=len(prefixes), pid=os.getpid())[0])

        @self.app.route('/reload_prefixes/add', methods=['POST'])
        def add_reload_prefix():
            """Add a module-name prefix to the hot-reload include list.

            Request body: ``{"prefix": "dextrah"}`` or ``{"prefixes": ["a","b"]}``.

            Idempotent (set semantics). Takes effect on the NEXT script
            execution — the current reload_modules pass uses the snapshot
            at script-start.
            """
            data = get_request_json([])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            new = list(data.get('prefixes') or [])
            if data.get('prefix'):
                new.append(data['prefix'])
            new = [p.strip() for p in new if isinstance(p, str) and p.strip()]
            if not new:
                return jsonify(error("Provide 'prefix' or 'prefixes'", status_code=400)[0])
            added = []
            for p in new:
                if p not in self.dex_worker.executor.reload_prefixes:
                    self.dex_worker.executor.reload_prefixes.add(p)
                    added.append(p)
            return jsonify(success(
                f"Added {len(added)} prefix(es) to reload include list",
                added=added,
                prefixes=sorted(self.dex_worker.executor.reload_prefixes),
                pid=os.getpid(),
            )[0])

        @self.app.route('/reload_prefixes/remove', methods=['POST'])
        def remove_reload_prefix():
            """Remove a module-name prefix from the hot-reload include list.

            Request body: ``{"prefix": "dextrah"}`` or ``{"prefixes": [...]}``.
            """
            data = get_request_json([])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            targets = list(data.get('prefixes') or [])
            if data.get('prefix'):
                targets.append(data['prefix'])
            targets = [p.strip() for p in targets if isinstance(p, str) and p.strip()]
            removed = []
            for p in targets:
                if p in self.dex_worker.executor.reload_prefixes:
                    self.dex_worker.executor.reload_prefixes.discard(p)
                    removed.append(p)
            return jsonify(success(
                f"Removed {len(removed)} prefix(es) from reload include list",
                removed=removed,
                prefixes=sorted(self.dex_worker.executor.reload_prefixes),
                pid=os.getpid(),
            )[0])

    def _heartbeat_loop(self):
        """Background thread to update heartbeat in registry."""
        pid = os.getpid()

        while not self._shutdown_flag.is_set():
            try:
                self.registry.update_heartbeat(pid)
            except Exception as e:
                print(f"[WARNING] Heartbeat update failed: {e}")

            # Wait 5 seconds or until shutdown
            self._shutdown_flag.wait(timeout=5.0)

    def start(self):
        """Start the HTTP server in a background thread."""

        def run_server():
            # Disable Flask's default logging for cleaner output
            log = logging.getLogger('werkzeug')
            log.setLevel(logging.ERROR)

            # Run Flask with auto-assigned port if port=0
            self.app.run(
                host=self.host,
                port=self.port,
                debug=False,
                use_reloader=False,
                threaded=True
            )

        # Start Flask in background thread
        self._server_thread = threading.Thread(target=run_server, daemon=True)
        self._server_thread.start()

        # Detect actual port
        time.sleep(1.0)
        if self.port == 0:
            process = psutil.Process(os.getpid())
            for attempt in range(5):
                for conn in process.connections():
                    if conn.status == 'LISTEN' and conn.laddr.port > 1024:
                        self.actual_port = conn.laddr.port
                        break
                if self.actual_port:
                    break
                time.sleep(0.5)
            if not self.actual_port:
                self.actual_port = 0
        else:
            self.actual_port = self.port

        # Register in filesystem
        self.registry.register_server({
            'pid': os.getpid(),
            'hostname': socket.gethostname(),
            'port': self.actual_port,
            'script_dir': str(self.dex_worker.script_dir.absolute()),
            'completed_dir': str(self.dex_worker.completed_dir.absolute()),
            'failed_dir': str(self.dex_worker.failed_dir.absolute()),
            'status': 'idle',
            'gpu_pool': self.gpu_pool,
            'dex_server_port': self.dex_worker_port,
        })

        # Start heartbeat
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

        print(f"[HTTP] Server started on http://{self.host}:{self.actual_port}")

    def stop(self):
        """Stop the HTTP server and unregister from registry."""
        self._shutdown_flag.set()
        self.registry.unregister_server(os.getpid())
        print("[HTTP] Server stopped")
