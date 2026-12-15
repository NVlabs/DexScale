# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
DexScale simulation worker library.

This module provides the DexScaleSimWorker class for executing Python scripts within
an Isaac Sim environment. The process entry point is ``dex_scale.runners.sim_worker``.
"""

import os
import queue as queue_module
import signal
import socket
import time
import traceback
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, Optional

from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry
from dex_scale.server.worker_pool_manager import worker_role_info
from dex_scale.sim_worker.script_executor import ScriptExecutor

# Import Isaac Lab/Isaac Sim modules (these must be imported after AppLauncher)
try:
    import gymnasium as gym
    import torch
    from isaaclab.utils.timer import Timer
    Timer.enable = False
    Timer.enable_display_output = False
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    from dex_scale.sim_worker.api import DexScaleSimWorkerAPI
except ImportError as e:
    # This module is imported before AppLauncher starts Kit, where these are
    # genuinely unavailable, so the failure cannot be raised here. Keep it so
    # ``run`` can name it: otherwise a real breakage (an import path that moved
    # between Isaac Lab versions) stays invisible until an unbound name surfaces
    # as a NameError hundreds of lines away, pointing at the use, not the cause.
    _ISAAC_IMPORT_ERROR = e
else:
    _ISAAC_IMPORT_ERROR = None

# PLACEHOLDER: Extension template (do not remove this comment)


class DexScaleSimWorker:
    """A simulation worker that processes script execution requests."""

    def __init__(
        self,
        script_dir: str,
        completed_dir: str,
        failed_dir: str,
        polling_interval: float,
        simulation_app: Any,
        args_cli: Any,
        enable_http: bool = True,
        http_host: str = "0.0.0.0",
        http_port: int = 0,
        gpu_pool: Optional[str] = None,
        dex_server_port: Optional[int] = None,
        enable_interrupt_trace: bool = True,
        p2p_context: BaseContext | None = None,
    ):
        """
        Initialize the DexScaleSimWorker.

        Args:
            script_dir: Directory to monitor for script files
            completed_dir: Directory to move completed scripts
            failed_dir: Directory to move failed scripts
            polling_interval: Polling interval in seconds
            simulation_app: The Isaac Sim application instance
            args_cli: Command line arguments passed to AppLauncher
            enable_http: Whether to enable HTTP API server (default: True)
            http_host: Host for HTTP server (default: 0.0.0.0)
            http_port: Port for HTTP server (default: 0 for auto-assign)
            gpu_pool: GPU pool ID this worker belongs to (optional, for discovery/organization)
            dex_server_port: Port of DexScaleServer managing this worker (optional)
            enable_interrupt_trace: Enable sys.settrace for Ctrl+C (default: True, slight perf overhead)
            p2p_context: Optional CUDA-safe context forwarded to rollout copy helpers.
        """
        self.script_dir = Path(script_dir)
        self.completed_dir = Path(completed_dir)
        self.failed_dir = Path(failed_dir)
        self.polling_interval = polling_interval
        self.simulation_app = simulation_app
        self.args_cli = args_cli

        # Initialize script executor
        self.executor = ScriptExecutor(
            script_dir=self.script_dir,
            completed_dir=self.completed_dir,
            failed_dir=self.failed_dir,
            simulation_app=simulation_app,
            args_cli=args_cli,
            enable_interrupt_trace=enable_interrupt_trace,
            p2p_context=p2p_context,
        )

        # Worker control flags
        self.running = True
        self.shutdown_requested = False

        # Signal handling for double Ctrl+C
        self.ctrl_c_count = 0
        self.last_ctrl_c_time = 0.0

        # HTTP API server
        self.http_server = None
        self.enable_http = enable_http
        self.gpu_pool = gpu_pool
        self.dex_server_port = dex_server_port

        self.script_dir.mkdir(parents=True, exist_ok=True)
        self.completed_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Dex simulation worker initialized")
        print(f"[INFO] Monitoring script directory: {self.script_dir.absolute()}")
        print(f"[INFO] Completed scripts directory: {self.completed_dir.absolute()}")
        print(f"[INFO] Failed scripts directory: {self.failed_dir.absolute()}")
        print(f"[INFO] Polling interval: {self.polling_interval}s")
        if self.gpu_pool:
            print(f"[INFO] GPU pool: {self.gpu_pool}")

        # Initialize registry
        self.registry = DexScaleSimWorkerRegistry()

        # Start HTTP server if enabled (it handles registration)
        if self.enable_http:
            try:
                from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP
                self.http_server = DexScaleSimWorkerHTTP(self, host=http_host, port=http_port, gpu_pool=gpu_pool, dex_server_port=dex_server_port)
                self.http_server.start()
            except Exception as e:
                print(f"[WARNING] HTTP server failed: {e}, falling back to filesystem-only")
                self._register_worker()
        else:
            self._register_worker()

    def _register_worker(self):
        """Register worker in filesystem registry."""
        gpu_id = self.gpu_pool.split(':')[1] if self.gpu_pool and ':' in self.gpu_pool else self.gpu_pool

        self.registry.register_server({
            'pid': os.getpid(),
            'hostname': socket.gethostname(),
            'port': None,
            'gpu_pool': gpu_id,
            'dex_server_port': self.dex_server_port,
            'script_dir': str(self.script_dir.absolute()),
            'completed_dir': str(self.completed_dir.absolute()),
            'failed_dir': str(self.failed_dir.absolute()),
            'status': 'idle',
            **worker_role_info(self.args_cli),
        })
        print(f"[INFO] Worker PID: {os.getpid()}")

    def _unregister_worker(self):
        """Unregister worker from filesystem registry."""
        self.registry.unregister_server(os.getpid())

    def setup_signal_handlers(self):
        """
        Set up signal handlers for graceful shutdown.

        Implements double Ctrl+C behavior:
        - First Ctrl+C: Stops the currently executing script
        - Second Ctrl+C (within 2 seconds): Stops the entire worker
        - SIGTERM: Always stops the worker immediately
        """
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """
        Handle interrupt signals with double Ctrl+C protection.

        Args:
            signum: Signal number
            frame: Current stack frame
        """
        current_time = time.time()

        if signum == signal.SIGINT:
            # Check if this is within 2 seconds of last Ctrl+C
            if current_time - self.last_ctrl_c_time < 2.0:
                self.ctrl_c_count += 1
            else:
                self.ctrl_c_count = 1

            self.last_ctrl_c_time = current_time

            if self.ctrl_c_count == 1:
                # First Ctrl+C: Stop current script only
                print("\n[INFO] Ctrl+C detected - stopping current script")
                print("[INFO] Press Ctrl+C again within 2 seconds to stop worker")
                if self.executor.currently_executing:
                    # Set flag instead of raising exception
                    self.executor.request_interrupt()
                else:
                    print("[INFO] No script currently executing")
            else:
                # Second Ctrl+C: Stop entire worker
                print("\n[INFO] Second Ctrl+C detected - stopping worker")
                self.shutdown_requested = True
                self.stop()
        elif signum == signal.SIGTERM:
            # SIGTERM always stops the worker
            print("\n[INFO] Received SIGTERM - stopping worker")
            self.shutdown_requested = True
            self.stop()

    def set_interactive_scene(self, scene):
        """
        Set the shared InteractiveScene for all scripts to use.

        Args:
            scene: InteractiveScene instance to share across scripts
        """
        self.executor.set_interactive_scene(scene)

    def get_interactive_scene(self):
        """
        Get the shared InteractiveScene.

        Returns:
            The shared InteractiveScene instance, or None if not set
        """
        return self.executor.get_interactive_scene()

    def run(self):
        """Main worker loop.

        Raises:
            RuntimeError: The Isaac Lab imports at module scope failed. By this
                point Kit is up, so they should have resolved; reporting it here
                names the import that moved instead of letting an unbound name
                surface later as a NameError at an unrelated line.
        """
        if _ISAAC_IMPORT_ERROR is not None:
            raise RuntimeError(
                f"Isaac Lab imports unavailable after the app launched: "
                f"{_ISAAC_IMPORT_ERROR}. The worker cannot run scripts without "
                f"them. This usually means an import path moved between Isaac "
                f"Lab versions."
            ) from _ISAAC_IMPORT_ERROR

        print("[INFO] Starting dex simulation worker...")
        print("[INFO] Waiting for scripts to execute...")

        last_check_time = 0
        last_heartbeat_time = 0

        while self.running:
            # Check for shutdown request
            if self.shutdown_requested:
                print("[INFO] Shutdown requested, stopping worker...")
                break

            current_time = time.time()

            # Update heartbeat every 10 seconds (for non-HTTP workers)
            if not self.enable_http and current_time - last_heartbeat_time >= 10.0:
                self.registry.update_heartbeat(os.getpid())
                last_heartbeat_time = current_time

            # HTTP publication wakes the next frame; filesystem submissions
            # retain periodic discovery. Clear before scanning so a concurrent
            # publication still requests another scan.
            if (self.executor.scripts_changed.is_set()
                    or current_time - last_check_time >= self.polling_interval):
                self.executor.scripts_changed.clear()
                self.executor.scan_for_scripts()
                last_check_time = current_time

            # Process queued scripts
            if not self.executor.script_queue.empty():
                try:
                    request = self.executor.script_queue.get_nowait()
                    request.status = "executing"

                    succeeded = self.executor.execute_script(request, shutdown_check_fn=lambda: self.shutdown_requested)
                    # The executor completes failure cleanup before publishing
                    # idle; cancelled requests must not touch the retained stage.

                    # The next request decides whether this stage is reused.
                    print("[INFO] Waiting for next script..."
                          + (" (stage and timeline preserved)" if succeeded else ""))

                except KeyboardInterrupt as e:
                    # Check if this is a script-only interrupt or worker shutdown
                    error_msg = str(e)
                    if "Script interrupted by user" in error_msg or self.executor.interrupt_requested:
                        # First Ctrl+C - just stop the script, continue worker
                        print("\n[INFO] Script interrupted, worker continuing...")
                        # Reset interrupt flag
                        self.executor.reset_interrupt()
                        # Don't re-raise, let worker continue
                        self.executor.release_simulation()
                    else:
                        # Worker shutdown requested
                        print("\n[INFO] Worker shutdown interrupt")
                        raise
                except queue_module.Empty:
                    pass
                except Exception as e:
                    print(f"[ERROR] Failed to process script: {e}")
                    traceback.print_exc()
                    self.executor.release_simulation()

            self.simulation_app.update()
            # Pace idle Kit updates; HTTP publication wakes this wait immediately.
            if (self.running and not self.shutdown_requested
                    and not self.executor.has_queued_scripts()):
                until_scan = max(0.0, self.polling_interval - (time.time() - last_check_time))
                self.executor.scripts_changed.wait(timeout=min(0.1, until_scan))

        # Successful scripts leave the context alive until the next request or exit.
        try:
            self.executor.release_simulation()
        except Exception as e:
            print(f"[WARNING] sim teardown failed: {e!r}")

        print("[INFO] Simulation worker stopped")

    def stop(self):
        """Stop the worker."""
        self.running = False

        # Unregister from filesystem
        self._unregister_worker()

        # Stop HTTP server if running
        if self.http_server:
            try:
                self.http_server.stop()
            except Exception as e:
                print(f"[WARNING] Error stopping HTTP server: {e}")
