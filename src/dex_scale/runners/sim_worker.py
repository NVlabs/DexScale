#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Executable script to run the DexScale simulation worker.

This script launches Isaac Sim and runs a queue-based script execution worker
that monitors a directory for Python scripts and executes them within the
Isaac Sim environment.

Usage:
    # Start with default PID-based directories (recommended for multiple workers)
    python -m dex_scale.runners.sim_worker --enable_http

    # Or specify custom directories
    python -m dex_scale.runners.sim_worker --script_dir my_queue

The worker will:
    1. Monitor the specified directory for .py files (default: script_queue_{PID})
    2. Execute them in order within the Isaac Sim environment
    3. Move completed scripts to script_completed_{PID}/
    4. Move failed scripts to script_failed_{PID}/

Default directories use PID to allow multiple workers to run simultaneously
without conflicts. You can override with custom paths if needed.

Control:
    - First Ctrl+C: Stops the currently executing script
    - Second Ctrl+C (within 2 seconds): Stops the worker
"""

import argparse
import multiprocessing as mp
import os

from dex_scale.utils.paths import project_root


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser without executing side effects."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Simulation worker for dynamic script execution.")
    parser.add_argument("--script_dir", type=str, default=None, help="Directory to monitor for script files (default: script_queue_{PID}).")
    parser.add_argument("--polling_interval", type=float, default=1.0, help="Seconds between queued-script discovery scans; does not control learner batch polling.")
    parser.add_argument("--completed_dir", type=str, default=None, help="Directory to move completed scripts (default: script_completed_{PID}).")
    parser.add_argument("--failed_dir", type=str, default=None, help="Directory to move failed scripts (default: script_failed_{PID}).")
    parser.add_argument("--enable_http", action="store_true", default=False, help="Enable HTTP API for discovery.")
    parser.add_argument("--http_host", type=str, default="0.0.0.0", help="HTTP host (default: 0.0.0.0).")
    parser.add_argument("--http_port", type=int, default=0, help="HTTP port (default: 0 for auto-assign).")
    parser.add_argument("--dex_scale_server_port", dest="dex_server_port", type=int, default=None, help="DexScaleServer port managing this worker (optional).")
    parser.add_argument("--enable_interrupt_trace", action="store_true", default=True, help="Enable sys.settrace for Ctrl+C (slight perf overhead, default: True).")
    parser.add_argument("--no_interrupt_trace", dest="enable_interrupt_trace", action="store_false", help="Disable interrupt trace for maximum performance.")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--enable_cameras", action="store_true",
                        help="Enable Kit camera support for incoming experiments.")
    parser.add_argument("--worker_role", choices=("collector", "recorder"), default="collector",
                        help="Pool role; recorder slots serve live viewing and clip recording, never collection.")
    return parser


def _ensure_default_dirs(args_cli: argparse.Namespace) -> None:
    """Populate default queue/completion directories if not provided."""
    base_root = project_root() / "logs" / "dex_workers"
    base_root.mkdir(parents=True, exist_ok=True)

    if args_cli.script_dir is None:
        args_cli.script_dir = str(base_root / f"script_queue_{os.getpid()}")
    if args_cli.completed_dir is None:
        args_cli.completed_dir = str(base_root / f"script_completed_{os.getpid()}")
    if args_cli.failed_dir is None:
        args_cli.failed_dir = str(base_root / f"script_failed_{os.getpid()}")


def main():
    """Main function to run the DexScale simulation worker."""

    from isaaclab.app import AppLauncher

    # This executable owns its process policy. The clean CPU server starts only
    # when a rollout first needs a foreign-device copy process.
    mp.set_forkserver_preload(["dex_scale.replay_buffers._p2p_forkserver"])
    p2p_context = mp.get_context("forkserver")
    parser = _build_arg_parser()
    args_cli = parser.parse_args()
    # Presets belong to each experiment, never to the persistent worker process.
    os.environ.pop("DEX_PHYSICS", None)
    os.environ.pop("DEX_CAMERA_RENDERER", None)
    _ensure_default_dirs(args_cli)

    gpu_pool = args_cli.device if args_cli.device else None

    if args_cli.worker_role == "recorder":
        # The recorder hosts rerun for its whole life; see utils.rerun_lifecycle.
        from dex_scale.utils.rerun_lifecycle import install_persistent_rerun_servers
        install_persistent_rerun_servers()

    app_launcher = AppLauncher(args_cli)
    if args_cli.worker_role == "recorder":
        from dex_scale.utils.rerun_lifecycle import disable_live_plots

        disable_live_plots()
    simulation_app = app_launcher.app
    # Import DexScaleSimWorker only after Isaac Sim is initialized by AppLauncher
    from dex_scale.sim_worker.worker import DexScaleSimWorker

    # Create and start the simulation worker
    worker = DexScaleSimWorker(
        script_dir=args_cli.script_dir,
        completed_dir=args_cli.completed_dir,
        failed_dir=args_cli.failed_dir,
        polling_interval=args_cli.polling_interval,
        simulation_app=simulation_app,
        args_cli=args_cli,
        enable_http=args_cli.enable_http,
        http_host=args_cli.http_host,
        http_port=args_cli.http_port,
        gpu_pool=gpu_pool,  # Extracted from --device argument
        dex_server_port=args_cli.dex_server_port,  # DexScaleServer port if managed
        enable_interrupt_trace=args_cli.enable_interrupt_trace,
        p2p_context=p2p_context,
    )

    # Set up signal handlers for graceful shutdown
    worker.setup_signal_handlers()

    print(f"[INFO] Worker PID: {os.getpid()}")
    print(f"[INFO] Control: First Ctrl+C stops script, second Ctrl+C stops worker")

    try:
        worker.run()
    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt received")
        worker.stop()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
