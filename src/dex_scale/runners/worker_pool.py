#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Start a DexScaleServer and manage its DexScaleSimWorker pool across GPUs.

Backs ``dex_scale serve``: spawns one Isaac Sim worker per configured slot,
health-checks them, respawns on failure, and serves the DexScaleServer HTTP API
that ``dex_scale launch`` / ``status`` / ``pool`` talk to. Run it under the
Isaac Sim Python interpreter, since the workers inherit it.

Usage:
    # Start pool with 2 workers on GPU 0 and 1 worker on GPU 1
    dex_scale serve --gpus 0:2 1:1 --http_port 9000

    # Start without HTTP API (HTTP is enabled by default)
    dex_scale serve --gpus 0:2 --disable_http

    # Start with cameras enabled for vision tasks
    dex_scale serve --gpus 0:2 --enable_cameras

    # Per-worker visualizer (unspecified = headless)
    dex_scale serve --gpus 0:1 1:1 --viz 0:0:newton_gl 1:0:kit
"""

import argparse
import signal
import sys
import time



def parse_gpu_config(gpu_specs):
    """
    Parse GPU configuration from command line.
    
    Args:
        gpu_specs: List of strings like "0:2" (GPU 0, 2 workers)
    
    Returns:
        Dict mapping GPU ID to worker count
    """
    gpu_config = {}
    for spec in gpu_specs:
        try:
            gpu_id, worker_count = spec.split(':')
            gpu_config[int(gpu_id)] = int(worker_count)
        except ValueError:
            print(f"Error: Invalid GPU spec '{spec}'. Expected format: GPU_ID:WORKER_COUNT")
            sys.exit(1)
    return gpu_config


def configured_slots(gpu_config: dict[int, int]) -> set[str]:
    """The ``gpu:worker_index`` slots ``--gpus`` spawns."""
    return {f"{gpu}:{index}" for gpu, count in gpu_config.items() for index in range(count)}


def check_worker_slots(flag: str, by_worker: dict[str, str], gpu_config: dict[int, int]) -> None:
    """Reject per-slot entries naming a worker the pool never spawns; they would apply to nobody.

    Raises:
        ValueError: An entry's slot is outside ``--gpus``.
    """
    unknown = set(by_worker) - configured_slots(gpu_config)
    if unknown:
        raise ValueError(f"{flag} references unconfigured worker slots: {sorted(unknown)}")


def validate_startup_options(argv: list[str]) -> None:
    """Reject experiment selections on the server's startup command."""
    for index, token in enumerate(argv):
        option, separator, _ = token.partition("=")
        if option in {"--physics", "--camera_renderer"}:
            raise ValueError(
                f"{option} selects an experiment preset; use dex_scale launch instead of serve.")
        if option == "--enable_cameras" and (
            separator or (index + 1 < len(argv) and not argv[index + 1].startswith("-"))
        ):
            raise ValueError(
                "serve --enable_cameras is a boolean startup capability; "
                "select the renderer with dex_scale launch --enable_cameras NAME.")


EPILOG = """
Examples:
  # Start 2 workers on GPU 0, 1 worker on GPU 1
  %(prog)s --gpus 0:2 1:1
  
  # Start with HTTP API on custom port (HTTP enabled by default)
  %(prog)s --gpus 0:2 --http_port 9000
  
  # Auto-respawn disabled for GPU 1
  %(prog)s --gpus 0:2 1:1 --no_respawn 1
  
  # Start without HTTP API
  %(prog)s --gpus 0:2 --disable_http --disable_worker_http
  
  # Start with cameras enabled (for vision tasks)
  %(prog)s --gpus 0:2 --enable_cameras

  # Per-worker visualizer (unspecified = headless)
  %(prog)s --gpus 0:1 1:1 --viz 0:0:newton_gl 1:0:kit
"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the ``serve`` flags on ``parser`` (shared with ``python -m``)."""
    parser.add_argument("--cold_learners", action="store_true",
                        help="Disable warm Torch imports and launch learners in fresh interpreters.")
    parser.add_argument(
        '--gpus',
        nargs='+',
        required=True,
        metavar='GPU_ID:COUNT',
        help='GPU configuration (e.g., 0:2 means 2 workers on GPU 0)'
    )
    parser.add_argument(
        '--viz',
        nargs='*',
        default=None,
        metavar='GPU:IDX:VALUE',
        help='Per-worker Isaac Lab visualizer, forwarded to AppLauncher '
             '(e.g. "0:0:newton_gl 1:0:kit"). Unspecified workers run headless. '
             'Values: kit, newton_gl, newton_rtx, rerun, viser.'
    )
    parser.add_argument(
        '--recorder',
        nargs='*',
        default=None,
        metavar='GPU:IDX[:VIZ]',
        help='Worker slot(s) spawned in the recorder role: excluded from collection, started '
             'with the given visualizer (default rerun) for live viewing, and used by '
             'EvaluationConfig.recorder to record clips (e.g. "0:1" or "0:1:kit").'
    )
    parser.add_argument(
        '--disable_http',
        action='store_true',
        help='Disable HTTP API for DexScaleServer pool management (default: enabled)'
    )
    parser.add_argument(
        '--disable_worker_http',
        action='store_true',
        help='Disable HTTP API on individual workers for status/control (default: enabled)'
    )
    parser.add_argument(
        '--http_port',
        type=int,
        default=9000,
        help='Port for HTTP API (default: 9000)'
    )
    parser.add_argument(
        '--no_respawn',
        nargs='+',
        type=int,
        metavar='GPU_ID',
        help='Disable auto-respawn for specific GPUs'
    )
    parser.add_argument(
        '--monitor_interval',
        type=float,
        default=5.0,
        help='Health check interval in seconds (default: 5.0)'
    )
    parser.add_argument(
        '--spawn_delay',
        type=float,
        default=2.0,
        help='Delay between spawning workers in seconds (default: 2.0, reduces startup load)'
    )
    parser.add_argument(
        '--enable_cameras',
        action='store_true',
        help='Enable Kit camera support on every worker. Choose the task renderer '
             'with dex_scale launch --enable_cameras NAME.'
    )
    parser.add_argument(
        '--enable_interrupt_trace',
        action='store_true',
        help='Enable interrupt trace for debugging (default: disabled for better performance)'
    )
    parser.add_argument(
        '--enable_profiling',
        action='store_true',
        help='Enable nsys profiling for specified worker'
    )
    parser.add_argument(
        '--profile_worker',
        type=str,
        metavar='GPU:WORKER_IDX',
        help='Worker to profile in format "gpu:worker_index" (e.g., "0:0")'
    )
    parser.add_argument(
        '--profile_delay',
        type=int,
        default=30,
        help='Seconds to wait before nsys starts capturing (default: 30). '
             'Bump to ~300 for Isaac Sim workloads so capture lands in steady-state.'
    )
    parser.add_argument(
        '--profile_duration',
        type=int,
        default=30,
        help='Seconds of nsys capture window (default: 30).'
    )
    parser.add_argument(
        '--cpu_threads_per_worker',
        type=int,
        default=None,
        metavar='N',
        help='Per-worker CPU-thread cap (carb taskScheduler + Hydra + BLAS). '
             'Default: auto = cpu_count() // total_workers when >1 worker is '
             'configured. Pass 0 to disable the cap.',
    )
    


def run(args: argparse.Namespace) -> int:
    """Start the server + pool from parsed ``serve`` args; returns the exit code."""
    from dex_scale.server import DexScaleServer
    from dex_scale.server.worker_pool_manager import parse_per_worker_map, parse_recorder_slots

    # Parse GPU configuration
    gpu_config = parse_gpu_config(args.gpus)
    no_respawn_gpus = set(args.no_respawn) if args.no_respawn else set()

    # Resolve requests before creating the server or spawning workers.
    try:
        viz_by_worker = parse_per_worker_map(args.viz or [])
        check_worker_slots("--viz", viz_by_worker, gpu_config)
        recorder_by_worker = parse_recorder_slots(args.recorder or [])
        check_worker_slots("--recorder", recorder_by_worker, gpu_config)
        overlap = sorted(set(viz_by_worker) & set(recorder_by_worker))
        if overlap:
            raise ValueError(f"slots {overlap} are given both --viz and --recorder; the recorder owns its visualizer")
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("="*60)
    print("DEXWORKER POOL MANAGER")
    print("="*60)
    print(f"Configuration:")
    for gpu_id, count in sorted(gpu_config.items()):
        respawn = "disabled" if gpu_id in no_respawn_gpus else "enabled"
        print(f"  GPU {gpu_id}: {count} workers (auto-respawn: {respawn})")
    print(f"Viz: {viz_by_worker or 'headless (all)'}")
    print(f"Recorder slots: {recorder_by_worker or 'none'}")
    print(f"Kit cameras: {'enabled' if args.enable_cameras else 'disabled'}")
    print(f"DexScaleServer HTTP: {'enabled' if not args.disable_http else 'disabled'}")
    print(f"Worker HTTP: {'enabled' if not args.disable_worker_http else 'disabled'}")
    if not args.disable_http:
        print(f"HTTP Port: {args.http_port}")
    if args.enable_profiling:
        print(f"Profiling: ENABLED for worker {args.profile_worker} "
              f"(delay={args.profile_delay}s, duration={args.profile_duration}s)")
    print("="*60)
    print()
    
    dex_server = DexScaleServer(
        viz=viz_by_worker,
        enable_cameras=args.enable_cameras,
        recorder=recorder_by_worker,
        enable_http=not args.disable_http,  # HTTP API enabled by default
        http_port=args.http_port,
        warm_learners=not args.cold_learners,
        restart_command=[sys.executable, *sys.orig_argv[1:]],
        enable_worker_http=not args.disable_worker_http,  # HTTP on workers enabled by default
        monitor_interval=args.monitor_interval,
        spawn_delay=args.spawn_delay,
        enable_interrupt_trace=args.enable_interrupt_trace,
        enable_profiling=args.enable_profiling,
        profile_worker=args.profile_worker,
        profile_delay=args.profile_delay,
        profile_duration=args.profile_duration,
        cpu_threads_per_worker=args.cpu_threads_per_worker,
    )
    # Configure GPU pools
    for gpu_id, worker_count in gpu_config.items():
        auto_respawn = gpu_id not in no_respawn_gpus
        dex_server.configure_gpu_pool(gpu_id, worker_count, auto_respawn)
    
    # Two-stage signal handler with re-entry guards.
    #
    # Python's signal delivery is asynchronous — a second Ctrl+C can
    # re-enter ``signal_handler`` while the first invocation is still
    # blocked inside ``stop_all_scripts`` (which waits for the
    # orchestrator to finish its graceful shutdown). The CURRENT-state
    # check ``_any_scripts_running()`` is racy in that window: if the
    # orchestrator process has just exited (``poll() != None``) at the
    # instant of re-entry, the re-entry sees "no scripts running" and
    # falls through to stage 2 — tearing down the worker pool the user
    # explicitly wanted to keep alive.
    #
    # Fix: latch ``stopping_scripts`` on entry to stage 1, BEFORE the
    # slow ``stop_all_scripts`` call. Any signal arriving while the
    # latch is held is absorbed silently by the guard at the top. The
    # latch is released in ``finally`` so the NEXT job submitted to the
    # same dex_server session gets its own fresh first-Ctrl+C grace.
    shutdown_state = {'stopping_scripts': False, 'shutting_down': False}

    def _any_scripts_running() -> bool:
        for proc in dex_server.standalone_processes.values():
            if proc.poll() is None:
                return True
        return False

    def signal_handler(signum, frame):
        # Re-entry guard for stage 2 (worker-pool teardown in progress).
        if shutdown_state['shutting_down']:
            print("\n[Info] Shutdown in progress, please wait...")
            return

        # Re-entry guard for stage 1 (script-stop in progress). Without
        # this, a second Ctrl+C arriving while stop_all_scripts is
        # mid-flight could observe the orchestrator as already-exited
        # and incorrectly escalate to stage 2.
        if shutdown_state['stopping_scripts']:
            print("\n[Info] Already stopping scripts, please wait...")
            return

        if _any_scripts_running():
            # Latch BEFORE the slow call so re-entries see the latch.
            shutdown_state['stopping_scripts'] = True
            print("\n[Info] Stopping scripts... (Press Ctrl+C with no script running to shutdown workers)")
            try:
                dex_server.stop_all_scripts()
            finally:
                # Release so the next job in this session gets its own
                # first-Ctrl+C grace.
                shutdown_state['stopping_scripts'] = False
            return

        # No script running: shut down the whole server.
        shutdown_state['shutting_down'] = True
        print("\n[Info] No script running — shutting down worker pool...")
        print("[Info] This may take up to 10 seconds...")
        dex_server.stop_worker_pool()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Start worker pool
    dex_server.start_worker_pool()
    if dex_server.http_server is not None:
        dex_server.http_server.restart.ready = True

    print("[Info] Worker pool started. Press Ctrl+C to stop.")
    print()
    
    # Main loop - print status periodically. POST /pool/stop (e.g. `launch
    # --shutdown_on_exit`) only sets shutdown_requested; the teardown runs
    # HERE, on the main thread — the same mechanism as Ctrl+C — so the
    # process can never exit mid-teardown and orphan its workers.
    try:
        last_status = time.monotonic()
        while not dex_server.shutdown_requested.wait(timeout=2.0):
            if time.monotonic() - last_status >= 30:
                dex_server.print_worker_pool_status()
                last_status = time.monotonic()
        print("\n[Info] Pool stop requested — shutting down worker pool...")
        shutdown_state['shutting_down'] = True
        if dex_server.http_server is not None and dex_server.http_server.restart.pending is not None:
            dex_server.http_server.restart.replace()
        dex_server.stop_worker_pool()
        return 0
    except KeyboardInterrupt:
        print("\n[Info] Shutting down...")
        dex_server.stop_worker_pool()
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Start a DexScaleServer and manage its DexScaleSimWorker pool across GPUs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )
    add_arguments(parser)
    argv = sys.argv[1:] if argv is None else argv
    try:
        validate_startup_options(argv)
    except ValueError as error:
        parser.error(str(error))
    sys.exit(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
