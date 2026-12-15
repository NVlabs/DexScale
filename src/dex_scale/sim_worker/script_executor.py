"""
Script Executor for DexScaleSimWorker.

Handles:
- Script queueing and scanning
- Module reloading for hot-reloading
- Script execution in Isaac Sim environment
- Interrupt handling
"""

import ast
import ctypes
import gc
import importlib
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, Dict, Optional, Set
from uuid import uuid4

from dex_scale.cluster.config import DepsConfig
from dex_scale.utils.collector_deps import DEPS_MARKER, update_collector_deps
from dex_scale.utils.script_utils import publish_script


def _drop_worker_refs_to_script(script_globals: dict) -> None:
    """Drop worker-held refs to a finished script's env / rollout / buffers.

    ``script_globals.clear()`` leaves env reachable via the exception
    traceback chain (each frame's ``f_locals`` pins env / rollout) and via
    env↔scene↔asset cycles. Clear frames on every reachable traceback,
    then loop ``gc.collect()`` until cycles are broken.
    """

    script_globals.clear()

    cur = sys.exc_info()[1]
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
        cur = cur.__context__ or cur.__cause__

    for _ in range(5):
        if gc.collect() == 0:
            break


def _install_quiet_unraisablehook() -> None:
    """Suppress noisy ``Exception ignored in: ...`` stderr from the async-injected
    empty ``KeyboardInterrupt``, but ONLY for that specific case.

    ``request_interrupt`` uses ``PyThreadState_SetAsyncExc(KeyboardInterrupt)``
    to break the main thread out of long C calls (e.g. mid-``env.step``). The
    KI can land inside CPython's own finalizers (``WeakKeyDictionary``'s
    ``remove`` is a common one). Python catches it there and routes the
    "exception ignored" message through ``sys.unraisablehook``.

    The original hook is preserved and called for every other unraisable
    exception, so we never hide a real bug — we only silence the very
    specific empty-``KeyboardInterrupt``-during-finalizer pattern that we
    deliberately introduce.

    Idempotent: safe to call multiple times; only installs once.
    """
    if getattr(_install_quiet_unraisablehook, "_installed", False):
        return
    original_hook = sys.unraisablehook

    def _hook(unraisable):
        # Only suppress: exc_type is KeyboardInterrupt AND exc_value has no
        # message (so we don't mask any real KI with diagnostic content).
        exc_type = unraisable.exc_type
        exc_value = unraisable.exc_value
        if exc_type is KeyboardInterrupt and (exc_value is None or not exc_value.args):
            return
        original_hook(unraisable)

    sys.unraisablehook = _hook
    _install_quiet_unraisablehook._installed = True


# Leading marker comments carry the /submit flags that must not reach the
# script's argparser; ``scan_for_scripts`` reads them back into ScriptRequest.
CREATE_NEW_STAGE_MARKER = "# __CREATE_NEW_STAGE__"
REUSE_SIM_MARKER = "# __REUSE_SIM__"


@dataclass
class ScriptRequest:
    """Class to represent a script execution request."""
    script_path: Path
    create_new_stage: bool = True
    reuse_sim: bool = False
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    setup_complete: bool = False
    simulation_decision: str | None = None
    reload_revisions: dict[str, str] = field(default_factory=dict)
    reload_modules: list[str] = field(default_factory=list)
    deps_config: dict[str, Any] | None = None
    dependency_revisions: dict[str, str] = field(default_factory=dict)
    execution_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    submission_generation: str | None = None
    file_identity: tuple[int, int] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        from dex_scale.utils.task_reload import validate_reload_modules
        validate_reload_modules(self.reload_modules)
        if self.deps_config is not None:
            DepsConfig.model_validate(self.deps_config)
            if not self.reload_modules:
                raise ValueError("deps_config requires explicit reload_modules")
        if type(self.create_new_stage) is not bool or type(self.reuse_sim) is not bool:
            raise ValueError("reuse_sim and create_new_stage must be booleans")
        if self.reuse_sim and self.create_new_stage:
            raise ValueError("reuse_sim=True requires create_new_stage=False: a reused context owns its stage")


def _clear_exception_frames(exc: BaseException) -> None:
    """Clear the frames of *exc* and every exception it chains to.

    An interrupt raised while an earlier one was being handled keeps that
    earlier exception in ``__context__``, and it is the earlier traceback that
    holds the deep call stack -- the frames whose locals own the rollout,
    its env and the camera buffers. Clearing only the outermost traceback
    leaves the whole graph resident.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        exc = exc.__context__ or exc.__cause__


class ScriptExecutor:
    """Manages script execution for DexScaleSimWorker."""

    def __init__(
        self,
        script_dir: Path,
        completed_dir: Path,
        failed_dir: Path,
        simulation_app: Any,
        args_cli: Any,
        enable_interrupt_trace: bool = True,
        p2p_context: BaseContext | None = None,
    ):
        """
        Initialize ScriptExecutor.

        Args:
            script_dir: Directory to monitor for script files
            completed_dir: Directory to move completed scripts
            failed_dir: Directory to move failed scripts
            simulation_app: The Isaac Sim application instance
            args_cli: Command line arguments passed to AppLauncher
            enable_interrupt_trace: Enable sys.settrace for Ctrl+C (slight perf overhead)
            p2p_context: Optional CUDA-safe context for the script's rollout helpers.
        """
        self.script_dir = script_dir
        self.completed_dir = completed_dir
        self.failed_dir = failed_dir
        self.simulation_app = simulation_app
        self.args_cli = args_cli
        self.p2p_context = p2p_context
        self.enable_interrupt_trace = enable_interrupt_trace

        self.script_queue = queue.Queue()
        self.scripts_changed = threading.Event()
        self.queued_scripts: Set[str] = set()
        self.currently_executing: Optional[Path] = None
        # The running script reads its own request (reuse_sim) through the
        # ``dex_scale_sim_worker`` script global; nothing else exposes it.
        self.current_request: Optional[ScriptRequest] = None

        # Interrupt flags
        self.interrupt_requested = False
        self._interrupt_lock = threading.RLock()
        self._pending_submissions = 0
        self._submission_generation = uuid4().hex
        self._fenced_execution_id: str | None = None
        self._interrupt_sent = False
        self._cleanup_started = False

        # Shared resources for scripts
        self.scene = None  # Shared InteractiveScene

        # Hot-reload include list — modules whose name starts with any of
        # these prefixes get importlib.reload()'d before every script.
        # Defaults to this repo's package; extend at
        # runtime via the dex_worker ``/reload_prefixes/add`` HTTP endpoint
        # (typically fanned out from the dex_server's
        # ``/workers/add_reload_prefix``). Set semantics — duplicates
        # are silently ignored.
        self.reload_prefixes: Set[str] = {'dex_scale'}
        self.task_reload_failed = False
        # Pin the build this worker booted with before the checkout can move on under it.
        from dex_scale.learners import registry as learners
        from dex_scale.rollouts import registry as rollouts
        from dex_scale.utils.build_info import loaded_builds

        # Pin implementations before fingerprinting the worker's loaded builds.
        learners.load_builtins()
        rollouts.load_builtins()
        loaded_builds()


    def set_interactive_scene(self, scene):
        """
        Set the shared InteractiveScene for all scripts to use.

        Args:
            scene: InteractiveScene instance to share across scripts
        """
        self.scene = scene

    def get_interactive_scene(self):
        """
        Get the shared InteractiveScene.

        Returns:
            The shared InteractiveScene instance, or None if not set
        """
        return self.scene

    def request_interrupt(self, *, script_name: str | None = None, execution_id: str | None = None) -> bool:
        """Request interruption of the currently executing script.

        Sets ``interrupt_requested`` AND async-injects a ``KeyboardInterrupt``
        into the main thread (``PyThreadState_SetAsyncExc``). The async inject
        is needed because the script may be stuck mid-``env.step()`` or in a
        long buffer wait — a flag-only signal wouldn't be observed until the
        outer loop next reaches a Python-level check.

        The KI can fire at any bytecode, including inside CPython internals
        (``WeakKeyDictionary``'s finalizer is a known landing spot). Those
        "Exception ignored in: ..." stderr messages are suppressed via the
        ``sys.unraisablehook`` installed by :func:`_install_quiet_unraisablehook`.
        One request injects at most once. Once the runner begins cleanup,
        repeated /kill requests cannot interrupt its IPC or environment release.
        A supplied script name fences requests from an earlier submission.
        An execution ID also fences subsequent submissions of the same filename.
        """

        with self._interrupt_lock:
            if self.currently_executing is None or self._cleanup_started or self._interrupt_sent:
                return False
            if script_name is not None and self.currently_executing.name != script_name:
                return False
            if execution_id is not None and (
                self.current_request is None or self.current_request.execution_id != execution_id
            ):
                return False
            self.interrupt_requested = True
            self._interrupt_sent = True
            _install_quiet_unraisablehook()
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(threading.main_thread().ident),
                ctypes.py_object(KeyboardInterrupt),
            )
            return True

    def begin_cleanup(self) -> None:
        """Shield the running script's teardown from subsequent API interrupts.

        Called by the main-thread runner before releasing IPC and environment
        objects. The short lock serializes this boundary with HTTP injection;
        teardown itself runs without the lock. The next request resets it.
        """
        with self._interrupt_lock:
            self._cleanup_started = True
            self.interrupt_requested = False
            if self.enable_interrupt_trace:
                sys.settrace(None)

    def reset_interrupt(self):
        """Reset interrupt flag."""
        with self._interrupt_lock:
            self.interrupt_requested = False

    def scan_for_scripts(self):
        """Scan the script directory for new Python scripts."""
        with self._interrupt_lock:
            self._scan_for_scripts()

    def _scan_for_scripts(self):
        """Discover requests while the caller holds the interrupt lock."""
        try:
            # Find all .py files in the script directory
            script_files = sorted(
                self.script_dir.glob("*.py"),
                key=lambda p: p.stat().st_mtime
            )

            for script_file in script_files:
                # Skip if already queued or currently executing
                script_path_str = str(script_file.absolute())
                if (script_path_str in self.queued_scripts or
                    script_file == self.currently_executing):
                    continue

                # Read the leading marker comments, in any order.
                create_new_stage = False
                reuse_sim = False
                reload_modules = []
                deps_config = None
                from dex_scale.utils.task_reload import RELOAD_MARKER
                try:
                    with open(script_file, 'r', encoding='utf-8') as f:
                        for _ in range(4):
                            line = f.readline().strip()
                            if line.startswith(RELOAD_MARKER):
                                reload_modules = json.loads(line[len(RELOAD_MARKER):])
                            elif line.startswith(DEPS_MARKER):
                                deps_config = json.loads(line[len(DEPS_MARKER):])
                            elif line == CREATE_NEW_STAGE_MARKER:
                                create_new_stage = True
                            elif line == REUSE_SIM_MARKER:
                                reuse_sim = True
                            else:
                                break
                except Exception as e:
                    self.failed_dir.mkdir(parents=True, exist_ok=True)
                    (self.failed_dir / f"{script_file.stem}.error").write_text(str(e))
                    self._move_script(script_file, self.failed_dir)
                    print(f"[ScriptExecutor] Rejected script {script_file.name}: {e}")
                    continue

                # Add to queue
                try:
                    request = ScriptRequest(script_file, create_new_stage=create_new_stage, reuse_sim=reuse_sim, reload_modules=reload_modules, deps_config=deps_config,
                                            submission_generation=self._submission_generation)
                except ValueError as e:
                    self.failed_dir.mkdir(parents=True, exist_ok=True)
                    (self.failed_dir / f"{script_file.stem}.error").write_text(str(e))
                    self._move_script(script_file, self.failed_dir)
                    print(f"[ScriptExecutor] Rejected script {script_file.name}: {e}")
                    continue
                self.queued_scripts.add(script_path_str)
                self.script_queue.put(request)

                stage_msg = " (starts with a new stage)" if create_new_stage else ""
                reuse_msg = " (requests simulation reuse)" if reuse_sim else ""
                print(f"[ScriptExecutor] Queued script: {script_file.name}{stage_msg}{reuse_msg}")

        except Exception as e:
            print(f"[ScriptExecutor] Error scanning for scripts: {e}")

    def reload_modules(self):
        """
        Reload all user modules to pick up code changes.
        This enables hot-reloading during development.

        The include list is ``self.reload_prefixes`` — extendable at
        runtime via the dex_worker HTTP API (see
        ``/reload_prefixes/add``). Learner and rollout registry modules are excluded
        regardless because re-running their decorators double-registers.
        """
        # Clear Python's bytecode cache
        if hasattr(importlib, 'invalidate_caches'):
            importlib.invalidate_caches()

        # Modules to exclude from reload (core infrastructure with
        # decorators/registries). These modules own dicts populated by
        # decorators in *other* modules. If we reload the registry
        # module after its consumer-side decorators have already run,
        # the registry resets to ``{}`` and lookups fail at runtime
        # (e.g. "Unknown algorithm 'ppo'. Registered: []").
        exclude_patterns = (
            'dex_scale.learners',       # registered classes outlive scripts
            'dex_scale.rollouts',
            'dex_scale._registry',
            'dex_scale.sim_worker',  # live executor and request identities
            'dex_scale.utils.build_info',  # fingerprint of the loaded code
            'dex_rl.algos.registry',    # algorithm registry (@register_algorithm)
            'dex_scale.utils.live_owners',  # live IPC owner registry: must outlive scripts
            # Registered learners, rollouts and third-party hooks retain these class objects.
            # Reloading their owners breaks exception catches and subclass checks;
            # contract changes require restarting the persistent worker.
            'dex_scale.replay_buffers.shared_metadata',  # StorageShutdown / MetadataLockTimeout
            'dex_scale.lifecycle.learner_session',       # ExperimentStopped / LearnerStopRequested
            'dex_scale.lifecycle.hook',                  # Hook / HookSpec / Phase
        )

        # Get all user modules currently loaded — match against the
        # mutable include list so packages added at runtime via the
        # HTTP endpoint are picked up.
        user_prefixes = tuple(self.reload_prefixes)
        user_modules = [
            (name, module) for name, module in sys.modules.items()
            if any(name.startswith(prefix) for prefix in user_prefixes)
            and module is not None
            and (self.current_request is None or name not in self.current_request.reload_modules)
            and not any(name.startswith(pattern) for pattern in exclude_patterns)
        ]

        # Reload modules from bottom to top (deepest/leaf modules first)
        user_modules.sort(key=lambda x: x[0].count('.'), reverse=True)

        # Suppress .pyc writes for the duration of the reload pass. Some
        # deps (notably IsaacLab when installed from a container build)
        # ship __pycache__ directories owned by a different user, so
        # importlib.reload() blows up with PermissionError trying to
        # write fresh bytecode. The in-memory module still updates
        # correctly without a .pyc on disk.
        prev_dont_write = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            for module_name, module in user_modules:
                try:
                    # Force recompilation by dropping any writable .pyc.
                    # If the .pyc is owned by another user, skip silently
                    # — reload() will still re-exec the source.
                    module_cached = getattr(module, '__cached__', None)
                    if module_cached and os.path.exists(module_cached):
                        try:
                            os.remove(module_cached)
                        except PermissionError:
                            pass

                    importlib.reload(module)
                except Exception as e:
                    print(f"[ScriptExecutor] Warning: Failed to reload {module_name}: {e}")
        finally:
            sys.dont_write_bytecode = prev_dont_write

    @staticmethod
    def _dump_leak_inventory(label: str) -> None:
        """Per-device live-tensor inventory + by-owner + referrer chains.

        Opt-in via ``DEX_SCALE_DEBUG=1``. Called after every script
        completion or interrupt for leak diagnosis. Silent on import or
        runtime errors so a broken diagnostic never breaks the worker.
        """
        try:
            from dex_scale.utils.debug import is_debug_enabled
            if not is_debug_enabled():
                return
            import torch

            from dex_scale.utils.memory import (
                print_cuda_allocator_breakdown,
                print_live_tensor_inventory,
                print_tensor_referrers,
                print_tensors_by_owner,
                print_warp_array_inventory,
            )
            print_live_tensor_inventory(label=label, top_n=100, min_mb=0.0)
            if not torch.cuda.is_available():
                return
            print_cuda_allocator_breakdown()
            print_warp_array_inventory()
            for i in range(torch.cuda.device_count()):
                dev = f"cuda:{i}"
                print_tensors_by_owner(device=dev)
                print_tensor_referrers(device=dev, min_mb=0.1, chain_depth=2)
        except Exception as e:
            print(f"[ScriptExecutor] Warning: tensor inventory dump failed: {e}")

    def execute_script(self, request: ScriptRequest, shutdown_check_fn=None) -> bool:
        """
        Execute a Python script in the current Isaac Lab environment.

        Args:
            request: ScriptRequest to execute
            shutdown_check_fn: Optional callback to check if shutdown is requested

        Returns:
            True if script executed successfully, False otherwise
        """
        script_path_str = str(request.script_path.absolute())

        # Import torch to ensure it's available
        import gymnasium as gym
        import torch
        original_argv = sys.argv[:]

        try:
            # Publish execution only inside its cleanup handler: a stop can
            # interrupt immediately after this handoff releases the lock.
            with self._interrupt_lock:
                if (request.submission_generation is not None
                        and request.submission_generation != self._submission_generation):
                    request.status = "cancelled"
                    request.end_time = time.time()
                    return False
                request.start_time = time.time()
                request.status = "running"
                self.currently_executing = request.script_path
                self.current_request = request
                source_stat = request.script_path.stat()
                request.file_identity = (source_stat.st_dev, source_stat.st_ino)
                self.interrupt_requested = False
                self._interrupt_sent = False
                self._cleanup_started = False
            print(f"[ScriptExecutor] Executing script: {request.script_path.name}")
            if self.task_reload_failed:
                raise RuntimeError("A previous task reload failed; restart this worker before another job")
            # Explicit reload errors must never fall through to script execution.
            deps = None if request.deps_config is None else DepsConfig.model_validate(request.deps_config)
            with update_collector_deps(deps, request.reload_modules) as dependency_revisions:
                request.dependency_revisions = dependency_revisions
                self.reload_modules()
                if request.reload_modules:
                    self.task_reload_failed = True
                    from dex_scale.utils.task_reload import reload_task_modules
                    revisions = reload_task_modules(request.reload_modules)
                    request.reload_revisions = revisions
                    self.task_reload_failed = False
                    print(f"[ScriptExecutor] Reloaded task modules: {revisions}")
            self.prepare_simulation(
                reuse_sim=request.reuse_sim, create_new_stage=request.create_new_stage)

            # Read the script content
            with open(request.script_path, 'r', encoding='utf-8') as f:
                script_content = f.read()

            # Create helper function for checking interrupts
            def check_interrupt():
                """Function that scripts can call to check if they should stop."""
                if self._cleanup_started:
                    return
                if self.interrupt_requested:
                    raise KeyboardInterrupt("Script interrupted by user")
                if shutdown_check_fn and shutdown_check_fn():
                    raise KeyboardInterrupt("Worker shutdown requested")

            # Extract injected sys.argv modifications from the script
            argv_pattern = r"sys\.argv\.extend\((\[.*?\])\)"
            argv_match = re.search(argv_pattern, script_content)

            # Set up sys.argv for the script
            if argv_match:
                args_list_str = argv_match.group(1)
                try:
                    args_list = ast.literal_eval(args_list_str)
                    script_argv = [str(request.script_path.absolute())] + args_list
                except Exception as e:
                    print(f"[ScriptExecutor] Warning: Failed to parse injected arguments: {e}")
                    script_argv = [str(request.script_path.absolute())]

                # IMPORTANT: Comment out the sys.argv.extend() line to prevent double-execution
                # We've already extracted and applied these args to sys.argv above
                script_content = re.sub(
                    r"^(\s*)sys\.argv\.extend\(.*?\)$",
                    r"\1# sys.argv.extend() - EXTRACTED BY EXECUTOR, COMMENTED TO PREVENT DUPLICATION",
                    script_content,
                    count=1,
                    flags=re.MULTILINE
                )
            else:
                script_argv = [str(request.script_path.absolute())]

            # Set this request's arguments; original_argv also covers preparation failures.
            sys.argv = script_argv

            # Create a namespace for the script with access to globals
            script_globals = {
                '__name__': '__main__',
                '__file__': str(request.script_path.absolute()),
                'simulation_app': self.simulation_app,
                'args_cli': self.args_cli,
                'gym': gym,
                'torch': torch,
                'dex_scale_sim_worker': self,
                'check_interrupt': check_interrupt,
            }

            # Compile the script with the actual filename for better tracing
            script_file = str(request.script_path.absolute())
            compiled_code = compile(script_content, script_file, 'exec')

            # Optionally enable trace function for interrupt checking
            # Can be disabled for maximum performance if Ctrl+C responsiveness not critical
            if self.enable_interrupt_trace:
                # Set up trace function to check for interrupts periodically
                # Optimized for minimal overhead: check every N lines AND throttle by time
                line_count = [0]
                last_check_time = [time.time()]
                check_interval = 100  # Check every 100 lines (10x less frequent)
                time_throttle = 0.5  # Don't check more than twice per second

                def trace_for_interrupt(frame, event, arg):
                    """Trace function to automatically check for interrupts."""
                    if self._cleanup_started:
                        return None
                    if event == 'line':
                        # Fast path: Only check in relevant code
                        filename = frame.f_code.co_filename

                        # Skip Isaac Sim internals (most time spent here, so filter early)
                        if 'isaacsim' in filename or 'omni' in filename or '/isaac-sim/' in filename:
                            return trace_for_interrupt

                        # Only check in application or user script code.
                        if not any(x in filename for x in ['dex_scale', 'dextrah', request.script_path.stem]):
                            return trace_for_interrupt

                        # Increment counter and check both line count AND time threshold
                        line_count[0] += 1
                        if line_count[0] >= check_interval:
                            current_time = time.time()
                            if current_time - last_check_time[0] >= time_throttle:
                                line_count[0] = 0
                                last_check_time[0] = current_time

                                # Check for interrupt or shutdown
                                if self.interrupt_requested:
                                    raise KeyboardInterrupt("Script interrupted by user")
                                if shutdown_check_fn and shutdown_check_fn():
                                    raise KeyboardInterrupt("Worker shutdown requested")
                    return trace_for_interrupt

                # Enable automatic interrupt checking
                sys.settrace(trace_for_interrupt)

            try:
                exec(compiled_code, script_globals)
            finally:
                self.begin_cleanup()
                sys.argv = original_argv
                # Drop every worker-frame ref to script state so env / rollout
                # die before the next script starts. clear() + traceback
                # frame-clearing + multi-pass gc handles the cycle.
                _drop_worker_refs_to_script(script_globals)
                # Kit memoises failed stats as exception objects and re-raises
                # them, so each re-raise grafts the running script's stack onto
                # a process-global cache. Purge per script, not just per env
                # teardown: a script interrupted before its env is built never
                # reaches teardown, and the retained frames would pin whatever
                # was live at that moment for the life of the worker.
                try:
                    if self.simulation_app is not None:
                        from dex_scale.utils.isaaclab_cleanup import purge_omni_stat_cache
                        purge_omni_stat_cache()
                except Exception as e:
                    print(f"[ScriptExecutor] stat-cache purge failed: {e!r}")
                compiled_code = None
                script_content = None

            # Mark as completed
            request.status = "completed"
            request.end_time = time.time()
            elapsed = request.end_time - request.start_time
            print(f"[ScriptExecutor] ✓ Script completed: {request.script_path.name} ({elapsed:.1f}s)")

            # Move to completed directory
            self._move_running_script(self.completed_dir)

            # Return CUDA blocks to the OS (_drop_worker_refs_to_script
            # already gc'd; this is the C-side complement).
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
                print("[ScriptExecutor] ✓ GPU cache cleared")

            self._dump_leak_inventory(f"after {request.script_path.name}")

            # Clear currently executing
            with self._interrupt_lock:
                self.currently_executing = None
                self.current_request = None
                self.queued_scripts.discard(script_path_str)

            return True

        except KeyboardInterrupt as e:
            self.begin_cleanup()
            # Script was interrupted via /kill — treat as clean completion so the
            # orchestrator does not restart it.
            request.status = "interrupted"
            request.end_time = time.time()
            elapsed = request.end_time - request.start_time
            print(f"[ScriptExecutor] Script interrupted: {request.script_path.name} ({elapsed:.1f}s)")
            print(f"[ScriptExecutor]   Reason: {str(e)}")

            # The interrupt escaped mid-step, so ``e.__traceback__`` still holds
            # that call stack and its frame locals keep the rollout, its env, the
            # cameras and the IPC buffers alive. Clearing the frames is what
            # actually releases them; the stage reset and cache drop below only
            # return memory once nothing references it (~9.5 GB on a vision run).
            _clear_exception_frames(e)
            gc.collect()

            # Move to completed directory (not failed) so orchestrator sees STOPPED
            self._move_running_script(self.completed_dir)

            # Restore sys.argv
            sys.argv = original_argv

            # Always create new stage after interrupt to clean up state
            print("[ScriptExecutor] Cleaning up after interrupt...")
            try:
                self._create_new_stage()
                print("[ScriptExecutor] ✓ New stage created")

                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    try:
                        torch.cuda.ipc_collect()
                    except Exception:
                        pass
                    print("[ScriptExecutor] ✓ GPU cache cleared")
            except Exception as cleanup_error:
                raise SystemExit("Stage cleanup failed; worker process must be replaced") from cleanup_error

            self._dump_leak_inventory(f"after interrupt {request.script_path.name}")

            # Idle is the server's stop receipt: publish it only after teardown.
            with self._interrupt_lock:
                self.currently_executing = None
                self.current_request = None
                self.queued_scripts.discard(script_path_str)

            return False

        except Exception as e:
            self.begin_cleanup()
            # Script failed
            request.status = "failed"
            request.end_time = time.time()
            elapsed = request.end_time - request.start_time
            print(f"[ScriptExecutor] ✗ Script failed: {request.script_path.name} ({elapsed:.1f}s)")
            print(f"[ScriptExecutor]   Error: {str(e)}")

            # Print traceback for debugging and write to error file
            tb_str = traceback.format_exc()
            traceback.print_exc()

            # Persist the cause before destructors or CUDA cleanup can block.
            error_file = self.failed_dir / f"{request.script_path.stem}.error"
            try:
                self.failed_dir.mkdir(parents=True, exist_ok=True)
                error_file.write_text(f"{str(e)}\n\n{tb_str}")
            except OSError as write_error:
                print(f"[ScriptExecutor] Could not write {error_file}: {write_error}")

            _clear_exception_frames(e)
            gc.collect()

            # Move to failed directory
            self._move_running_script(self.failed_dir)

            # Restore sys.argv
            sys.argv = original_argv

            # A sticky CUDA fault cannot be repaired by clearing USD or the allocator.
            # Preserve the failure receipt above, then let the pool replace this process.
            error_text = str(e).lower()
            if (isinstance(e, torch.AcceleratorError) or "cuda" in error_text) and any(marker in error_text for marker in (
                "illegal memory access", "device-side assert", "cudaerrorillegaladdress",
            )):
                raise SystemExit("Fatal CUDA fault; worker process must be replaced") from e

            # Always create new stage after error to clean up state
            print("[ScriptExecutor] Cleaning up after error...")
            try:
                self._create_new_stage()
                print("[ScriptExecutor] ✓ New stage created")

                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    print("[ScriptExecutor] ✓ GPU cache cleared")
            except Exception as cleanup_error:
                raise SystemExit("Stage cleanup failed; worker process must be replaced") from cleanup_error

            with self._interrupt_lock:
                self.currently_executing = None
                self.current_request = None
                self.queued_scripts.discard(script_path_str)

            return False

    def prepare_simulation(self, *, reuse_sim: bool, create_new_stage: bool) -> None:
        """Apply the incoming request's scene choice before running its script.

        Completed scripts leave the stage and timeline intact while idle. Their
        environment objects have already been released by the rollout.
        """
        if self.simulation_app is None:
            return
        if reuse_sim:
            # The environment factory checks compatibility before binding to
            # the live scene. Nothing is stopped or rebuilt at script entry.
            return
        elif create_new_stage:
            self._create_new_stage()
        else:
            self.release_simulation()

    def release_simulation(self) -> None:
        """Release the context after a failed script or final worker shutdown."""
        if self.simulation_app is None:
            return
        from dex_scale.utils.sim_lifecycle import full_teardown

        full_teardown(app=self.simulation_app)

    def _create_new_stage(self) -> None:
        """Retire the old context before replacing the stage it owns."""
        if self.simulation_app is None:
            return
        import omni.usd
        from isaaclab.sim.utils import create_new_stage
        from pxr import UsdGeom, UsdUtils

        self.release_simulation()
        stage = create_new_stage()
        # Isaac Lab uses Z-up. Set it before Kit attaches this stage; changing
        # USD's default Y-up afterwards queues a conversion of the camera pose.
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        # Env seeding uses Replicator before SimulationContext construction.
        # Replicator needs the new stage attached to Kit, not only in USD's cache.
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        omni.usd.get_context().attach_stage_with_callback(stage_id)

    def _is_running_file(self, path: Path) -> bool:
        """A reused filename does not belong to the execution still tearing down."""
        if path != self.currently_executing or self.current_request is None:
            return False
        try:
            source_stat = path.stat()
        except FileNotFoundError:
            return False
        return self.current_request.file_identity == (source_stat.st_dev, source_stat.st_ino)

    def _move_running_script(self, target_dir: Path) -> None:
        with self._interrupt_lock:
            path = self.currently_executing
            request = self.current_request
            if path is not None and request is not None and self._is_running_file(path):
                self._move_script(path, target_dir)
                if not self._is_running_file(path):
                    request.file_identity = None

    def _move_script(self, script_path: Path, target_dir: Path, *, strict: bool = False):
        """
        Move a script file to a target directory.

        Args:
            script_path: Path to the script file
            target_dir: Target directory
        """
        try:
            target_path = target_dir / script_path.name

            # Handle name collision by adding timestamp
            if target_path.exists():
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                stem = script_path.stem
                suffix = script_path.suffix
                target_path = target_dir / f"{stem}_{timestamp}{suffix}"

            script_path.rename(target_path)
            print(f"[ScriptExecutor] Moved script to: {target_path}")

        except Exception as e:
            if strict:
                raise
            print(f"[ScriptExecutor] Warning: Failed to move script: {e}")

    def has_queued_scripts(self) -> bool:
        """Check if there are any queued scripts."""
        return not self.script_queue.empty()

    def get_next_script(self, timeout: Optional[float] = None) -> Optional[ScriptRequest]:
        """
        Get the next script from the queue.

        Args:
            timeout: Timeout in seconds (None for non-blocking)

        Returns:
            ScriptRequest or None if queue is empty
        """
        try:
            if timeout is None:
                return self.script_queue.get_nowait()
            else:
                return self.script_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def publish_submission(self, generation: str, name: str, content: str) -> Path:
        """Publish only if admission is still valid at the queue boundary."""
        with self._interrupt_lock:
            if generation != self._submission_generation:
                raise ValueError("Submission was cancelled before publication")
            path = publish_script(self.script_dir, name, content)
            self.scripts_changed.set()
            return path

    def fence_submissions(self, expected_generation: str, generation: str) -> str | None:
        """Cancel pending work and return the execution active at the fence."""
        with self._interrupt_lock:
            if self._submission_generation == generation:
                return self._fenced_execution_id
            if self._submission_generation != expected_generation:
                raise ValueError("Submission generation changed; fence refused")
            # Scanning, publication and execution startup share this lock.
            # A dequeued request retains its old generation and cannot start.
            self.completed_dir.mkdir(parents=True, exist_ok=True)
            for path in self.script_dir.glob("*.py"):
                if not self._is_running_file(path):
                    self._move_script(path, self.completed_dir, strict=True)
            while True:
                try:
                    pending = self.script_queue.get_nowait()
                except queue.Empty:
                    break
                pending.status = "cancelled"
                pending.end_time = time.time()
            self.queued_scripts.clear()
            if self.currently_executing is not None:
                self.queued_scripts.add(str(self.currently_executing.absolute()))
            self._fenced_execution_id = self.current_request.execution_id if self.current_request is not None else None
            self._submission_generation = generation
            return self._fenced_execution_id

    @contextmanager
    def submission(self, generation: str) -> Iterator[None]:
        """Keep accepted HTTP work pending until it publishes or fails.

        Register before reading the payload, so stop cannot confirm idle while
        an accepted request can still publish. The status snapshot uses the same
        lock, including the handoff from this registration to the published file.
        """
        with self._interrupt_lock:
            if generation != self._submission_generation:
                raise ValueError("Stale or missing submission generation; submission refused")
            self._pending_submissions += 1
        try:
            yield
        finally:
            with self._interrupt_lock:
                self._pending_submissions -= 1

    def get_status(self) -> Dict[str, Any]:
        """
        Get executor status.

        Returns:
            Dictionary with executor status
        """
        with self._interrupt_lock:
            # Files cover publication before discovery; membership persists
            # across dequeue until execution and teardown have finished.
            pending = self.queued_scripts.copy()
            if self.currently_executing is not None:
                pending.discard(str(self.currently_executing.absolute()))
            pending.update(str(path.absolute()) for path in self.script_dir.glob("*.py")
                           if not self._is_running_file(path))
            request = self.current_request
            return {
                'queue_size': max(len(pending), self.script_queue.qsize()) + self._pending_submissions,
                'pending_submissions': self._pending_submissions,
                'submission_generation': self._submission_generation,
                'queued_scripts': len(self.queued_scripts),
                'is_busy': self.currently_executing is not None,
                'currently_executing': str(self.currently_executing) if self.currently_executing else None,
                'interrupt_requested': self.interrupt_requested,
                'execution_id': request.execution_id if request is not None else None,
                'setup_complete': request.setup_complete if request is not None else False,
                'simulation_decision': request.simulation_decision if request is not None else None,
                'reload_revisions': request.reload_revisions if request is not None else {},
                'dependency_revisions': request.dependency_revisions if request is not None else {},
            }
