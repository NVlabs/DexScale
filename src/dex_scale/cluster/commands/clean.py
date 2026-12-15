# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale clean`` — kill stray DexScale processes on this machine.

Use it when workers are stuck or GPU memory was not released. Matching is by
the process's own command line, so only DexScale entry points die; anything
else still holding a GPU is reported so you can decide about it yourself.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time

from dex_scale.cluster.output import print_status

# Patterns must match the actual entry-point invocation on the command line,
# never a substring that could appear in unrelated processes. Two past bugs
# shaped this: a bare ``dex_server`` also matched ``osmo workflow port-forward
# --workflow dex_server_run-N`` and killed every tunnel, and a broad
# ``<venv>.*dex`` matched the user's own REPL.
PATTERNS = (
    r"^(?:\S*/)?python[^ ]* -m dex_scale\.runners\.(?:sim_worker|server)(?: |$)",
    r"^(?:(?:\S*/)?python[^ ]* )?(?:\S*/)?dex_scale_(?:sim_worker|server)(?: |$)",
    r"python[^ ]* .*dex_scale serve",
    r"python[^ ]* .*dex_scale\.runners\.worker_pool",
    r"python[^ ]* .*dex_scale\.runners\.worker",
    # ``_`` matters: the example launchers are named example_dex_server_pool.py /
    # example_dex_server_http.py; unmatched they respawn every worker killed here.
    r"python[^ ]* .*dex_server[._/ ]",
    r"python[^ ]* .*example_run_script",
    r"python[^ ]* .*dex_scale\.runners\.single_task_orchestrator",
    r"python[^ ]* .*dex_scale\.runners\.multi_task_orchestrator",
    r"python[^ ]* .*dex_scale\.runners\.learner",
    r"python[^ ]* .*dex_scale\.runners\.rollout",
    r"python[^ ]* .*rollout_request_",       # DexScaleServer rollout scripts
    r"python[^ ]* .*script_queue_",          # DexScaleServer queued scripts
    r"python[^ ]* .*--multiprocessing-fork",  # children of the above
    r"isaac-sim/python\.sh",                 # Isaac Sim's bundled python
)

# Never killed even when a pattern matches.
EXCLUDES = (
    "osmo workflow",   # OSMO port-forward tunnels
    "dex_scale clean",  # this command
    "ssh ",            # forwarded shells
    "code-server",     # editors
    "/bin/bash",       # interactive shells; DexScale processes run via python
)

GRACE_SECONDS = 10


def list_processes() -> list[tuple[int, str]]:
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True).stdout
    procs = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid, _, cmd = line.partition(" ")
        procs.append((int(pid), cmd.strip()))
    return procs


def find_targets(extra_patterns: list[str]) -> list[tuple[int, str]]:
    """DexScale processes by command line; own process and EXCLUDES skipped."""
    regexes = [re.compile(p) for p in (*PATTERNS, *extra_patterns)]
    me = os.getpid()
    targets = []
    for pid, cmd in list_processes():
        if pid == me or any(tok in cmd for tok in EXCLUDES):
            continue
        if any(r.search(cmd) for r in regexes):
            targets.append((pid, cmd))
    return targets


def gpu_compute_apps() -> list[tuple[int, int, str]]:
    """``(pid, used_mib, name)`` per GPU compute process; empty without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        ).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    apps = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            apps.append((int(parts[0]), int(parts[1]) if parts[1].isdigit() else 0, parts[2]))
    return apps


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_processes(pids: list[int]) -> None:
    """SIGTERM everything, wait up to GRACE_SECONDS, SIGKILL what is left."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    deadline = time.monotonic() + GRACE_SECONDS
    while time.monotonic() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.5)
    for pid in pids:
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _short(cmd: str, width: int = 160) -> str:
    """Keep both ends: the interpreter at the front, the script and its args at the back."""
    if len(cmd) <= width:
        return cmd
    head = width // 3
    return cmd[:head] + " … " + cmd[-(width - head - 3):]


def _report_gpu_holdouts(killed: set[int]) -> None:
    # nvidia-smi reports one row per GPU a process touches; sum them per pid.
    holdouts: dict[int, tuple[int, str]] = {}
    for pid, mib, name in gpu_compute_apps():
        if pid in killed:
            continue
        total, _ = holdouts.get(pid, (0, name))
        holdouts[pid] = (total + mib, name)
    if not holdouts:
        return
    cmds = dict(list_processes())
    print_status("\033[33mStill holding GPU memory (not DexScale processes by name):\033[0m")
    for pid, (mib, name) in sorted(holdouts.items()):
        print(f"  [PID {pid}] {mib} MiB  {_short(cmds.get(pid, name))}")
    print("  Kill any of these on purpose with: dex_scale clean --include '<regex>' "
          "or kill <PID>.")


def run_clean(*, dry_run: bool = False, force: bool = False, include: list[str] | None = None) -> int:
    include = include or []
    targets = find_targets(include)
    if not targets:
        print_status("\033[32m✓ No DexScale processes found\033[0m")
        _report_gpu_holdouts(set())
        return 0

    print_status(f"\033[33mFound {len(targets)} DexScale process(es):\033[0m")
    for pid, cmd in targets:
        print_status(f"  \033[31m[PID {pid}]\033[0m {_short(cmd)}")
    print()
    if dry_run:
        print(f"DRY RUN: would kill {len(targets)} process(es). Always skipped: {', '.join(EXCLUDES)}")
        _report_gpu_holdouts({pid for pid, _ in targets})
        return 0
    if not force:
        if not sys.stdin.isatty():
            print("Refusing to kill without confirmation on a non-interactive stdin; pass --force.")
            return 1
        answer = input("Terminate all listed processes? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return 0

    pids = [pid for pid, _ in targets]
    kill_processes(pids)
    time.sleep(1)
    remaining = [(pid, cmd) for pid, cmd in find_targets(include) if pid in pids]
    if remaining:
        print_status(f"\033[33m⚠ {len(remaining)} process(es) survived SIGKILL:\033[0m")
        for pid, cmd in remaining:
            print(f"  [PID {pid}] {_short(cmd)}")
        print("  Try: sudo kill -9 <PID>")
        _report_gpu_holdouts(set(pids))
        return 1
    print_status(f"\033[32m✓ Killed {len(pids)} process(es)\033[0m")
    _report_gpu_holdouts(set(pids))
    return 0
