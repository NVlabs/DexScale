# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""A stopped or dead worker leaves no child process behind.

Isaac Lab runs the Rerun server as a child process of the worker. A worker that crashes
or is SIGKILLed does not close it, so the server would keep its ports after the worker
is gone. The pool kills the worker's whole process group once the worker has exited.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

from dex_scale.server.worker_pool_manager import GPUPool, ManagedWorker, WorkerPoolManager
from dex_scale.utils import process_manager

# Starts a long-lived child (the stand-in for the Rerun server), reports its pid, then
# either exits at once (a crash) or waits to be terminated.
_WORKER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
print(child.pid, flush=True)
if sys.argv[1] == "crash":
    sys.exit(1)
time.sleep(120)
"""


def _spawn_worker(mode: str) -> tuple[ManagedWorker, int]:
    process = process_manager.spawn_process([sys.executable, "-c", _WORKER, mode])
    child_pid = int(process.stdout.readline())
    worker = ManagedWorker(gpu_id=0, worker_index=0, pid=process.pid, process=process, process_group=process.pid)
    return worker, child_pid


def _wait_gone(pid: int, timeout_s: float = 5.0) -> bool:
    # The orphaned child is reparented; a container init may leave it a zombie, which is gone too.
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat") as stat:
                if stat.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def reap_children():
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


def test_terminated_worker_leaves_no_child(reap_children: list[int]) -> None:
    worker, child_pid = _spawn_worker("serve")
    reap_children.append(child_pid)

    WorkerPoolManager()._terminate_worker(worker)

    assert _wait_gone(child_pid)


def test_dead_worker_child_is_killed_before_respawn(monkeypatch, reap_children: list[int]) -> None:
    worker, child_pid = _spawn_worker("crash")
    reap_children.append(child_pid)
    worker.process.wait(timeout=10)
    mgr = WorkerPoolManager()
    monkeypatch.setattr(mgr, "spawn_worker", lambda *args, **kwargs: None)
    pool = GPUPool(gpu_id=0, desired_count=1)
    pool.workers = [worker]
    mgr.gpu_pools[0] = pool
    mgr.running = True

    mgr._reconcile_pool(pool)

    assert pool.workers == []
    assert _wait_gone(child_pid)


def test_dead_worker_child_is_killed_when_the_monitor_sees_the_exit(reap_children: list[int]) -> None:
    # A pool without auto-respawn never reconciles; the health check is the first to see the exit.
    worker, child_pid = _spawn_worker("crash")
    reap_children.append(child_pid)
    worker.process.wait(timeout=10)

    assert WorkerPoolManager()._check_worker_health(worker) is False

    assert _wait_gone(child_pid)
    assert worker.process_group is None


def test_a_reaped_worker_group_is_never_killed_again(monkeypatch, reap_children: list[int]) -> None:
    # Once reaped and its members gone, the group id may name an unrelated group by the time
    # the pool stops, so terminating the already-handled worker must not signal it.
    worker, child_pid = _spawn_worker("crash")
    reap_children.append(child_pid)
    worker.process.wait(timeout=10)
    mgr = WorkerPoolManager()
    mgr._check_worker_health(worker)
    signalled: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signalled.append(pgid))

    mgr._terminate_worker(worker)

    assert signalled == []
