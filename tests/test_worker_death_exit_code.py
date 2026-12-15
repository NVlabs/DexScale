# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Pin that a dead worker's exit code is reported.

The pool respawns dead workers unconditionally, so a worker that fails at
startup — a flag it cannot parse, a missing import — is retried forever. The
exit code is the only signal separating that from a crash worth respawning
(argparse exits 2), and it was previously computed and discarded, leaving
"Worker died" with no cause attached.
"""
from __future__ import annotations

import subprocess

import pytest

from dex_scale.server.worker_pool_manager import (
    GPUPool,
    ManagedWorker,
    WorkerPoolManager,
)


class _DeadProcess:
    """Stands in for a worker that already exited with ``code``."""

    def __init__(self, code: int):
        self._code = code
        self.pid = 4242

    def poll(self) -> int:
        return self._code


@pytest.fixture
def pool_with_dead_worker(monkeypatch):
    """A one-slot pool whose worker is dead, with respawning stubbed out."""

    def _build(exit_code: int) -> WorkerPoolManager:
        mgr = WorkerPoolManager()
        # Respawn is not under test; returning None makes the reconcile loop
        # stop after the death is recorded.
        monkeypatch.setattr(mgr, "spawn_worker", lambda *a, **k: None)
        pool = GPUPool(gpu_id=0, desired_count=1)
        pool.workers = [ManagedWorker(
            gpu_id=0, worker_index=0, pid=4242,
            process=_DeadProcess(exit_code), start_time=0.0,
        )]
        mgr.gpu_pools[0] = pool
        mgr.running = True
        return mgr

    return _build


@pytest.mark.parametrize("exit_code", [2, 1, -11])
def test_exit_code_is_reported(pool_with_dead_worker, capsys, exit_code):
    """2 = bad arguments, 1 = generic failure, -11 = SIGSEGV — all worth seeing."""
    mgr = pool_with_dead_worker(exit_code)
    mgr._reconcile_pool(mgr.gpu_pools[0])

    out = capsys.readouterr().out
    assert "Worker died" in out
    assert f"exit code {exit_code}" in out


def test_restart_count_still_reported(pool_with_dead_worker, capsys):
    mgr = pool_with_dead_worker(2)
    mgr._reconcile_pool(mgr.gpu_pools[0])
    assert "total restarts: 1" in capsys.readouterr().out


def test_dead_worker_is_dropped_from_the_pool(pool_with_dead_worker):
    mgr = pool_with_dead_worker(2)
    mgr._reconcile_pool(mgr.gpu_pools[0])
    assert mgr.gpu_pools[0].workers == []


def test_missing_process_does_not_raise(monkeypatch):
    """A worker whose Popen was never created has no exit code to read."""
    mgr = WorkerPoolManager()
    monkeypatch.setattr(mgr, "spawn_worker", lambda *a, **k: None)
    pool = GPUPool(gpu_id=0, desired_count=1)
    pool.workers = [ManagedWorker(gpu_id=0, worker_index=0, process=None)]
    mgr.gpu_pools[0] = pool
    mgr.running = True

    mgr._reconcile_pool(pool)  # must not raise AttributeError
    assert pool.workers == []


def test_live_worker_is_untouched(monkeypatch):
    class _Alive(subprocess.Popen):
        def __init__(self):  # noqa: D107 - stub, no real process
            self.pid = 7
        def poll(self):
            return None

    mgr = WorkerPoolManager()
    monkeypatch.setattr(mgr, "spawn_worker", lambda *a, **k: None)
    pool = GPUPool(gpu_id=0, desired_count=1)
    worker = ManagedWorker(gpu_id=0, worker_index=0, pid=7, process=_Alive())
    pool.workers = [worker]
    mgr.gpu_pools[0] = pool
    mgr.running = True

    mgr._reconcile_pool(pool)
    assert pool.workers == [worker]
