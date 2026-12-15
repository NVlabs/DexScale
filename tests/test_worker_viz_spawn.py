# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Pin the per-worker visualizer contract in ``WorkerPoolManager.spawn_worker``.

Isaac Lab reads the absence of ``--viz`` as headless, so a worker is launched
with a visualizer flag or with no rendering flag at all — never with the
deprecated ``--headless``. These tests pin which of the two each worker gets.
"""
from __future__ import annotations

import io
import sys

import pytest

from dex_scale.server import worker_pool_manager as wpm_module
from dex_scale.server.worker_pool_manager import WorkerPoolManager


class _FakeProcess:
    pid = 4242

    def __init__(self):
        self.stdout = io.BytesIO()
        self.stderr = io.BytesIO()


@pytest.fixture
def spawned_cmd(monkeypatch):
    """Capture the argv ``spawn_worker`` would exec, without spawning."""
    captured: list[list[str]] = []

    def fake_spawn(cmd, **_kwargs):
        captured.append(list(cmd))
        return _FakeProcess()

    monkeypatch.setattr(wpm_module.process_manager, "spawn_process", fake_spawn)
    return captured


def _manager(viz: dict[str, str] | None = None) -> WorkerPoolManager:
    """Minimal manager; only the fields ``spawn_worker`` reads need to be real."""
    return WorkerPoolManager(
        viz=viz,
        enable_worker_http=False,
        cpu_threads_per_worker=0,
    )


def test_worker_is_started_by_module_name(spawned_cmd):
    _manager().spawn_worker(0, 0)
    assert spawned_cmd[0][:3] == [sys.executable, "-m", "dex_scale.runners.sim_worker"]


def test_worker_without_viz_entry_gets_no_rendering_flag(spawned_cmd):
    worker = _manager().spawn_worker(gpu_id=0, worker_index=0)
    assert worker is not None, "spawn_worker swallowed an exception"
    cmd = spawned_cmd[0]
    assert "--viz" not in cmd
    assert "--headless" not in cmd


def test_worker_with_viz_entry_gets_the_visualizer(spawned_cmd):
    worker = _manager({"0:0": "newton"}).spawn_worker(gpu_id=0, worker_index=0)
    assert worker is not None
    cmd = spawned_cmd[0]
    assert cmd[cmd.index("--viz") + 1] == "newton"


def test_viz_is_per_worker_not_per_pool(spawned_cmd):
    """A viz entry for one slot must not leak to that GPU's other workers."""
    manager = _manager({"0:1": "kit"})
    manager.spawn_worker(gpu_id=0, worker_index=0)
    manager.spawn_worker(gpu_id=0, worker_index=1)

    plain_cmd, viz_cmd = spawned_cmd
    assert "--viz" not in plain_cmd
    assert viz_cmd[viz_cmd.index("--viz") + 1] == "kit"
