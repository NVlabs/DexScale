# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Pool workers do not own experiment presets; slot parsing remains shared."""

from __future__ import annotations

import io

import pytest

from dex_scale.server import worker_pool_manager as wpm_module
from dex_scale.server.worker_pool_manager import WorkerPoolManager, parse_per_worker_map


class _FakeProcess:
    pid = 4242

    def __init__(self):
        self.stdout = io.BytesIO()
        self.stderr = io.BytesIO()
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode


@pytest.fixture
def spawned_cmd(monkeypatch):
    captured: list[list[str]] = []

    def fake_spawn(cmd, **_kwargs):
        captured.append(list(cmd))
        return _FakeProcess()

    monkeypatch.setattr(wpm_module.process_manager, "spawn_process", fake_spawn)
    return captured


def _manager() -> WorkerPoolManager:
    return WorkerPoolManager(enable_worker_http=False, cpu_threads_per_worker=0, spawn_delay=0.0)


def test_workers_and_respawns_have_no_physics_or_renderer_presets(spawned_cmd):
    manager = _manager()
    manager.configure_pool(gpu_id=0, worker_count=2, auto_respawn=True)
    pool = manager.gpu_pools[0]
    for index in (0, 1):
        pool.workers.append(manager.spawn_worker(gpu_id=0, worker_index=index))
    pool.workers[1].process.returncode = 1
    manager.running = True
    with manager.lock:
        manager._reconcile_pool(pool)
    assert [(w.worker_index, w.restart_count) for w in pool.workers] == [(0, 0), (1, 1)]
    assert len(spawned_cmd) == 3
    for cmd in spawned_cmd:
        assert "--physics" not in cmd
        assert "--camera_renderer" not in cmd


@pytest.mark.parametrize("field", ["physics", "camera_renderer"])
def test_pool_api_rejects_experiment_presets(field):
    with pytest.raises(TypeError, match=field):
        WorkerPoolManager(**{field: {"0:0": "physx"}})


def test_pool_status_reports_capabilities_without_experiment_selections(spawned_cmd):
    manager = _manager()
    manager.configure_pool(gpu_id=0, worker_count=1)
    manager.gpu_pools[0].workers.append(manager.spawn_worker(gpu_id=0, worker_index=0))
    worker = manager.get_status()["pools"][0]["workers"][0]
    assert worker["worker_index"] == 0
    assert "kit_cameras_enabled" in worker
    assert "physics" not in worker
    assert "camera_renderer" not in worker


def test_parse_per_worker_map_accepts_the_pool_token_vocabulary():
    assert parse_per_worker_map(["0:0:newton_mjwarp", "1:2:physx"]) == {"0:0": "newton_mjwarp", "1:2": "physx"}
    assert parse_per_worker_map([]) == {}


@pytest.mark.parametrize("token", ["newton_mjwarp", "0:newton_mjwarp", "a:0:newton_mjwarp", "0:0:"])
def test_parse_per_worker_map_rejects_malformed_tokens(token):
    with pytest.raises(ValueError, match="per-worker spec"):
        parse_per_worker_map([token])


@pytest.mark.parametrize("tokens", [["0:0:newton_mjwarp", "0:0:physx"], ["0:0:newton_mjwarp", "00:0:physx"]])
def test_parse_per_worker_map_rejects_a_slot_given_twice(tokens):
    with pytest.raises(ValueError, match="per-worker spec.*slot 0:0 is given twice"):
        parse_per_worker_map(tokens)
