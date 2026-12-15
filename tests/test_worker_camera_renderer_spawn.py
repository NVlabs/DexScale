"""Pool camera startup is a capability shared by workers, never a task preset."""
from __future__ import annotations

import io

import pytest

from dex_scale.server import worker_pool_manager as wpm_module
from dex_scale.server.worker_pool_manager import WorkerPoolManager


class _FakeProcess:
    pid = 4242

    def __init__(self):
        self.stdout = io.BytesIO()
        self.stderr = io.BytesIO()


@pytest.fixture
def spawned(monkeypatch):
    captured = []

    def fake_spawn(cmd, **kwargs):
        captured.append((list(cmd), kwargs["env"]))
        return _FakeProcess()

    monkeypatch.setattr(wpm_module.process_manager, "spawn_process", fake_spawn)
    for name in ("LIVESTREAM", "XR", "HEADLESS"):
        monkeypatch.delenv(name, raising=False)
    return captured


@pytest.mark.parametrize("enabled", [False, True])
def test_pool_emits_only_boolean_camera_capability(spawned, enabled):
    manager = WorkerPoolManager(enable_cameras=enabled, enable_worker_http=False, cpu_threads_per_worker=0)
    for index in (0, 1):
        assert manager.spawn_worker(gpu_id=0, worker_index=index) is not None
        assert manager.kit_cameras_enabled(0, index) is enabled
    for cmd, _env in spawned:
        assert ("--enable_cameras" in cmd) is enabled
        assert "--camera_renderer" not in cmd
        assert "--physics" not in cmd
        if enabled:
            assert cmd[cmd.index("--enable_cameras") + 1].startswith("--")


def test_pool_does_not_inherit_experiment_presets(spawned, monkeypatch):
    monkeypatch.setenv("DEX_PHYSICS", "physx")
    monkeypatch.setenv("DEX_CAMERA_RENDERER", "rtx")
    manager = WorkerPoolManager(enable_worker_http=False, cpu_threads_per_worker=0)
    assert manager.spawn_worker(gpu_id=0, worker_index=0) is not None
    env = spawned[0][1]
    assert "DEX_PHYSICS" not in env
    assert "DEX_CAMERA_RENDERER" not in env


@pytest.mark.parametrize("visualizer, kit", [
    ("newton_gl", False), ("newton_rtx", False), ("rerun", False), ("kit", True),
])
def test_only_kit_visualization_provides_kit_camera_capability(spawned, visualizer, kit):
    manager = WorkerPoolManager(viz={"0:0": visualizer})
    assert manager.kit_cameras_enabled(0, 0) is kit


def test_headless_overrides_kit_viewport_capability(spawned, monkeypatch):
    monkeypatch.setenv("HEADLESS", "1")
    assert WorkerPoolManager(viz={"0:0": "kit"}).kit_cameras_enabled(0, 0) is False


@pytest.mark.parametrize("flag", ["LIVESTREAM", "XR"])
def test_streaming_and_xr_provide_kit_capability(spawned, monkeypatch, flag):
    monkeypatch.setenv(flag, "1")
    assert WorkerPoolManager().kit_cameras_enabled(0, 0) is True


@pytest.mark.parametrize("value", ["rtx", "newton_renderer", {"0:0": "rtx"}])
def test_pool_refuses_non_boolean_camera_capability(value):
    with pytest.raises(TypeError, match="enable_cameras must be a bool"):
        WorkerPoolManager(enable_cameras=value)
