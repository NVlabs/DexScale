"""Full teardown leaves instance-owned physics state to Isaac Lab."""

import sys
from types import ModuleType

import pytest

from dex_scale.utils import isaaclab_cleanup


def test_cleanup_has_no_class_level_physics_manager_step(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class PhysicsManager:
        pass

    module = ModuleType("isaaclab.physics.physics_manager")
    module.PhysicsManager = PhysicsManager
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(isaaclab_cleanup.gc, "get_objects", lambda: [])
    monkeypatch.setattr(isaaclab_cleanup, "_teardown_fabrics_sim", lambda: {})
    monkeypatch.setattr(isaaclab_cleanup, "_pump_app_updates", lambda frames: frames)

    counts = isaaclab_cleanup.force_clear_isaaclab_env(None)

    assert "physics_manager" not in counts
    assert counts["app_updates"] == 4
    assert "physics_manager failed" not in capsys.readouterr().out
