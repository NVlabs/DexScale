"""Validate worker slots locally; Isaac Lab validates task-declared preset names."""

import argparse
from unittest.mock import Mock

import pytest

from dex_scale import server as dex_server
from dex_scale.orchestration.rollout_manager import parse_physics_spec
from dex_scale.runners import worker_pool


@pytest.mark.parametrize("name", ["newton_mjwarp", "newton_kamino", "physx", "custom_solver", "newton", "kamino"])
def test_task_preset_names_remain_open_ended(name):
    assert parse_physics_spec([name]) == (name, {})
    assert parse_physics_spec([f"0:0:{name}"]) == (None, {"0:0": name})


@pytest.mark.parametrize("token", ["0:7:kit", "1:0:kit"])
def test_serve_rejects_slots_outside_gpus_before_constructing_server(monkeypatch, capsys, token):
    """A per-slot entry for a worker the pool never spawns would apply to nobody."""
    server = Mock(side_effect=AssertionError("server must not start"))
    monkeypatch.setattr(dex_server, "DexScaleServer", server)
    parser = argparse.ArgumentParser()
    worker_pool.add_arguments(parser)
    args = parser.parse_args(["--gpus", "0:1", "--viz", token])
    with pytest.raises(SystemExit) as error:
        worker_pool.run(args)
    assert error.value.code == 1
    message = capsys.readouterr().out
    assert "--viz references unconfigured worker slots" in message
    assert token.rsplit(":", 1)[0] in message
    server.assert_not_called()
