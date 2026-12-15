"""Serve configures startup capabilities; experiment presets belong to launch."""
from __future__ import annotations

import argparse

import pytest

from dex_scale.runners import worker_pool


def _parse(tokens):
    parser = argparse.ArgumentParser()
    worker_pool.add_arguments(parser)
    return parser.parse_args(["--gpus", "0:2", "1:1", *tokens])


@pytest.mark.parametrize("tokens, enabled", [([], False), (["--enable_cameras"], True)])
def test_camera_capability_is_boolean(tokens, enabled):
    args = _parse(tokens)
    assert args.enable_cameras is enabled
    assert not hasattr(args, "camera_renderer")
    assert not hasattr(args, "physics")


@pytest.mark.parametrize("values", [
    ["newton_renderer"], ["rtx"], ["0:0:isaacsim_rtx", "1:0:newton_renderer"],
])
def test_serve_rejects_renderer_selection_before_server_creation(monkeypatch, capsys, values):
    monkeypatch.setattr(worker_pool, "run", lambda args: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as exc:
        worker_pool.main(["--gpus", "0:2", "--enable_cameras", *values])
    assert exc.value.code == 2
    assert "dex_scale launch" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--physics", "--camera_renderer"])
def test_serve_rejects_experiment_flags_with_launch_guidance(monkeypatch, capsys, flag):
    monkeypatch.setattr(worker_pool, "run", lambda args: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as exc:
        worker_pool.main(["--gpus", "0:1", flag, "0:0:physx"])
    assert exc.value.code == 2
    assert "dex_scale launch" in capsys.readouterr().err
