"""The worker passes Kit camera startup capability without choosing a task renderer."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(monkeypatch):
    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", default="cuda:0")
            parser.add_argument("--kit_args", default="")

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    path = Path(__file__).parents[1] / "src/dex_scale/runners/sim_worker.py"
    spec = importlib.util.spec_from_file_location("camera_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("argv, enabled", [([], False), (["--enable_cameras"], True)])
def test_camera_capability_is_boolean_without_renderer_selection(runner, argv, enabled):
    args = runner._build_arg_parser().parse_args(argv)
    assert args.enable_cameras is enabled
    assert not hasattr(args, "camera_renderer")


@pytest.mark.parametrize("flag", ["--renderer", "--camera_renderer"])
def test_renderer_flags_are_not_worker_flags(runner, flag):
    with pytest.raises(SystemExit):
        runner._build_arg_parser().parse_args([flag, "isaacsim_rtx"])


@pytest.mark.parametrize("name", ["rtx", "isaacsim_rtx", "newton_renderer", "ovrtx", "typo"])
def test_named_renderer_is_not_a_worker_startup_option(runner, name):
    with pytest.raises(SystemExit):
        runner._build_arg_parser().parse_args(["--enable_cameras", name])


@pytest.mark.parametrize("argv, enabled", [([], False), (["--enable_cameras"], True)])
def test_main_passes_camera_boolean_to_launcher(
    runner,
    monkeypatch,
    argv,
    enabled,
):
    from unittest.mock import Mock

    monkeypatch.setenv("DEX_PHYSICS", "newton")
    monkeypatch.setenv("DEX_CAMERA_RENDERER", "isaacsim_rtx")
    launcher = sys.modules["isaaclab.app"].AppLauncher
    app = Mock()

    def launch(self, args):
        assert vars(args).pop("enable_cameras") is enabled
        assert "DEX_PHYSICS" not in os.environ
        assert "DEX_CAMERA_RENDERER" not in os.environ
        self.app = app

    monkeypatch.setattr(launcher, "__init__", launch)
    worker = Mock()

    def create_worker(**kwargs):
        assert "DEX_PHYSICS" not in os.environ
        assert "DEX_CAMERA_RENDERER" not in os.environ
        return worker

    monkeypatch.setitem(sys.modules, "dex_scale.sim_worker.worker", SimpleNamespace(DexScaleSimWorker=create_worker))
    monkeypatch.setattr(runner, "_ensure_default_dirs", lambda args: None)
    monkeypatch.setattr(sys, "argv", ["worker", *argv])
    runner.main()
    worker.run.assert_called_once()
    app.close.assert_called_once()
