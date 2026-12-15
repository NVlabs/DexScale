"""A worker has startup capabilities, not a persistent experiment physics choice."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(monkeypatch):
    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser: argparse.ArgumentParser):
            parser.add_argument("--device", default="cuda:0")
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    spec = importlib.util.spec_from_file_location(
        "physics_worker_test", Path(__file__).parents[1] / "src/dex_scale/runners/sim_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["physx", "newton_mjwarp", "newton"])
def test_worker_rejects_physics_preset(runner, name):
    with pytest.raises(SystemExit):
        runner._build_arg_parser().parse_args(["--physics", name])


def test_worker_has_no_physics_selection(runner):
    assert not hasattr(runner._build_arg_parser().parse_args([]), "physics")


@pytest.mark.parametrize("flag", ["--dex_scale_server_port"])
def test_worker_accepts_current_and_legacy_server_port_flags(runner, flag):
    assert runner._build_arg_parser().parse_args([flag, "9100"]).dex_server_port == 9100
