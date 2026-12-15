# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Pin that the worker runner accepts ``--enable_cameras``.

Isaac Lab 3 dropped the flag from ``AppLauncher`` while still reading
``enable_cameras`` off the launcher args, so the worker declares it itself. A
worker that cannot parse the flag exits before it starts, and the pool respawns
it forever — the failure is a restart loop, not a stack trace, which is why it
is worth pinning here.

The declaration has to come *after* ``add_app_launcher_args``: that call
refuses a parser already defining one of its own field names.
"""
from __future__ import annotations

import importlib

import pytest

pytest.importorskip("isaaclab.app", reason="dex_scale.runners.sim_worker imports isaaclab.app at module scope")


@pytest.fixture(scope="module")
def runner():
    return importlib.import_module("dex_scale.runners.sim_worker")


def test_enable_cameras_is_accepted(runner):
    args = runner._build_arg_parser().parse_args(["--enable_cameras"])
    assert args.enable_cameras is True


def test_enable_cameras_defaults_off(runner):
    args = runner._build_arg_parser().parse_args([])
    assert args.enable_cameras is False


def test_launcher_args_still_present(runner):
    """The flag is added after add_app_launcher_args, so its fields must survive."""
    args = runner._build_arg_parser().parse_args(["--device", "cuda:1"])
    assert args.device == "cuda:1"


def test_flag_the_pool_emits_is_parseable(runner):
    """The exact argv WorkerPoolManager.spawn_worker builds for a camera pool."""
    argv = ["--enable_http", "--no_interrupt_trace", "--enable_cameras",
            "--device", "cuda:0",
            "--kit_args", "--/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false",
            "--dex_scale_server_port", "9000"]
    args = runner._build_arg_parser().parse_args(argv)
    assert args.enable_cameras is True
    assert args.device == "cuda:0"
