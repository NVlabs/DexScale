"""The operator CLI preserves lifecycle intent and exposes parseable results."""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from dex_scale import cli
from dex_scale.cluster.commands import learner
from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.cluster.config import ExperimentConfig, NodeConfig


def _invoke(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["dex_scale", *args])
    with pytest.raises(SystemExit) as result:
        cli.main()
    return result.value.code


@pytest.mark.parametrize(
    "args, expected",
    [
        (["status"], {"json_output": True}),
        (["stop", "--timeout", "25"], {"json_output": True, "timeout_seconds": 25.0}),
        (["restart", "--checkpoint", "/server/models/last.pth"],
         {"json_output": True, "timeout_seconds": 1000.0,
          "checkpoint": "/server/models/last.pth", "fresh_start": False, "learner_config": None}),
        (["restart", "--fresh_start", "--timeout", "300"],
         {"json_output": True, "timeout_seconds": 300.0, "checkpoint": None,
          "fresh_start": True, "learner_config": None}),
        (["restart", "--fresh_start", "--config", "/server/learner.yaml"],
         {"json_output": True, "timeout_seconds": 1000.0, "checkpoint": None,
          "fresh_start": True, "learner_config": "/server/learner.yaml"}),
        (["start", "--checkpoint", "/server/models/last.pth", "--config", "/server/learner.yaml"],
         {"json_output": True, "timeout_seconds": 1000.0, "checkpoint": "/server/models/last.pth",
          "fresh_start": False, "learner_config": "/server/learner.yaml"}),
        (["abort", "--operation_id", "held-operation"],
         {"json_output": True, "timeout_seconds": 120.0, "operation_id": "held-operation"}),
        (["complete", "--operation_id", "held-operation"],
         {"json_output": True, "timeout_seconds": 120.0, "operation_id": "held-operation"}),
    ],
)
def test_cli_dispatches_controls_with_exact_name_and_exit_status(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: dict,
) -> None:
    run = Mock(return_value=7)
    monkeypatch.setattr(learner, "run_learner", run)
    assert _invoke(monkeypatch, "learner", *args, "ant_123", "--servers", "node:9000", "--json") == 7
    run.assert_called_once_with(args[0], "ant_123", ["node:9000"], **expected)


@pytest.mark.parametrize("gpus", [["cuda:5"], ["cuda:2", "cuda:5"]])
@pytest.mark.parametrize("target", [None, "localhost:8000"])
@pytest.mark.parametrize("shrink", [False, True])
def test_resize_cli_uses_only_the_gpus_to_add_or_remove(monkeypatch, gpus, shrink, target) -> None:
    run = Mock(return_value=0)
    monkeypatch.setattr(learner, "run_learner", run)
    monkeypatch.setattr(cli, "discover_servers", lambda: ["coordinator:8000"])
    assert _invoke(monkeypatch, "learner", "resize", "ant_123",
                   *(["--server", target] if target else []), "--gpus", *gpus, *(["--shrink"] if shrink else [])) == 0
    run.assert_called_once_with("resize", "ant_123", ["coordinator:8000"], json_output=False,
                                timeout_seconds=120.0, server=target, gpus=gpus, shrink=shrink, collectors=None, task=None)


@pytest.mark.parametrize("args", [
    [], ["--server", "localhost:8000"],
    ["--server", "localhost:8000", "--gpus"],
    ["--server", "localhost:8000", "--gpus", "--shrink"],
    ["--server", "localhost:8000", "--gpus", "cuda:0", "cuda:0"],
    ["--server", "localhost:8000", "--gpus", "cpu"],
    ["--server", "localhost", "--gpus", "cuda:5"],
    ["--server", "localhost:8000", "--gpus", "cuda:5", "--nodes", "remote:8000=cuda:0"],
    ["--server", "localhost:8000", "--gpus", "cuda:5", "--learners", "2"],
])
def test_invalid_resize_fails_before_discovery(monkeypatch, args) -> None:
    discover, run = Mock(), Mock()
    monkeypatch.setattr(cli, "discover_servers", discover)
    monkeypatch.setattr(learner, "run_learner", run)
    assert _invoke(monkeypatch, "learner", "resize", "ant_123", *args) == 2
    discover.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["restart"],
        ["start"],
        ["restart", "--fresh_start", "--checkpoint", "/last.pth"],
        ["start", "--fresh_start", "--checkpoint", "/last.pth"],
        ["stop", "--timeout", "0"],
        ["stop", "--timeout", "-1"],
        ["stop", "--timeout", "nan"],
        ["stop", "--timeout", "inf"],
        ["abort"],
        ["complete"],
        ["pause"],
        ["resume"],
        ["stop", "--config", "/server/learner.yaml"],
    ],
)
def test_invalid_controls_fail_before_discovery(
    monkeypatch: pytest.MonkeyPatch, args: list[str],
) -> None:
    discover = Mock()
    run = Mock()
    monkeypatch.setattr(cli, "discover_servers", discover)
    monkeypatch.setattr(learner, "run_learner", run)
    assert _invoke(monkeypatch, "learner", *args, "ant") == 2
    discover.assert_not_called()
    run.assert_not_called()


def test_learner_server_discovery_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "discover_servers", lambda: ["discovered:9000"])
    run = Mock(return_value=0)
    monkeypatch.setattr(learner, "run_learner", run)
    assert _invoke(monkeypatch, "learner", "status", "ant") == 0
    run.assert_called_once_with("status", "ant", ["discovered:9000"], json_output=False)


def _node(stage: str = "fresh") -> NodeConfig:
    return NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=16,
                   replay_buffer={"capacity_slots": 32}, learner_batch_slots=16, rollout_stage=stage)


@pytest.mark.parametrize("stages, override, expected", [
    (["fresh"], None, ["fresh"]),
    (["reuse"], None, ["reuse"]),
    (["fresh"], "reuse", ["reuse"]),
    (["reuse"], "fresh", ["fresh"]),
    (["fresh", "reuse"], "reuse", ["reuse", "reuse"]),
    (["reuse", "reuse"], "fresh", ["fresh", "fresh"]),
])
def test_launch_stage_override_reaches_every_runner_without_mutating_authored_config(
    monkeypatch: pytest.MonkeyPatch, stages: list[str], override: str | None, expected: list[str],
) -> None:
    from dex_scale.cluster.commands import launch

    nodes = [_node(stage) for stage in stages]
    config = ExperimentConfig(name="ant", tasks=["Ant-v0"], per_node=nodes if len(nodes) > 1 else nodes[0])
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resolve_servers", lambda *args, **kwargs: ["node:9000"])
    launch_call = Mock(return_value=0)
    monkeypatch.setattr(launch, "run_launch", launch_call)
    args = ["launch", "ant.py"]
    if override is not None:
        args.extend(["--rollout_stage", override])
    assert _invoke(monkeypatch, *args) == 0
    actual = launch_call.call_args.args[0]
    for rank, stage in enumerate(expected):
        assert actual.get_per_node(rank).rollout_stage == stage
        runner_args = _build_orchestrator_args(actual, rank, len(nodes), "localhost")
        if stage == "reuse":
            assert runner_args[runner_args.index("--rollout_stage") + 1] == "reuse"
        else:
            assert "--rollout_stage" not in runner_args
    assert [config.get_per_node(rank).rollout_stage for rank in range(len(nodes))] == stages


def test_launch_stage_flag_wins_after_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.cluster.commands import launch

    config = ExperimentConfig(name="ant", tasks=["Ant-v0"], per_node=_node())
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resolve_servers", lambda *args, **kwargs: ["node:9000"])
    launch_call = Mock(return_value=0)
    monkeypatch.setattr(launch, "run_launch", launch_call)
    assert _invoke(monkeypatch, "launch", "ant.py", "--rollout_stage", "reuse",
                   "--set", "per_node.rollout_stage=fresh") == 0
    assert launch_call.call_args.args[0].get_per_node().rollout_stage == "reuse"


def test_installed_module_stdout_is_parseable_json_even_on_connection_failure() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "dex_scale", "learner", "status", "missing",
         "--servers", "127.0.0.1:1", "--json"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["status"] == "error"


@pytest.mark.parametrize("args", [["--help"], ["learner", "--help"],
                                  ["learner", "start", "--help"], ["learner", "resize", "--help"]])
def test_cli_help_does_not_import_training_dependencies(args: list[str]) -> None:
    # Run the real entry point in a clean interpreter. Failing the import itself
    # catches accidental eager imports even when those packages are installed.
    script = """
import importlib.abc
import runpy
import sys

class NoTrainingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('torch', 'gym', 'gymnasium', 'dex_rl'):
            raise AssertionError(f'CLI help imported {fullname}')

sys.meta_path.insert(0, NoTrainingImports())
sys.argv = ['dex_scale', *sys.argv[1:]]
runpy.run_module('dex_scale', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", script, *args],
                            capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert "usage: dex_scale" in result.stdout
    assert not result.stderr
