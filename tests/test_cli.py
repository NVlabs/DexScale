# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The ``dex_scale`` command tree is a public contract: nouns, verbs and flag spelling."""

from __future__ import annotations

import argparse
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from dex_scale.cli import build_parser
from dex_scale.cluster.config import ExperimentConfig, WandbConfig
from dex_scale.server.server import _as_module_name

COMMANDS = {
    "serve": None,
    "dashboard": None,
    "status": None,
    "setup": None,
    "sync": None,
    "launch": None,
    "wait_ready": None,
    "sweep": None,
    "stop": None,
    "learner": {"status", "stop", "start", "restart", "modify", "resize", "abort", "complete"},
    "logs": None,
    "journal": None,
    "cleanup": None,
    "clean": None,
    "pool": {"status", "start", "stop", "restart"},
    "server": {
        "status", "state", "lifecycle", "restart", "scripts", "errors", "run", "discover", "discover_ip",
        "add_path", "remove_path", "list_paths", "workers_add_path",
        "workers_remove_path", "submit_to_workers", "rsync", "checkpoint_pull",
    },
    "rollout": {"add", "remove", "replace", "status", "operation"},
    "eval": {"run", "status", "record"},
    "reload_prefix": {"list", "add", "remove"},
    "osmo": {"serve", "submit", "connect", "start", "reconcile", "consolidate", "disconnect", "status", "dataset"},
    "policy": {"add", "list", "show", "remove", "clear"},
}


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _walk(parser: argparse.ArgumentParser):
    """Yield (parser, path) for every parser in the tree."""
    stack = [(parser, ())]
    while stack:
        p, path = stack.pop()
        yield p, path
        for name, child in _subparsers(p).items():
            stack.append((child, path + (name,)))


def test_command_tree_matches_contract():
    top = _subparsers(build_parser())
    assert set(top) == set(COMMANDS)
    for name, verbs in COMMANDS.items():
        assert set(_subparsers(top[name])) == (verbs or set()), name


def test_every_flag_is_spelled_with_underscores():
    offenders = []
    for parser, path in _walk(build_parser()):
        for action in parser._actions:
            for opt in action.option_strings:
                if opt.startswith("--") and "-" in opt[2:]:
                    offenders.append((" ".join(path), opt))
    assert offenders == []


def test_help_renders_for_every_parser(capsys):
    for parser, _path in _walk(build_parser()):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--help"])
        assert exc.value.code == 0
    capsys.readouterr()


def test_no_command_prints_help_and_exits_nonzero(capsys):
    from dex_scale.cli import main
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 1
    assert "usage: dex_scale" in capsys.readouterr().out


def test_python_dash_m_entry_point_is_the_cli():
    import dex_scale.__main__ as entry
    from dex_scale.cli import main
    assert entry.main is main


@pytest.mark.parametrize("removed", ["wait-ready", "reload-prefix", "pool_restart", "server_state"])
def test_legacy_commands_are_not_reintroduced_by_lifecycle_controls(removed):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([removed])
    assert exc.value.code == 2


@pytest.mark.parametrize("text,expected", [
    ("dex_scale.runners.single_task_orchestrator", "dex_scale.runners.single_task_orchestrator"),
    ("scripts/x.py", None),
    ("orchestrator.py", None),
    ("/bin/bash", None),
    ("setup.sh", None),
    ("plain", None),
])
def test_module_name_detection(text, expected):
    assert _as_module_name(text) == expected


@pytest.mark.parametrize("module, port_flag", [
    ("dex_scale.runners.eval_ctl", "--dex_server_port"),
    ("dex_scale.runners.sim_worker", "--dex_scale_server_port"),
])
@pytest.mark.parametrize("explicit_port", [False, True])
def test_run_script_starts_a_module_with_dash_m(tmp_path, module, port_flag, explicit_port):
    from dex_scale.server.server import DexScaleServer

    import threading

    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.Lock()
    server._cancelled_launches = set()
    server.standalone_processes = {}
    server._script_job_tokens = {}
    server._script_stop_records = {}
    server._script_errors = {}
    server.http_port = 9000
    server.warm_broker = None

    with patch("dex_scale.server.server.subprocess.Popen") as popen, \
            patch("dex_scale.server.server.threading.Thread"):
        popen.return_value.pid = 4242
        args = ["status", "--experiment_name", "x"]
        if explicit_port:
            args += [port_flag, "9123"]
        name = server.run_script(
            module, args=args,
            cwd=str(tmp_path), show_output=False,
        )
    assert name == module.rsplit(".", 1)[-1]
    cmd = popen.call_args.args[0]
    assert cmd[:3] == [sys.executable, "-m", module]
    assert cmd[3:6] == ["status", "--experiment_name", "x"]
    assert cmd[-2:] == [port_flag, "9123" if explicit_port else "9000"]
    assert cmd.count(port_flag) == 1
    if module.endswith("sim_worker"):
        assert "--dex_server_port" not in cmd
    assert popen.call_args.kwargs["env"]["DEX_SCALE_COLD_LEARNERS"] == "1"
    assert "DEX_SCALE_WARM_LEARNERS" not in popen.call_args.kwargs["env"]


def test_serve_no_longer_accepts_warm_opt_in():
    assert not build_parser().parse_args(["serve", "--gpus", "0:1"]).cold_learners
    assert build_parser().parse_args(["serve", "--gpus", "0:1", "--cold_learners"]).cold_learners
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["serve", "--gpus", "0:1", "--warm_learners"])
    assert exc.value.code == 2


def test_run_script_rejects_unknown_module(tmp_path, capsys):
    from dex_scale.server.server import DexScaleServer

    server = DexScaleServer.__new__(DexScaleServer)
    server.standalone_processes = {}
    server._script_job_tokens = {}
    server._script_stop_records = {}
    assert server.run_script("dex_scale.runners.does_not_exist", cwd=str(tmp_path)) is None
    assert "Module not found" in capsys.readouterr().out


def test_generated_cli_reference_is_current():
    """docs/cli_reference.md and the README section are rendered from the parser; regenerate on drift."""
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", repo / "scripts" / "docs" / "gen_cli_reference.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    hint = "run scripts/docs/gen_cli_reference.py"
    assert (repo / "docs" / "cli_reference.md").read_text() == gen.render(), hint
    readme = (repo / "README.md").read_text()
    assert readme == gen.render_readme(readme), hint


@pytest.fixture
def launch_capture(monkeypatch):
    from unittest.mock import Mock

    import dex_scale.cli as cli
    from dex_scale.cluster.commands import launch
    from dex_scale.cluster.config import ExperimentConfig, NodeConfig

    nodes = [
        NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=16,
            replay_buffer={"capacity_slots": 32}, learner_batch_slots=16,
            physics="newton_mjwarp", camera_renderer="newton_renderer", p2p_queue_size=queue,
        )
        for queue in (7, 11)
    ]
    config = ExperimentConfig(name="ant", tasks=["Ant-v0"], per_node=nodes)
    run = Mock(return_value=0)
    resolve = Mock(return_value=["node:9000"])
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resolve_servers", resolve)
    monkeypatch.setattr(launch, "run_launch", run)
    return cli, config, run, resolve


@pytest.mark.parametrize("multiple_nodes", [False, True])
@pytest.mark.parametrize("flags,physics,renderer", [
    ([], "newton_mjwarp", "newton_renderer"),
    (["--physics", "physx"], "physx", "newton_renderer"),
    (["--enable_cameras", "rtx"], "newton_mjwarp", "rtx"),
    (["--physics", "physx", "--enable_cameras", "isaacsim_rtx"], "physx", "isaacsim_rtx"),
    (["--physics", "newton_mjwarp", "--enable_cameras", "newton_renderer"], "newton_mjwarp", "newton_renderer"),
    (["--physics", "0:0:physx", "--enable_cameras", "0:0:rtx"], {"0:0": "physx"}, {"0:0": "rtx"}),
])
def test_launch_presets_override_each_node_and_reach_runner_without_mutation(
    launch_capture, multiple_nodes, flags, physics, renderer,
):
    from dex_scale.cluster.commands.launch import _build_orchestrator_args

    cli, config, run, _ = launch_capture
    if not multiple_nodes:
        config.per_node = config.per_node[0]
    original = config.model_dump()
    with pytest.raises(SystemExit) as exc:
        cli.main(["launch", "ant.py", *flags])
    assert exc.value.code == 0
    actual = run.call_args.args[0]
    for rank in range(2 if multiple_nodes else 1):
        node = actual.get_per_node(rank)
        assert node.physics == physics
        assert node.camera_renderer == renderer
        assert node.p2p_queue_size == config.get_per_node(rank).p2p_queue_size
        assert node.replay_buffer == config.get_per_node(rank).replay_buffer
        argv = _build_orchestrator_args(actual, rank, actual.world_size, "localhost")
        assert argv[argv.index("--physics") + 1] == (
            "0:0:physx" if isinstance(physics, dict) else physics
        )
        assert argv[argv.index("--enable_cameras") + 1] == (
            "0:0:rtx" if isinstance(renderer, dict) else renderer
        )
    assert config.model_dump() == original


def test_launch_preset_flags_win_after_set(launch_capture):
    cli, config, run, _ = launch_capture
    config.per_node = config.per_node[0]
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "launch", "ant.py", "--physics", "physx", "--enable_cameras", "rtx",
            "--rollout_stage", "reuse", "--set", "per_node.physics=newton_mjwarp",
            "per_node.camera_renderer=newton_renderer", "per_node.rollout_stage=fresh",
            "per_node.p2p_queue_size=23",
        ])
    assert exc.value.code == 0
    node = run.call_args.args[0].get_per_node()
    assert (node.physics, node.camera_renderer, node.rollout_stage) == ("physx", "rtx", "reuse")
    assert node.p2p_queue_size == 23


@pytest.mark.parametrize("flags,error", [
    (["--physics", "physx", "0:0:physx"], "mixes a bare name"),
    (["--enable_cameras", "ovrtx"], "kit-less"),
    (["--enable_cameras", "0:0:rtx", "0:0:newton_renderer"], "given twice"),
    (["--enable_cameras", "1:0:rtx"], "not in rollout_gpus"),
    (["--enable_cameras"], "expected at least one argument"),
])
def test_launch_invalid_presets_fail_before_server_contact(launch_capture, capsys, flags, error):
    cli, _, run, resolve = launch_capture
    with pytest.raises(SystemExit) as exc:
        cli.main(["launch", "ant.py", *flags])
    assert exc.value.code == 2
    assert error.lower() in capsys.readouterr().err.lower()
    run.assert_not_called()
    resolve.assert_not_called()


@pytest.mark.parametrize("flags", [[], ["--num_servers", "1"], ["--all"]])
@pytest.mark.parametrize("field", ["entity", "teacher"])
def test_launch_placeholders_fail_before_server_selection(
    launch_capture: tuple[ModuleType, ExperimentConfig, Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    field: str,
) -> None:
    cli, config, run, resolve = launch_capture
    config.wandb = WandbConfig(entity="example-team", project="example-project")
    if field == "entity":
        config.wandb.entity = "<your-wandb-entity>"
        expected = "wandb.entity"
    else:
        config.task_args["teacher_ckpt"] = "wandb:<entity>/<project>/<run_id>"
        expected = "task_args.teacher_ckpt"
    resolve.side_effect = AssertionError("server selection preceded config validation")
    monkeypatch.setattr(cli, "discover_servers", resolve)
    monkeypatch.setattr(cli, "_servers_or_exit", resolve)
    with pytest.raises(SystemExit) as exc:
        cli.main(["launch", "ant.py", *flags])
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err
    run.assert_not_called()
    resolve.assert_not_called()


def test_launch_placeholder_override_precedes_server_selection(
    launch_capture: tuple[ModuleType, ExperimentConfig, Mock, Mock],
) -> None:
    cli, config, run, resolve = launch_capture
    config.wandb = WandbConfig(entity="<your-wandb-entity>", project="example-project")
    with pytest.raises(SystemExit) as exc:
        cli.main(["launch", "ant.py", "--set", "wandb.entity=example-team"])
    assert exc.value.code == 0
    assert resolve.call_args.args[0].wandb.entity == "example-team"
    assert run.call_args.args[0].wandb.entity == "example-team"


@pytest.mark.parametrize("flag,field,name", [
    ("--physics", "physics", "newton"),
    ("--physics", "physics", "custom_solver"),
    ("--enable_cameras", "camera_renderer", "custom_renderer"),
])
def test_launch_defers_task_preset_names_to_isaac_lab(launch_capture, flag, field, name):
    cli, _, run, _ = launch_capture
    with pytest.raises(SystemExit) as exc:
        cli.main(["launch", "ant.py", flag, name])
    assert exc.value.code == 0
    assert getattr(run.call_args.args[0].get_per_node(), field) == name


@pytest.mark.parametrize("flags", [
    ["--physics", "0:0:physx"],
    ["--physics=0:0:physx"],
    ["--enable_cameras", "rtx"],
    ["--enable_cameras=rtx"],
])
def test_serve_rejects_experiment_selections_with_launch_guidance(monkeypatch, capsys, flags):
    from unittest.mock import Mock

    from dex_scale.cli import main
    from dex_scale.runners import worker_pool

    run = Mock(return_value=0)
    monkeypatch.setattr(worker_pool, "run", run)
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--gpus", "0:1", *flags])
    assert exc.value.code == 2
    assert "dex_scale launch" in capsys.readouterr().err
    run.assert_not_called()
