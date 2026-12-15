from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from dex_scale import cli
from dex_scale.cluster.commands import osmo

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("action", ["serve", "submit"])
def test_submit_uses_workflow_resource_defaults_unless_overridden(action: str) -> None:
    args = cli.build_parser().parse_args(["osmo", action, "--pool", "test", "--image", "registry/image:pin"])
    assert args.image == "registry/image:pin"
    for name in ("num_gpus", "cpu", "memory", "storage", "dex_scale_branch", "enable_cameras"):
        assert getattr(args, name) is None


@pytest.mark.parametrize("selection", ["single", "multinode", "explicit-bundled"])
@pytest.mark.parametrize("image", [None, "", " "])
def test_bundled_submit_requires_image_before_external_commands(
    monkeypatch: pytest.MonkeyPatch,
    selection: str,
    image: str | None,
) -> None:
    have = Mock()
    run = Mock()
    monkeypatch.setattr(osmo, "_have", have)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    workflow = ROOT / "scripts/osmo/dex_server_run.yaml" if selection == "explicit-bundled" else None

    with pytest.raises(ValueError, match=r"--image.*docker/build_rdma_image\.sh"):
        osmo.run_osmo_submit("test", workflow, image=image, multinode=selection == "multinode")

    have.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("action", ["serve", "submit"])
@pytest.mark.parametrize("multinode", [False, True])
@pytest.mark.parametrize("image", [None, "", " "])
def test_bundled_cli_explains_required_runtime_image(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    action: str,
    multinode: bool,
    image: str | None,
) -> None:
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    flags = ["--multinode"] if multinode else []
    if image is not None:
        flags.extend(["--image", image])

    with pytest.raises(SystemExit) as error:
        cli.main(["osmo", action, "--pool", "test", *flags])

    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "--image" in diagnostic
    assert "docker/build_rdma_image.sh" in diagnostic
    run.assert_not_called()


@pytest.mark.parametrize("action", ["serve", "submit"])
@pytest.mark.parametrize(
    "flags, filename, cameras",
    [
        ([], "dex_server_run.yaml", None),
        (["--multinode", "--enable_cameras"], "dex_server_run_multi.yaml", "1"),
    ],
)
def test_serve_selects_workflow_and_preserves_defaults(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    flags: list[str],
    filename: str,
    cameras: str | None,
) -> None:
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)

    cli.main(["osmo", action, "--pool", "test", "--image", "registry/image:pin", *flags])

    run.assert_called_once()
    argv = run.call_args.args[0]
    assert argv[:6] == [
        "osmo", "workflow", "submit", str(ROOT / "scripts/osmo" / filename), "--pool", "test",
    ]
    if cameras is None:
        assert not any(arg.startswith("enable_cameras=") for arg in argv)
    else:
        assert f"enable_cameras={cameras}" in argv
    assert "--set" not in argv
    assert "image=registry/image:pin" in argv
    for prefix in ("num_gpu=", "gpu_config=", "cpu=", "memory=", "storage="):
        assert not any(arg.startswith(prefix) for arg in argv)


@pytest.mark.parametrize("action", ["serve", "submit"])
@pytest.mark.parametrize(
    "flags, diagnostic",
    [
        ([], "--pool"),
        (["--pool", "test", "--multinode", "--workflow", "custom.yaml"], "not allowed"),
    ],
)
def test_serve_rejects_missing_pool_or_ambiguous_workflow(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    action: str,
    flags: list[str],
    diagnostic: str,
) -> None:
    submit = Mock()
    monkeypatch.setattr(osmo, "run_osmo_submit", submit)

    with pytest.raises(SystemExit) as error:
        cli.main(["osmo", action, *flags])

    assert error.value.code == 2
    assert diagnostic in capsys.readouterr().err
    submit.assert_not_called()


@pytest.mark.parametrize("action", ["serve", "submit"])
def test_serve_keeps_custom_workflow_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, action: str,
) -> None:
    workflow = tmp_path / "custom.yaml"
    workflow.write_text("workflow: {}")
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)

    cli.main(["osmo", action, "--pool", "test", "--workflow", str(workflow)])

    run.assert_called_once()
    assert run.call_args.args[0][3] == str(workflow)


def test_submit_rejects_custom_workflow_with_multinode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    workflow = tmp_path / "custom.yaml"
    workflow.write_text("workflow: {}")
    run = Mock()
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)

    with pytest.raises(ValueError, match="workflow.*multinode|multinode.*workflow"):
        osmo.run_osmo_submit("test", workflow, multinode=True)

    run.assert_not_called()


@pytest.mark.parametrize("filename", ["dex_server_run.yaml", "dex_server_run_multi.yaml"])
def test_submit_preserves_workflow_resource_defaults(monkeypatch, filename):
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    osmo.run_osmo_submit("test", ROOT / "scripts/osmo" / filename, image="registry/image:pin")
    argv = run.call_args.args[0]
    assert "--set" not in argv
    assert "image=registry/image:pin" in argv
    for prefix in ("num_gpu=", "gpu_config=", "cpu=", "memory=", "storage="):
        assert not any(arg.startswith(prefix) for arg in argv)


@pytest.mark.parametrize("name", ["smoke", "", "other_dex_server_run"])
def test_submit_rejects_names_connect_cannot_discover(monkeypatch, name):
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"smoke-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    with pytest.raises(ValueError, match="dex_server_run"):
        osmo.run_osmo_submit("test", image="registry/image:pin", name=name)
    run.assert_not_called()


@pytest.mark.parametrize("action", ["serve", "submit"])
@pytest.mark.parametrize("multinode", [False, True])
def test_submit_routes_resources_and_camera_capability(
    monkeypatch: pytest.MonkeyPatch, action: str, multinode: bool,
) -> None:
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    cli.main(
        [
            "osmo",
            action,
            "--pool",
            "test",
            "--image",
            "registry/image@sha256:abc",
            "--num_gpus",
            "2",
            "--cpu",
            "24",
            "--memory",
            "180Gi",
            "--storage",
            "100Gi",
            "--name",
            "dex_server_run_smoke",
            "--enable_cameras",
            *(["--multinode"] if multinode else []),
        ]
    )
    run.assert_called_once()
    argv = run.call_args.args[0]
    filename = "dex_server_run_multi.yaml" if multinode else "dex_server_run.yaml"
    assert argv[3] == str(ROOT / "scripts/osmo" / filename)
    for value in (
        "image=registry/image@sha256:abc", "num_gpu=2", "gpu_config=0:1 1:1",
        "cpu=24", "memory=180Gi", "storage=100Gi",
        "workflow_name=dex_server_run_smoke", "enable_cameras=1",
    ):
        assert value in argv


def test_submit_builds_matching_worker_and_gpu_counts(monkeypatch, tmp_path):
    workflow = tmp_path / "workflow.yaml"
    workflow.write_text("workflow: {}")
    run = Mock(return_value=Mock(returncode=0, stdout='{"name": "dex_server_run-42"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    osmo.run_osmo_submit("test", workflow, image="registry/image:pin", num_gpus=3)
    argv = run.call_args.args[0]
    assert argv[:6] == ["osmo", "workflow", "submit", str(workflow), "--pool", "test"]
    assert "num_gpu=3" in argv
    assert "gpu_config=0:1 1:1 2:1" in argv
    assert not any(arg.startswith("enable_cameras=") for arg in argv)
    assert "image=registry/image:pin" in argv


def test_submit_requires_workflow_identity_after_successful_cli_exit(monkeypatch, tmp_path, capsys):
    """OSMO 6.3 can print a rejected submission as JSON and still exit zero."""
    import os

    executable = tmp_path / "osmo"
    executable.write_text('#!/bin/sh\nprintf \'%s\\n\' \'{"message":"registry access denied","code":1}\'\nexit 0\n')
    executable.chmod(0o755)
    workflow = tmp_path / "workflow.yaml"
    workflow.write_text("workflow: {}")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    with pytest.raises(SystemExit) as error:
        osmo.run_osmo_submit("test", workflow, image="registry/image:pin")
    assert error.value.code != 0
    captured = capsys.readouterr()
    assert "registry access denied" in captured.err
    assert "Submission accepted" not in captured.out


@pytest.mark.parametrize("response", ["{}", "[]", "not json", '{"name":"partial-1","code":1}'])
def test_submit_does_not_accept_unverified_responses(monkeypatch, tmp_path, response):
    workflow = tmp_path / "workflow.yaml"
    workflow.write_text("workflow: {}")
    run = Mock(return_value=Mock(returncode=0, stdout=response, stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    with pytest.raises(SystemExit) as error:
        osmo.run_osmo_submit("test", workflow, image="registry/image:pin")
    assert error.value.code != 0
    run.assert_called_once()


def test_submit_prints_confirmed_workflow_identity(monkeypatch, tmp_path, capsys):
    workflow = tmp_path / "workflow.yaml"
    workflow.write_text("workflow: {}")
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-42"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    osmo.run_osmo_submit("test", workflow, image="registry/image:pin")
    assert "dex_server_run-42" in capsys.readouterr().out
    argv = run.call_args.args[0]
    assert argv[argv.index("--format-type") + 1] == "json"


@pytest.mark.parametrize("value", [0, -1])
def test_submit_rejects_invalid_gpu_count_before_spawning(monkeypatch, value):
    run = Mock()
    monkeypatch.setattr(osmo.subprocess, "run", run)
    with pytest.raises(ValueError, match="num_gpus"):
        osmo.run_osmo_submit("test", image="registry/image:pin", num_gpus=value)
    run.assert_not_called()


def _render_workflow(name, **overrides):
    text = (ROOT / "scripts/osmo" / name).read_text()
    import re

    defaults = yaml.safe_load(text.split("default-values:", 1)[1])
    defaults.update(overrides)
    text = re.sub(r"{{\s*(\w+)\s*}}", lambda match: str(defaults[match[1]]), text)
    return yaml.safe_load(text)["workflow"]


@pytest.mark.parametrize("filename", ["dex_server_run.yaml", "dex_server_run_multi.yaml"])
def test_bundled_workflows_have_no_runtime_image_default(filename: str) -> None:
    text = (ROOT / "scripts/osmo" / filename).read_text()
    assert "image" not in yaml.safe_load(text.split("default-values:", 1)[1])


@pytest.mark.parametrize(
    "filename, count, memory",
    [("dex_server_run.yaml", 1, "400Gi"), ("dex_server_run_multi.yaml", 8, "300Gi")],
)
def test_workflows_restore_resources_and_keep_required_rdma(filename, count, memory):
    workflow = _render_workflow(filename, image="registry/image:pin")
    if "groups" in workflow:
        tasks = workflow["groups"][0]["tasks"]
        assert sum(task["lead"] for task in tasks) == 1
    else:
        tasks = workflow["tasks"]
    assert len(tasks) == count
    assert workflow["resources"]["default"] == {"gpu": 4, "cpu": 60, "memory": memory, "storage": "256Gi"}
    for task in tasks:
        assert task["image"] == "registry/image:pin"
        assert task["credentials"]["wandb"] == "/tmp/wandb"
        assert task["credentials"] == {"wandb": "/tmp/wandb"}
        assert "WANDB_ENTITY" not in task["environment"]
        # Hugging Face access is opt-in (--hf_token): a server without it needs no hf-token credential.
        assert "hf-token" not in task["credentials"]
        assert task["environment"]["GLOO_SOCKET_IFNAME"] == "eth0"
        assert task["environment"]["NCCL_SOCKET_IFNAME"] == "eth0"
        assert task["environment"]["DEX_GPU_CONFIG"] == "0:1 1:1 2:1 3:1"
        assert task["environment"]["DEX_ENABLE_CAMERAS"] == "0"
        assert "DEX_ASSETS_DIR" not in task["environment"]
        assert "inputs" not in task
        assert task["environment"]["DEX_SCALE_BRANCH"] == "release/1.0.0"
        assert task["environment"]["DEX_RL_BRANCH"] == "release/1.0.0"
        assert task["environment"]["DEX_BRANCH"] == "release/1.0.0"
        assert task["environment"]["DEX_FABRICS_BRANCH"] == "release/1.0.0"
        assert task["environment"]["NCCL_IB_HCA"] == "mlx5"
        assert task["environment"]["NCCL_NET"] == "NCCL RDMA Plugin v8"
        assert task["environment"]["NCCL_BUFFSIZE"] == "8388608"
        assert task["environment"]["NCCL_MAX_NCHANNELS"] == "16"
        assert task["environment"]["NCCL_MIN_NCHANNELS"] == "8"
        assert "/opt/hpcx/nccl_rdma_sharp_plugin/lib" in task["environment"]["LD_LIBRARY_PATH"].split(":")
        assert task["files"] == [{"localpath": "start_dex_server.sh", "path": "/tmp/start_dex_server.sh"}]
        if count > 1:
            assert task["environment"]["TORCH_NCCL_AVOID_RECORD_STREAMS"] == "1"
            assert task["environment"]["NCCL_DESYNC_DEBUG"] == "1"


ACTIVE_IB_PORT = "port: 1\nstate: PORT_ACTIVE (4)\nlink_layer: InfiniBand"


@pytest.mark.parametrize(
    "devices, ready",
    [
        pytest.param(None, False, id="missing-tool"),
        pytest.param({}, False, id="no-devices"),
        pytest.param({"mlx5_1": ("", 1)}, False, id="verbs-access-denied"),
        pytest.param({"mlx4_0": (ACTIVE_IB_PORT, 0)}, False, id="wrong-hca"),
        pytest.param({"mlx5_1": (ACTIVE_IB_PORT.replace("PORT_ACTIVE (4)", "PORT_DOWN (1)"), 0)}, False, id="inactive"),
        pytest.param({"mlx5_1": (ACTIVE_IB_PORT.replace("InfiniBand", "Ethernet"), 0)}, False, id="roce-only"),
        pytest.param(
            {
                "mlx5_1": (
                    "port: 1\nstate: PORT_ACTIVE (4)\nlink_layer: Ethernet\nport: 2\nstate: PORT_DOWN (1)\nlink_layer: InfiniBand",
                    0,
                )
            },
            False,
            id="active-and-ib-on-different-ports",
        ),
        pytest.param(
            {"mlx5_1": ("port: 1\nstate: PORT_ACTIVE (4)\nlink_layer: Ethernet\nport: 2\nlink_layer: InfiniBand", 0)},
            False,
            id="missing-port-state",
        ),
        pytest.param({"mlx5_0": ("", 1), "mlx5_1": (ACTIVE_IB_PORT, 0)}, True, id="later-accessible-device"),
        pytest.param(
            {
                "mlx5_1": (
                    "port: 1\nstate: PORT_DOWN (1)\nlink_layer: InfiniBand\n"
                    + ACTIVE_IB_PORT.replace("port: 1", "port: 2"),
                    0,
                )
            },
            True,
            id="later-active-port",
        ),
    ],
)
def test_baked_entry_checks_infiniband_before_startup(
    tmp_path: Path, devices: dict[str, tuple[str, int]] | None, ready: bool
) -> None:
    import os
    import shlex
    import subprocess

    commands = tmp_path / "bin"
    commands.mkdir()
    if devices is not None:
        probe = commands / "ibv_devinfo"
        source = '#!/bin/sh\nif [ "$1" = -l ]; then\n'
        source += f"printf '%s\n' {shlex.quote(chr(10).join(devices))}\nelse\ncase \"$2\" in\n"
        for device, (details, status) in devices.items():
            source += f"{shlex.quote(device)}) printf '%s\n' {shlex.quote(details)}; exit {status} ;;\n"
        source += "*) exit 1 ;;\nesac\nfi\n"
        probe.write_text(source)
        probe.chmod(0o755)
    record = tmp_path / "preflight-passed"
    credential = commands / "cat"
    credential.write_text(f"#!/bin/sh\n: > {shlex.quote(str(record))}\nexit 42\n")
    credential.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", str(ROOT / "scripts/osmo/start_dex_server.sh")],
        env={**os.environ, "PATH": str(commands), "NCCL_IB_HCA": "mlx5", "NCCL_NET": "NCCL RDMA Plugin v8"},
        text=True,
        capture_output=True,
        check=False,
    )
    if ready:
        assert result.returncode == 42
        assert "InfiniBand ready" in result.stdout
        assert record.exists()
    else:
        assert result.returncode != 0
        error = "InfiniBand device discovery failed" if devices is None else "No accessible ACTIVE InfiniBand port"
        assert error in result.stderr
        assert not record.exists()


@pytest.mark.parametrize("variable", ["DEX_SCALE_DEV_NCCL", "NCCL_IB_DISABLE"])
def test_baked_entry_rejects_disabling_infiniband(variable: str) -> None:
    import os
    import subprocess

    result = subprocess.run(
        ["/bin/bash", str(ROOT / "scripts/osmo/start_dex_server.sh")],
        env={**os.environ, "NCCL_NET": "NCCL RDMA Plugin v8", variable: "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "OSMO requires InfiniBand" in result.stderr


@pytest.mark.parametrize("action", ["serve", "submit"])
@pytest.mark.parametrize("multinode", [False, True])
def test_branch_overrides_reach_workflow_parameters(monkeypatch, action, multinode):
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    flags = ["--image", "registry/image:pin", "--dex_scale_branch", "test/custom-scale"]
    cli.main(["osmo", action, "--pool", "test", *(["--multinode"] if multinode else []), *flags])
    argv = run.call_args.args[0]
    values = argv[argv.index("--set-string") + 1:]
    assert "dex_scale_branch=test/custom-scale" in values
    assert not any(value.startswith(("dex_rl=", "dex_branch=", "fabrics_branch=")) for value in values)
    filename = "dex_server_run_multi.yaml" if multinode else "dex_server_run.yaml"
    workflow = _render_workflow(filename, image="registry/image:pin", dex_scale_branch="test/custom-scale")
    tasks = workflow["groups"][0]["tasks"] if "groups" in workflow else workflow["tasks"]
    assert all(task["environment"]["DEX_SCALE_BRANCH"] == "test/custom-scale" for task in tasks)
    leaked = {
        name for task in tasks for name in ("DEX_TENSORS_BRANCH", "NEURAL_NETWORKS_BRANCH") if name in task["environment"]
    }
    assert not leaked, leaked


def test_branch_override_rejects_empty_value_before_submission(monkeypatch):
    run = Mock()
    monkeypatch.setattr(osmo.subprocess, "run", run)
    with pytest.raises(ValueError, match="non-empty branch"):
        osmo.run_osmo_submit("test", image="registry/image:pin", dex_scale_branch=" ")
    run.assert_not_called()


@pytest.mark.parametrize("flags, expected", [([], None), (["--enable_cameras"], "1"), (["--disable_cameras"], "0")])
def test_custom_camera_default_is_only_overridden_explicitly(monkeypatch, tmp_path, flags, expected):
    workflow = tmp_path / "camera.yaml"
    workflow.write_text("workflow: {}\ndefault-values:\n  enable_cameras: '1'\n")
    run = Mock(return_value=Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr=""))
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    cli.main(["osmo", "serve", "--pool", "test", "--workflow", str(workflow), *flags])
    values = [arg for arg in run.call_args.args[0] if arg.startswith("enable_cameras=")]
    assert values == ([] if expected is None else [f"enable_cameras={expected}"])


@pytest.mark.parametrize("multinode, count", [(False, 1), (True, 8)])
def test_hf_token_mounts_the_credential_on_every_task_of_a_transient_copy(monkeypatch, multinode, count):
    submitted = {}

    def run(argv, **kwargs):
        path = Path(argv[3])
        submitted["path"], submitted["text"] = path, path.read_text()
        return Mock(returncode=0, stdout='{"name":"dex_server_run-1"}', stderr="")

    monkeypatch.setattr(osmo, "_have", lambda _: True)
    monkeypatch.setattr(osmo.subprocess, "run", run)
    cli.main(
        ["osmo", "serve", "--pool", "test", "--image", "registry/image:pin", "--hf_token", *(["--multinode"] if multinode else [])]
    )
    filename = "dex_server_run_multi.yaml" if multinode else "dex_server_run.yaml"
    # The copy sits beside the bundled file, so its localpath files resolve the same, and is removed.
    assert submitted["path"].parent == ROOT / "scripts/osmo" and submitted["path"].name != filename
    assert not submitted["path"].exists()
    import re

    text = submitted["text"]
    defaults = yaml.safe_load(text.split("default-values:", 1)[1])
    workflow = yaml.safe_load(re.sub(r"{{\s*(\w+)\s*}}", lambda match: str(defaults.get(match[1], "IMAGE")), text))["workflow"]
    tasks = workflow["groups"][0]["tasks"] if multinode else workflow["tasks"]
    assert len(tasks) == count
    assert all(task["credentials"]["hf-token"] == osmo.HF_TOKEN_MOUNT for task in tasks)
    assert "hf-token" not in (ROOT / "scripts/osmo" / filename).read_text()


def test_hf_token_refuses_a_workflow_without_a_credentials_block(monkeypatch, tmp_path):
    workflow = tmp_path / "custom.yaml"
    workflow.write_text("workflow:\n  tasks: []\n")
    monkeypatch.setattr(osmo, "_have", lambda _: True)
    run = Mock()
    monkeypatch.setattr(osmo.subprocess, "run", run)
    with pytest.raises(ValueError, match="--hf_token needs a credentials block"):
        osmo.run_osmo_submit("test", workflow, hf_token=True)
    run.assert_not_called()


def test_hf_token_workflow_copies_have_independent_lifetimes(tmp_path):
    workflow = tmp_path / "custom.yaml"
    workflow.write_text("credentials:\n  wandb: /tmp/wandb\n")
    first = osmo._with_hf_token(workflow)
    second = osmo._with_hf_token(workflow)
    try:
        assert first != second
        first.unlink()
        assert second.read_text().count("hf-token:") == 1
        assert second.parent == workflow.parent
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)
