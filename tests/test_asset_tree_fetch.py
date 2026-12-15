"""Every launch fetches the experiment's asset trees on every server before anything starts."""

import threading
import traceback
from pathlib import Path
from unittest.mock import patch

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import osmo, setup
from dex_scale.cluster.config import ExperimentConfig, NodeConfig

ROOTS = {
    "robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1",
    "backgrounds": "hf://datasets/o/assets@" + "b" * 40 + "/textures/backgrounds/v2",
}
MODULE = "dex_scale.runners.fetch_asset_trees"


@pytest.mark.parametrize("scheme", ["s3", "swift", "unknown"])
def test_unsupported_store_hint_names_the_supported_root(scheme: str) -> None:
    from dex_scale.utils.asset_trees import asset_tree_fetch_context

    hint = asset_tree_fetch_context(f"{scheme}://bucket/tree/v1")
    assert "only commit-pinned hf:// roots" in hint
    assert "credential" not in hint.lower()


def test_fetch_failure_names_its_root(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.runners import fetch_asset_trees

    def unavailable(root: str) -> Path:
        raise OSError("store unavailable")

    monkeypatch.setattr(fetch_asset_trees, "fetch_asset_tree", unavailable)
    with pytest.raises(RuntimeError, match="failed to fetch asset tree") as failure:
        fetch_asset_trees.main([ROOTS["robot"]])
    assert ROOTS["robot"] in str(failure.value)
    assert isinstance(failure.value.__cause__, OSError)
    assert str(failure.value.__cause__) == "store unavailable"


@pytest.mark.parametrize(
    "root", ["s3://user:SECRET@bucket/tree/v1", "s3://bucket/tree/v1?token=SECRET", "s3://bucket/tree/v1#SECRET"]
)
def test_invalid_fetch_root_does_not_repeat_credentials(root: str) -> None:
    from dex_scale.runners import fetch_asset_trees

    with pytest.raises(ValueError) as failure:
        fetch_asset_trees.main([root])
    assert "SECRET" not in "".join(traceback.format_exception(failure.value))


def _config(asset_trees=ROOTS):
    return ExperimentConfig(
        name="exp",
        tasks=["Task"],
        asset_trees=asset_trees,
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=64,
            learner_batch_slots=64,
            replay_buffer={"capacity_slots": 128},
        ),
    )


class _Log(list):
    refused: set


@pytest.fixture
def events(monkeypatch):
    log = _Log()
    refused = set()

    class Client:
        def __init__(self, server, timeout):
            self.server = server

        def run_script(self, script_path, args, name):
            log.append(("submit", self.server, script_path, tuple(args), name))
            if self.server in refused:
                return {"status": "error", "message": "Module not found"}
            return {"status": "success", "process": {"name": name, "job_id": f"job-{name}"}}

        def script_status(self, name):
            return {"status": "success", "script": {"name": name, "job_id": f"job-{name}", "running": False}}

        def stop_script(self, name, *, job_id):
            log.append(("stop", self.server, name, job_id))
            return {"status": "success"}

    def wait(client, name, *, max_wait, on_progress):
        log.append(("wait", client.server, name))
        return {"job_id": f"job-{name}", "running": False, "return_code": 1 if name == "asset_trees_run_1" else 0}

    monkeypatch.setattr(setup, "DexScaleClient", Client)
    monkeypatch.setattr(osmo, "wait_for_script", wait)
    log.refused = refused
    return log


def test_every_server_runs_one_fetch_submitted_before_any_is_awaited(events):
    with pytest.raises(DexScaleClientError, match="dex_scale logs asset_trees_run_1 --servers node-b:2"):
        setup.fetch_asset_trees(_config(), ["node-a:1", "node-b:2"], "run")
    roots = tuple(sorted(ROOTS.values()))
    assert events[:2] == [
        ("submit", "node-a:1", MODULE, roots, "asset_trees_run_0"),
        ("submit", "node-b:2", MODULE, roots, "asset_trees_run_1"),
    ]
    # The failure stops both jobs by identity, after their parents exited, to reap any descendants.
    assert sorted(events[2:]) == [
        ("stop", "node-a:1", "asset_trees_run_0", "job-asset_trees_run_0"),
        ("stop", "node-b:2", "asset_trees_run_1", "job-asset_trees_run_1"),
        ("wait", "node-a:1", "asset_trees_run_0"),
        ("wait", "node-b:2", "asset_trees_run_1"),
    ]


def test_a_refused_fetch_fails_the_launch_without_waiting(events):
    events.refused.add("node-a:1")
    with pytest.raises(DexScaleClientError, match="was not started: Module not found"):
        setup.fetch_asset_trees(_config(), ["node-a:1"], "run")
    assert [event[0] for event in events] == ["submit"]


def test_an_experiment_without_trees_contacts_no_server(events):
    setup.fetch_asset_trees(_config({}), ["node-a:1"], "run")
    assert events == []


@pytest.mark.parametrize("asset_trees", [[], {"tree": 7}, {7: "root"}])
def test_experiment_rejects_malformed_asset_tree_mappings(
    asset_trees: list[str] | dict[str, int] | dict[int, str],
) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="asset_trees"):
        _config(asset_trees)


def test_the_server_built_command_fetches_with_the_port_flag_it_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The DexScaleServer appends --dex_server_port to every module it runs; the fetch must accept it."""
    from fabrics_sim.utils import robot_trees

    from dex_scale.runners.fetch_asset_trees import main
    from dex_scale.server.server import DexScaleServer

    root = "hf://datasets/test/assets@" + "a" * 40 + "/robots/robot"
    snapshot = tmp_path / "snapshot"
    directory = snapshot / "robots/robot"
    directory.mkdir(parents=True)
    (directory / "robot.urdf").write_bytes(b"<robot name='r'/>\n")

    def download(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> str:
        assert (repo_id, repo_type, revision, allow_patterns) == ("test/assets", "dataset", "a" * 40, "robots/robot/*")
        return str(snapshot)

    monkeypatch.setattr(robot_trees, "snapshot_download", download)
    robot_trees.clear_fetched_trees()

    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.Lock()
    server._cancelled_launches = set()
    server.standalone_processes = {}
    server._script_job_tokens = {}
    server._script_stop_records = {}
    server._script_errors = {}
    server.http_port = 9000
    server.warm_broker = None
    with patch("dex_scale.server.server.subprocess.Popen") as popen, patch("dex_scale.server.server.threading.Thread"):
        popen.return_value.pid = 4242
        server.run_script(MODULE, args=[root], cwd=str(tmp_path), show_output=False)
    command = popen.call_args.args[0]
    assert command[-2:] == ["--dex_server_port", "9000"]
    assert command[1:3] == ["-m", MODULE]
    # Exercise the server's exact CLI arguments through the native download boundary,
    # without fabricating Hugging Face's private cache metadata.
    try:
        main(command[3:])
    finally:
        robot_trees.clear_fetched_trees()
    assert str(directory) in capsys.readouterr().out
    assert (directory / "robot.urdf").read_bytes() == b"<robot name='r'/>\n"


def test_server_fetch_waits_are_concurrent(events, monkeypatch):
    both_waiting = threading.Barrier(2)

    def wait(client, name, *, max_wait, **kwargs):
        both_waiting.wait(timeout=2)
        return {"job_id": f"job-{name}", "running": False, "return_code": 0}

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    setup.fetch_asset_trees(_config(), ["node-a:1", "node-b:2"], "run")


def test_failed_fetch_names_the_configured_trees_and_credentials(events):
    with pytest.raises(DexScaleClientError) as failure:
        setup.fetch_asset_trees(_config(), ["node-a:1", "node-b:2"], "run")
    assert "robot" in str(failure.value)
    assert ROOTS["robot"] in str(failure.value)
    assert "HF_TOKEN" in str(failure.value)


def test_failed_node_does_not_wait_for_another_nodes_fetch(events, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    first_waiting, release = threading.Event(), threading.Event()

    def wait(client, name, *, max_wait, on_progress):
        if client.server == "node-a:1":
            first_waiting.set()
            assert release.wait(5)
            on_progress(0, {"running": True})
        else:
            assert first_waiting.wait(2)
        return {"job_id": f"job-{name}", "running": False, "return_code": 1}

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with ThreadPoolExecutor(max_workers=1) as caller:
        result = caller.submit(setup.fetch_asset_trees, _config(), ["node-a:1", "node-b:2"], "run")
        try:
            with pytest.raises(DexScaleClientError, match="node-b:2"):
                result.result(timeout=2)
        finally:
            release.set()


def test_fetch_submission_http_failure_keeps_status_and_names_credentials(events, monkeypatch):
    def refuse(*args, **kwargs):
        raise DexScaleClientError("module unavailable", "node-a:1", status_code=409, payload={"reason": "busy"})

    monkeypatch.setattr(setup.DexScaleClient, "run_script", refuse)
    with pytest.raises(DexScaleClientError) as failure:
        setup.fetch_asset_trees(_config(), ["node-a:1"], "run")
    assert "HF_TOKEN" in str(failure.value)
    assert ROOTS["robot"] in str(failure.value)
    assert failure.value.status_code == 409
    assert failure.value.payload == {"reason": "busy"}
