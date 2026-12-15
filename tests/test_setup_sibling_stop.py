"""A failing per-server setup step stops the scripts it started that are still running."""

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import osmo, setup
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.server.http_api import DexScaleServerHTTPAPI

ROOT = "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"


def _config(**overrides) -> ExperimentConfig:
    return ExperimentConfig(
        **{
            "name": "exp",
            "tasks": ["Task"],
            "per_node": NodeConfig(
                rollout_gpus=["cuda:0"],
                learner_gpus=["cuda:1"],
                envs_per_rollout=8,
                learner_batch_slots=64,
                replay_buffer={"capacity_slots": 128},
            ),
            **overrides,
        }
    )


class _Server:
    """One fake DexScaleServer: scripts by name, each ``running`` until stopped or finished."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.scripts: dict[str, dict[str, str | bool | int | None]] = {}
        self.stops: list[tuple[str, str | None]] = []
        self.submitted: dict[str, tuple[str, list[str]]] = {}
        self.refuse_submit = False
        self.submit_error: BaseException | None = None
        self.stop_error: DexScaleClientError | None = None
        self.status_replies: dict[str, dict] = {}
        self.stop_receipt: dict = {}
        self.receipt_reads: list[tuple[str, str]] = []


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> dict[str, _Server]:
    servers = {name: _Server(name) for name in ("node-a:1", "node-b:2", "node-c:3")}

    class Client:
        def __init__(self, server: str, timeout: float) -> None:
            self.server = servers[server]

        def run_script(self, script_path: str, args: list[str], name: str, **kwargs) -> dict:
            if self.server.submit_error is not None:
                raise self.server.submit_error
            if self.server.refuse_submit:
                return {"status": "error", "message": "busy"}
            job_id = f"job-{name}"
            self.server.submitted[name] = (script_path, args)
            self.server.scripts[name] = {"name": name, "job_id": job_id, "running": True, "return_code": None}
            return {"status": "success", "process": dict(self.server.scripts[name])}

        def script_status(self, name: str) -> dict:
            if name in self.server.status_replies:
                return self.server.status_replies[name]
            return {"status": "success", "script": dict(self.server.scripts[name])}

        def stop_script(self, name: str, *, job_id: str | None = None) -> dict:
            self.server.stops.append((name, job_id))
            if job_id is not None and self.server.scripts[name]["job_id"] != job_id:
                raise DexScaleClientError("different job", self.server.name, status_code=409)
            if self.server.stop_error is not None:
                raise self.server.stop_error
            self.server.scripts[name].update(running=False, return_code=-15)
            return {"status": "success"}

        def script_stop_status(self, name: str, job_id: str, *, timeout: float) -> dict:
            self.server.receipt_reads.append((name, job_id))
            return self.server.stop_receipt

    monkeypatch.setattr(setup, "DexScaleClient", Client)
    return servers


def _git_config() -> ExperimentConfig:
    return _config(deps=[Dep(path="/workspace/repo", repo="org/repo", branch="main")])


def _finish(server: _Server, name: str, code: int) -> dict[str, str | bool | int | None]:
    server.scripts[name].update(running=False, return_code=code)
    return dict(server.scripts[name])


def _wait_until_cancelled(on_progress: Callable[[float, dict[str, bool]], None]) -> None:
    while True:  # a running fetch polls until the failing launch cancels its monitor
        on_progress(0.0, {"running": True})
        time.sleep(0.01)


def test_a_failed_fetch_stops_the_fetch_still_running_on_the_other_server(cluster, monkeypatch, capsys):
    def wait(client, name, *, max_wait, on_progress):
        if client.server.name == "node-b:2":
            return _finish(client.server, name, 1)
        _wait_until_cancelled(on_progress)

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]
    # Its parent exited, but the server still reaps the job's descendants by its identity.
    assert cluster["node-b:2"].stops == [("asset_trees_run_1", "job-asset_trees_run_1")]
    out = capsys.readouterr().out
    assert "asset_trees_run_0: stopped\n" in out
    assert "asset_trees_run_1: stopped (parent had exited)" in out


def test_a_name_reused_by_another_job_is_left_alone(cluster, monkeypatch, capsys):
    cluster["node-a:1"].status_replies["asset_trees_run_0"] = {
        "status": "success",
        "script": {"name": "asset_trees_run_0", "job_id": "job-later", "running": True, "return_code": None},
    }
    _fail_on_node_b(monkeypatch)
    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == []
    assert "asset_trees_run_0: now another job's name; left alone" in capsys.readouterr().out


def test_a_name_reused_after_the_status_read_refuses_the_fenced_stop(cluster, monkeypatch, capsys):
    def wait(client, name, **kwargs):
        client.server.status_replies[name] = {"script": dict(client.server.scripts[name])}
        client.server.scripts[name]["job_id"] = "job-later"
        raise KeyboardInterrupt

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(KeyboardInterrupt):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1"], "run")
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]
    assert cluster["node-a:1"].scripts["asset_trees_run_0"]["running"] is True
    assert cluster["node-a:1"].receipt_reads == []
    assert "stop unconfirmed ([node-a:1] different job)" in capsys.readouterr().out


@pytest.mark.parametrize("confirmed", [False, True])
def test_a_lost_stop_reply_reads_the_receipt_without_retrying(cluster, monkeypatch, capsys, confirmed):
    name, job_id = "asset_trees_run_0", "job-asset_trees_run_0"
    cluster["node-a:1"].stop_error = DexScaleClientError("reply lost", "node-a:1")
    cluster["node-a:1"].stop_receipt = {"confirmed": confirmed, "job_id": job_id}
    monkeypatch.setattr("dex_scale.cluster.commands.stop._STOP_CONFIRM_TIMEOUT_S", 0)
    _fail_on_node_b(monkeypatch)

    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")

    assert cluster["node-a:1"].stops == [(name, job_id)]
    assert cluster["node-a:1"].receipt_reads == [(name, job_id)]
    output = capsys.readouterr().out
    if confirmed:
        assert "cleanup confirmed after lost/delayed reply" in output
    else:
        assert "stop unconfirmed ([node-a:1] reply lost)" in output
        assert f"{name}: stopped" not in output


def test_cleanup_contacts_other_servers_while_one_stop_waits(monkeypatch):
    other_started = threading.Event()
    first = Mock(server="node-a:1")
    second = Mock(server="node-b:2")
    for client in (first, second):
        client.script_status.return_value = {"script": {"job_id": "job", "running": True}}

    def stop_first(*args, **kwargs) -> dict[str, str]:
        assert other_started.wait(1), "another server's cleanup waited behind a blocked stop"
        return {"status": "success"}

    def stop_second(*args, **kwargs) -> dict[str, str]:
        other_started.set()
        return {"status": "success"}

    first.stop_script.side_effect = stop_first
    second.stop_script.side_effect = stop_second
    setup._stop_started_scripts([(first, first.server, "fetch", "job"), (second, second.server, "fetch", "job")])
    first.stop_script.assert_called_once_with("fetch", job_id="job")
    second.stop_script.assert_called_once_with("fetch", job_id="job")


def test_a_result_read_from_a_later_job_under_the_same_name_fails_the_fetch(cluster, monkeypatch):
    def wait(client, name, **kwargs):
        client.server.scripts[name].update(job_id="job-later", running=False, return_code=0)
        return dict(client.server.scripts[name])

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(DexScaleClientError, match="now belongs to job job-later"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1"], "run")


def test_a_refused_submission_stops_the_fetches_already_started(cluster, monkeypatch):
    cluster["node-b:2"].refuse_submit = True
    monkeypatch.setattr(osmo, "wait_for_script", pytest.fail)
    with pytest.raises(DexScaleClientError, match="was not started: busy"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]


def test_successful_fetches_stop_nothing(cluster, monkeypatch):
    monkeypatch.setattr(osmo, "wait_for_script", lambda client, name, **kwargs: _finish(client.server, name, 0))
    setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == cluster["node-b:2"].stops == []


def test_an_unconfirmed_stop_is_reported_and_the_step_still_fails(cluster, monkeypatch, capsys):
    cluster["node-a:1"].stop_error = DexScaleClientError("different job", "node-a:1", status_code=409)

    def wait(client, name, *, max_wait, on_progress):
        if client.server.name == "node-b:2":
            return _finish(client.server, name, 1)
        _wait_until_cancelled(on_progress)

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    out = capsys.readouterr().out
    assert "asset_trees_run_0: stop unconfirmed ([node-a:1] different job)" in out
    assert "asset_trees_run_0: stopped" not in out


def _real_status_reply(server_status: Mock) -> dict:
    """What ``GET /scripts/<name>`` answers when the server's lookup behaves like ``server_status``."""
    server = Mock()
    server.get_script_status = server_status
    response = DexScaleServerHTTPAPI(server).app.test_client().get("/scripts/asset_trees_run_0")
    assert response.status_code == 200
    return response.json


def _fail_on_node_b(monkeypatch: pytest.MonkeyPatch) -> None:
    def wait(client, name, *, max_wait, on_progress):
        if client.server.name == "node-b:2":
            return _finish(client.server, name, 1)
        _wait_until_cancelled(on_progress)

    monkeypatch.setattr(osmo, "wait_for_script", wait)


def test_a_sibling_the_server_no_longer_holds_is_skipped_and_the_rest_are_stopped(cluster, monkeypatch, capsys):
    cluster["node-a:1"].status_replies["asset_trees_run_0"] = _real_status_reply(Mock(return_value=None))
    _fail_on_node_b(monkeypatch)
    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2", "node-c:3"], "run")
    assert "asset_trees_run_0: no longer on the server" in capsys.readouterr().out
    assert cluster["node-a:1"].stops == []
    assert cluster["node-c:3"].stops == [("asset_trees_run_2", "job-asset_trees_run_2")]


def test_a_sibling_whose_status_the_server_cannot_read_is_stopped(cluster, monkeypatch, capsys):
    reply = _real_status_reply(Mock(side_effect=RuntimeError("registry locked")))
    assert "script" not in reply
    cluster["node-a:1"].status_replies["asset_trees_run_0"] = reply
    _fail_on_node_b(monkeypatch)
    with pytest.raises(DexScaleClientError, match="exit code 1"):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert "asset_trees_run_0: status unreadable (registry locked); stopping it" in capsys.readouterr().out
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (TimeoutError("script still running"), DexScaleClientError),
        (KeyboardInterrupt(), KeyboardInterrupt),
        (ConnectionResetError("status read lost"), ConnectionResetError),
    ],
)
def test_a_failed_git_setup_wait_leaves_the_checkout_to_finish(cluster, monkeypatch, failure, expected):
    def wait(client, name, *, poll_interval):
        raise failure

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(expected):
        setup.run_setup(_git_config(), ["node-a:1"])
    assert cluster["node-a:1"].stops == []
    assert cluster["node-a:1"].scripts["cluster_setup_exp_0"]["running"]


def test_an_interrupt_while_fetches_run_stops_them(cluster, monkeypatch):
    def wait(client, name, *, max_wait, on_progress):
        if client.server.name == "node-b:2":
            raise KeyboardInterrupt
        _wait_until_cancelled(on_progress)

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(KeyboardInterrupt):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]
    assert cluster["node-b:2"].stops == [("asset_trees_run_1", "job-asset_trees_run_1")]


def test_an_interrupt_during_fetch_submission_stops_the_fetches_already_started(cluster, monkeypatch):
    cluster["node-b:2"].submit_error = KeyboardInterrupt()
    monkeypatch.setattr(osmo, "wait_for_script", pytest.fail)
    with pytest.raises(KeyboardInterrupt):
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1", "node-b:2"], "run")
    assert cluster["node-a:1"].stops == [("asset_trees_run_0", "job-asset_trees_run_0")]


@pytest.fixture
def two_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = [
        SimpleNamespace(name=name, uri=f"s3://bucket/{name}", target="/data", symlink_subpath=None, symlink_to=None)
        for name in ("ds", "ds2")
    ]
    monkeypatch.setattr(ExperimentConfig, "all_osmo_datasets", lambda self: datasets)


def test_a_failed_dataset_download_fails_setup_and_stops_the_other_download(cluster, two_datasets, monkeypatch):
    def wait(client, name, *, max_wait, on_progress):
        assert max_wait is None
        if name == "osmo_dataset_ds2_1":
            return _finish(client.server, name, 1)
        _wait_until_cancelled(on_progress)

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(DexScaleClientError, match="osmo_dataset_ds2_1' failed"):
        setup._provision_osmo_datasets(_config(), ["node-a:1"])
    assert cluster["node-a:1"].stops == [
        ("osmo_dataset_ds_0", "job-osmo_dataset_ds_0"),
        ("osmo_dataset_ds2_1", "job-osmo_dataset_ds2_1"),
    ]


def test_a_refused_dataset_download_stops_the_downloads_already_started(cluster, two_datasets, monkeypatch):
    cluster["node-b:2"].refuse_submit = True
    monkeypatch.setattr(osmo, "wait_for_script", pytest.fail)
    with pytest.raises(DexScaleClientError, match="ds download was not started: busy"):
        setup._provision_osmo_datasets(_config(), ["node-a:1", "node-b:2"])
    assert cluster["node-a:1"].stops == [
        ("osmo_dataset_ds_0", "job-osmo_dataset_ds_0"),
        ("osmo_dataset_ds2_1", "job-osmo_dataset_ds2_1"),
    ]


@pytest.mark.parametrize("status_code", [None, 502])
def test_an_unconfirmed_dataset_submission_is_named_and_the_started_downloads_stopped(
    cluster, two_datasets, monkeypatch, status_code
):
    cluster["node-b:2"].submit_error = DexScaleClientError("Request timed out", "node-b:2", status_code)
    monkeypatch.setattr(osmo, "wait_for_script", pytest.fail)
    with pytest.raises(DexScaleClientError) as raised:
        setup._provision_osmo_datasets(_config(), ["node-a:1", "node-b:2"])
    assert "OSMO dataset ds: submission of osmo_dataset_ds_1000 unconfirmed" in str(raised.value)
    assert "dex_scale logs osmo_dataset_ds_1000 --servers node-b:2" in str(raised.value)
    assert raised.value.status_code == status_code
    assert cluster["node-a:1"].stops == [
        ("osmo_dataset_ds_0", "job-osmo_dataset_ds_0"),
        ("osmo_dataset_ds2_1", "job-osmo_dataset_ds2_1"),
    ]


def test_a_dataset_submission_refused_with_a_client_error_is_reported_as_is(cluster, two_datasets, monkeypatch):
    cluster["node-a:1"].submit_error = DexScaleClientError("Script already running", "node-a:1", 409)
    monkeypatch.setattr(osmo, "wait_for_script", pytest.fail)
    with pytest.raises(DexScaleClientError, match=r"^\[node-a:1\] Script already running$"):
        setup._provision_osmo_datasets(_config(), ["node-a:1"])


def test_a_timed_out_dataset_download_fails_setup_and_is_stopped(cluster, two_datasets, monkeypatch):
    other_finished = threading.Event()

    def wait(client, name, *, max_wait, on_progress):
        assert max_wait is None
        if name == "osmo_dataset_ds_0":
            assert other_finished.wait(5)
            raise TimeoutError(f"script {name!r} still running")
        status = _finish(client.server, name, 0)
        other_finished.set()
        return status

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    with pytest.raises(DexScaleClientError, match="still running"):
        setup._provision_osmo_datasets(_config(), ["node-a:1"])
    assert cluster["node-a:1"].stops == [
        ("osmo_dataset_ds_0", "job-osmo_dataset_ds_0"),
        ("osmo_dataset_ds2_1", "job-osmo_dataset_ds2_1"),
    ]


def test_successful_dataset_downloads_stop_nothing(cluster, two_datasets, monkeypatch):
    monkeypatch.setattr(osmo, "wait_for_script", lambda client, name, **kwargs: _finish(client.server, name, 0))
    setup._provision_osmo_datasets(_config(), ["node-a:1", "node-b:2"])
    assert cluster["node-a:1"].stops == cluster["node-b:2"].stops == []
    assert cluster["node-b:2"].submitted["osmo_dataset_ds2_1001"] == (
        "dex_scale.runners.download_osmo_data",
        ["ds2", "--uri", "s3://bucket/ds2", "--target", "/data"],
    )


def _declare(monkeypatch: pytest.MonkeyPatch, *datasets: dict[str, str | None]) -> None:
    declared = [
        SimpleNamespace(**{"target": "/data", "symlink_subpath": None, "symlink_to": None, **dataset})
        for dataset in datasets
    ]
    monkeypatch.setattr(ExperimentConfig, "all_osmo_datasets", lambda self: declared)


def test_accepted_git_setup_on_a_legacy_server_is_not_reported_refused(monkeypatch):
    client = Mock()
    name = "cluster_setup_exp_0"
    client.run_script.return_value = {"status": "success", "process": {"name": name, "running": True}}
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: client)
    wait = Mock(return_value={"name": name, "running": False, "return_code": 0})
    monkeypatch.setattr(osmo, "wait_for_script", wait)
    setup.run_setup(_git_config(), ["node-a:1"])
    wait.assert_called_once_with(client, name, poll_interval=1.0)


@pytest.mark.parametrize("return_code", [0, 1])
def test_legacy_fetch_is_monitored_but_never_stopped_by_name(monkeypatch, capsys, return_code):
    client = Mock()
    name = "asset_trees_run_0"
    client.run_script.return_value = {"status": "success", "process": {"name": name, "running": True}}
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: client)
    wait = Mock(return_value={"name": name, "running": False, "return_code": return_code})
    monkeypatch.setattr(osmo, "wait_for_script", wait)
    if return_code:
        with pytest.raises(DexScaleClientError, match="exit code 1"):
            setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1"], "run")
    else:
        setup.fetch_asset_trees(_config(asset_trees={"robot": ROOT}), ["node-a:1"], "run")
    wait.assert_called_once()
    client.stop_script.assert_not_called()
    assert "automatic cleanup unavailable" in capsys.readouterr().out


def test_dataset_download_may_run_longer_than_thirty_minutes(monkeypatch):
    _declare(monkeypatch, {"name": "ds", "uri": "s3://bucket/ds"})
    client = Mock(server="node-a:1")
    process = {"name": "osmo_dataset_ds_0", "job_id": "job-ds", "running": True}
    client.run_script.return_value = {"status": "success", "process": process}
    client.script_status.side_effect = [
        {"script": process},
        {"script": {**process, "running": False, "return_code": 0}},
    ]
    client.script_logs.return_value = {"lines": []}
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: client)
    times = iter([0.0, 1900.0, 1901.0])
    monkeypatch.setattr("time.monotonic", lambda: next(times))
    monkeypatch.setattr("time.sleep", lambda _: None)
    setup._provision_osmo_datasets(_config(), ["node-a:1"])
    client.stop_script.assert_not_called()
    assert client.script_status.call_count == 2


def test_legacy_dataset_download_is_monitored_without_a_job_id(monkeypatch, capsys):
    _declare(monkeypatch, {"name": "ds", "uri": "s3://bucket/ds"})
    client = Mock(server="node-a:1")
    process = {"name": "osmo_dataset_ds_0", "running": True}
    client.run_script.return_value = {"status": "success", "process": process}
    client.script_status.return_value = {"script": {**process, "running": False, "return_code": 0}}
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: client)
    setup._provision_osmo_datasets(_config(), ["node-a:1"])
    client.stop_script.assert_not_called()
    client.script_status.assert_called_once()
    assert "automatic cleanup unavailable" in capsys.readouterr().out


def test_dataset_progress_labels_an_unreachable_status_without_reading_logs(monkeypatch, capsys):
    _declare(monkeypatch, {"name": "ds", "uri": "s3://bucket/ds"})
    client = Mock(server="node-a:1")
    process = {"name": "osmo_dataset_ds_0", "job_id": "job-ds", "running": True}
    client.run_script.return_value = {"status": "success", "process": process}
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: client)

    def wait(client, name, *, max_wait, on_progress):
        on_progress(20, {"running": None, "unreachable": True})
        return {**process, "running": False, "return_code": 0}

    monkeypatch.setattr(osmo, "wait_for_script", wait)
    setup._provision_osmo_datasets(_config(), ["node-a:1"])
    assert "status unreachable; outcome unknown" in capsys.readouterr().out
    client.script_logs.assert_not_called()
