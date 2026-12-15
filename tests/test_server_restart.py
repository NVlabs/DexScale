"""Server replacement must fence submissions and prove a new, ready boot."""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.server import run_restart
from dex_scale.server.server import DexScaleServer
from dex_scale.server.http_api import DexScaleServerHTTPAPI
from dex_scale.server.worker_pool_manager import WorkerPoolManager


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr("dex_scale.server.restart.repo_sha", lambda *args, **kwargs: "revision")
    server = Mock(spec=DexScaleServer)
    server.shutdown_requested = threading.Event()
    server.get_worker_pool_status.return_value = {"gpu_pools": {}}
    api = DexScaleServerHTTPAPI(server, restart_command=["python", "-m", "dex_scale", "serve"])
    api.restart.ready = True
    return api


def payload():
    return {"operation_id": str(uuid4()), "expected_revision": "revision"}


def test_acceptance_fences_mutations_and_wakes_owner_after_response(api):
    client = api.app.test_client()
    body = payload()
    response = client.post("/server/restart", json=body)
    assert response.status_code == 202
    assert not api.dex_server.shutdown_requested.is_set()
    assert client.post("/pool/start").status_code == 409
    assert client.get("/server/lifecycle").json["ready"] is False
    assert client.post("/server/restart", json=body).status_code == 202
    assert client.post("/server/restart", json=payload()).status_code == 409
    response.close()
    assert api.dex_server.shutdown_requested.is_set()


@pytest.mark.parametrize("body", [None, [], {}, {"operation_id": 3}, {"operation_id": "bad"}])
def test_malformed_restart_is_not_accepted(api, body):
    assert api.app.test_client().post("/server/restart", json=body).status_code == 400
    assert api.restart.pending is None


@pytest.mark.parametrize("reason", ["startup", "mutation", "shutdown", "embedded", "revision", "job"])
def test_restart_preconditions(api, reason):
    body = payload()
    if reason == "startup":
        api.restart.ready = False
    elif reason == "mutation":
        api.restart.mutations = 1
    elif reason == "shutdown":
        api.dex_server.shutdown_requested.set()
    elif reason == "embedded":
        api.restart.command = None
    elif reason == "revision":
        body["expected_revision"] = "other"
    elif reason == "job":
        api.dex_server.assert_restart_idle.side_effect = ValueError("Job active")
    assert api.app.test_client().post("/server/restart", json=body).status_code == 409
    assert api.restart.pending is None


def test_inflight_mutation_prevents_restart(api):
    entered = threading.Event()
    release = threading.Event()

    @api.app.post("/test/mutation")
    def mutation():
        entered.set()
        assert release.wait(5)
        return "ok"

    thread = threading.Thread(target=lambda: api.app.test_client().post("/test/mutation"))
    thread.start()
    try:
        assert entered.wait(5)
        assert api.app.test_client().post("/server/restart", json=payload()).status_code == 409
    finally:
        release.set()
        thread.join(5)
    assert api.restart.mutations == 0
    assert api.app.test_client().post("/server/restart", json=payload()).status_code == 202


def test_duplicate_after_reexec_does_not_stop_replacement(api):
    body = payload()
    api.restart.operation_id = body["operation_id"]
    response = api.app.test_client().post("/server/restart", json=body)
    assert response.status_code == 202
    response.close()
    assert api.restart.pending is None
    assert not api.dex_server.shutdown_requested.is_set()


@pytest.mark.parametrize("busy", ["claim", "script", "orphan", "queue", "busy", "unreachable", "idle"])
def test_idle_check(busy, monkeypatch):
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.Lock()
    server._worker_claims = {0: "pending"} if busy == "claim" else {}
    server.standalone_processes = {"job": Mock(poll=Mock(return_value=None if busy == "script" else 0))}
    server._script_job_tokens = {"job": "token"}
    server.get_worker_claims = Mock()
    server.get_worker_pool_status = Mock(return_value={"gpu_pools": {0: {"workers": [{"port": 1234}]}}})
    server.get_status = Mock(
        return_value=None
        if busy == "unreachable"
        else {
            "status": "idle",
            "is_busy": busy == "busy",
            "queue_size": int(busy == "queue"),
        }
    )
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [1] if busy == "orphan" else [])
    if busy == "idle":
        server.assert_restart_idle()
    else:
        with pytest.raises(ValueError):
            server.assert_restart_idle()


def test_replace_keeps_command_and_checks_worker_exit(api, monkeypatch):
    body = payload()
    api.restart.request(**body)
    execute = Mock()
    monkeypatch.setattr("os.execve", execute)
    api.dex_server.stop_worker_pool.side_effect = RuntimeError("worker still alive")
    with pytest.raises(RuntimeError, match="worker still alive"):
        api.restart.replace()
    execute.assert_not_called()
    api.dex_server.stop_worker_pool.side_effect = None
    api.restart.replace()
    api.dex_server.stop_worker_pool.assert_called_with(verify_exit=True)
    executable, command, env = execute.call_args.args
    assert executable == "python"
    assert command == api.restart.command
    assert env["DEX_SCALE_SERVER_RESTART_ID"] == body["operation_id"]
    assert env["PYTHONPATH"]


def test_strict_pool_stop_retains_worker_when_exit_unconfirmed(monkeypatch):
    pool = WorkerPoolManager()
    pool.configure_pool(0, 1)
    worker = Mock(process=Mock(poll=Mock(return_value=None)))
    pool.gpu_pools[0].workers.append(worker)
    monkeypatch.setattr(pool, "_terminate_worker", Mock())
    with pytest.raises(RuntimeError, match="exit was not confirmed"):
        pool.stop(verify_exit=True)
    assert pool.gpu_pools[0].workers == [worker]


@pytest.mark.parametrize("lost_reply", [False, True])
def test_cli_waits_for_new_boot_and_worker_readiness(lost_reply, monkeypatch):
    monkeypatch.setattr("dex_scale.cluster.commands.server.time.sleep", lambda _: None)
    client = Mock(server="localhost:9000")
    operation = str(uuid4())
    monkeypatch.setattr("dex_scale.cluster.commands.server.uuid4", lambda: operation)
    before = {"instance": "old", "disk_revision": "new", "restart_supported": True, "ready": True}
    after = {"instance": "new", "revision": "new", "operation_id": operation, "ready": False}
    client.server_lifecycle.side_effect = [before, before, after, dict(after, ready=True)]
    if lost_reply:
        client.server_restart.side_effect = DexScaleClientError("Lost response", client.server)
    assert run_restart(client, 2, None) == 0
    client.server_restart.assert_called_once_with(operation, "new")


@pytest.mark.parametrize("field,value", [("revision", "wrong"), ("operation_id", "other")])
def test_cli_rejects_wrong_replacement(field, value, monkeypatch):
    operation = str(uuid4())
    monkeypatch.setattr("dex_scale.cluster.commands.server.uuid4", lambda: operation)
    client = Mock(server="localhost:9000")
    after = {"instance": "new", "revision": "new", "operation_id": operation, "ready": True}
    after[field] = value
    client.server_lifecycle.side_effect = [
        {"instance": "old", "disk_revision": "new", "restart_supported": True},
        after,
    ]
    with pytest.raises(DexScaleClientError):
        run_restart(client, 2, None)


@pytest.mark.parametrize("warm", [False, True])
def test_real_serve_reexec_rebinds_port_and_keeps_pid(tmp_path, warm):
    if warm:
        pytest.importorskip("torch")
    with socket.socket() as listener:
        listener.bind(("", 0))
        port = listener.getsockname()[1]
    helper = Path(__file__).parent / "helpers" / "server_restart_owner.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with (tmp_path / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(helper),
                "--gpus",
                "0:0",
                *([] if warm else ["--cold_learners"]),
                "--http_port",
                str(port),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        client = DexScaleClient(f"127.0.0.1:{port}", timeout=1)
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                assert process.poll() is None
                try:
                    if client.server_lifecycle()["ready"]:
                        break
                except DexScaleClientError:
                    pass
                time.sleep(0.1)
            else:
                pytest.fail("Server did not become ready")
            old = client.server_lifecycle()
            assert run_restart(client, 45, None) == 0
            new = client.server_lifecycle()
            assert old["instance"] != new["instance"]
            assert process.poll() is None  # exec preserves the supervised process.
            assert new["revision"] == old["disk_revision"]
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            log.seek(0)
            print(log.read())


def test_lifecycle_bypasses_dashboard_revision_cache(api, monkeypatch):
    assert api.restart.revisions()['disk_revision'] == 'revision'
    monkeypatch.setattr('dex_scale.server.restart.repo_sha', lambda *a, **kw: 'updated')
    status = api.restart.status()
    assert status['disk_revision'] == 'updated'
    assert api.restart.request(str(uuid4()), status['disk_revision']) == 'updated'
