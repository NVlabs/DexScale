"""Reconcile stop replies against job identity and real cleanup, never just claims."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import requests

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import stop
from dex_scale.server.server import DexScaleServer


def _worker_server():
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.RLock()
    server._worker_claims = {0: "run"}
    server._script_job_tokens = {"run": "job-1"}
    server._script_stop_records = {}
    server._cancelled_launches = set()
    server.standalone_processes = {"run": Mock(pid=99, poll=Mock(return_value=0))}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": 42}]}],
    }
    return server


def _claimable_server():
    server = _worker_server()
    server._idle_ready_worker_gpus = lambda: {0, 1}
    server.get_worker_pool_status = lambda: {"gpu_pools": {
        0: {"workers": [{"is_ready": True, "is_busy": False, "queue_size": 0}]},
    }}
    return server


@pytest.mark.parametrize("during_stop", [
    "confirm", "prune", "release", "duplicate", "late_claim", "foreign_claim", "relaunch",
])
def test_stop_fences_reassignment_until_last_interrupt(monkeypatch, tmp_path, during_stop):
    server = _claimable_server()
    entered, finish = threading.Event(), threading.Event()

    def stop_children(_):
        entered.set()
        assert finish.wait(5)
        return True

    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", stop_children)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    server._worker_idle = Mock(return_value=True)
    server.stop_worker_scripts = Mock(return_value=True)
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    http_client = DexScaleServerHTTPAPI(server).app.test_client()
    spawn = Mock(side_effect=AssertionError("must not spawn during stop"))
    monkeypatch.setattr("dex_scale.server.server.subprocess.Popen", spawn)
    script = tmp_path / "job.sh"
    script.write_text("exit 0\n")
    with ThreadPoolExecutor(max_workers=2) as executor:
        stopping = executor.submit(server.stop_script, "run")
        assert entered.wait(5)
        try:
            if during_stop == "confirm":
                assert not server.script_stop_status("run", "job-1")["confirmed"]
                server._worker_idle.assert_not_called()
            elif during_stop == "prune":
                assert server.get_worker_claims() == {0: "run"}
            elif during_stop == "release":
                response = http_client.post(
                    "/workers/release", json={"job_name": "run"},
                )
                assert response.status_code == 409
                assert "run" in response.json["message"]
                assert "cleanup" in response.json["message"]
                assert "pool restart" in response.json["message"]
                assert server._worker_claims == {0: "run"}
            elif during_stop == "duplicate":
                assert executor.submit(server.stop_script, "run").result(timeout=1) is False
            elif during_stop == "late_claim":
                assert server.claim_workers([1], "run")["claimed"] == []
            elif during_stop == "foreign_claim":
                # Retain the receipt's reservation even if an earlier caller
                # cleared the map before discovering cleanup was incomplete.
                server._worker_claims.clear()
                assert server.claim_workers([0], "other")["claimed"] == []
            elif during_stop == "relaunch":
                assert server.run_script(script, name="run", shell=True, cwd=tmp_path) is None
                spawn.assert_not_called()
            else:
                raise AssertionError(during_stop)
        finally:
            finish.set()
        assert stopping.result(timeout=5)
    server.stop_worker_scripts.assert_called_once()
    assert server.claim_workers([0], "new-job")["claimed"] == [0]


def test_auto_release_rechecks_stop_started_during_worker_probe(monkeypatch):
    server = _claimable_server()
    checking, checked, stopping, stopped = (threading.Event() for _ in range(4))

    def pool_status():
        checking.set()
        assert checked.wait(5)
        return {"gpu_pools": {0: {"workers": [
            {"is_ready": True, "is_busy": False, "queue_size": 0},
        ]}}}

    def stop_children(_):
        stopping.set()
        assert stopped.wait(5)
        return True

    server.get_worker_pool_status = pool_status
    server.stop_worker_scripts = Mock(return_value=True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", stop_children)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = executor.submit(server.get_worker_claims)
        assert checking.wait(5)
        stop_job = executor.submit(server.stop_script, "run")
        assert stopping.wait(5)
        try:
            checked.set()
            assert claims.result(timeout=5) == {0: "run"}
        finally:
            stopped.set()
        assert stop_job.result(timeout=5)


def test_submission_rechecks_stop_after_command_preparation(monkeypatch, tmp_path):
    server = _claimable_server()
    server.http_port = 9000
    server.standalone_processes.clear()
    server._script_job_tokens.clear()
    prepared, proceed = threading.Event(), threading.Event()

    def prepare_token():
        prepared.set()
        assert proceed.wait(5)
        return Mock(hex="new-job")

    monkeypatch.setattr("dex_scale.server.server.uuid4", prepare_token)
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: False)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    spawn = Mock(side_effect=AssertionError("must not spawn during stop"))
    monkeypatch.setattr("dex_scale.server.server.subprocess.Popen", spawn)
    script = tmp_path / "job.sh"
    script.write_text("exit 0\n")
    with ThreadPoolExecutor(max_workers=1) as executor:
        launching = executor.submit(server.run_script, script, name="run", shell=True, cwd=tmp_path)
        assert prepared.wait(5)
        server.standalone_processes["run_rank0"] = Mock(pid=98, poll=Mock(return_value=0))
        server._script_job_tokens["run_rank0"] = "old-rank"
        try:
            assert not server.stop_script("run_rank0")
        finally:
            proceed.set()
        assert launching.result(timeout=5) is None
    spawn.assert_not_called()


def test_stopping_rank_fences_siblings_but_not_prefix_neighbors(monkeypatch):
    server = _claimable_server()
    server.standalone_processes["run_rank0"] = server.standalone_processes.pop("run")
    server._script_job_tokens["run_rank0"] = server._script_job_tokens.pop("run")
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: False)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    assert not server.stop_script("run_rank0")
    assert server.claim_workers([1], "run")["claimed"] == []
    assert server.claim_workers([1], "run_rank1")["claimed"] == []
    assert server.claim_workers([1], "run_ranked")["claimed"] == [1]


@pytest.mark.parametrize("worker_exits", [True, False])
def test_pool_recycle_can_retry_finished_stop_without_abandoning_ownership(monkeypatch, worker_exits):
    server = _claimable_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    server.stop_worker_scripts = Mock(return_value=False)

    def recycle():
        if not worker_exits:
            raise RuntimeError("Worker termination was not confirmed")
        # WorkerPool.stop removes a worker only after its process wait succeeds.
        server.worker_pool.get_status.return_value = {"running": False, "pools": []}
        server.stop_worker_scripts.return_value = True

    def restart():
        assert server._worker_claims == {}
        assert server.standalone_processes == {}
        server.worker_pool.get_status.return_value = {"running": True, "pools": []}

    server.worker_pool.stop.side_effect = recycle
    server.worker_pool.start.side_effect = restart
    if worker_exits:
        server.restart_worker_pool(timeout=0)
        assert server.script_stop_status("run", "job-1")["confirmed"]
        server.worker_pool.start.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="termination was not confirmed"):
            server.restart_worker_pool(timeout=0)
        assert server._worker_claims == {0: "run"}
        assert server._stop_pending("run")
        server.worker_pool.start.assert_not_called()


def _idle(generation="initial"):
    return Mock(json=lambda: {"pid": 42, "is_busy": False, "queue_size": 0,
                             "submission_generation": generation})


def test_idle_without_completed_submission_fence_cannot_release_claim(monkeypatch):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    monkeypatch.setattr(requests, "get", Mock(return_value=_idle()))
    post = Mock(side_effect=requests.Timeout("fence not delivered"))
    monkeypatch.setattr(requests, "post", post)
    assert not server.stop_script("run", timeout=0)
    assert not server.script_stop_status("run", "job-1")["confirmed"]
    assert server._worker_claims == {0: "run"}
    post.assert_called_once()
    # The original request eventually arrives; observation can now settle it.
    target = post.call_args.kwargs["json"]["generation"]
    monkeypatch.setattr(requests, "get", Mock(return_value=_idle(target)))
    assert server.script_stop_status("run", "job-1")["confirmed"]
    post.assert_called_once()


def test_delayed_worker_kill_is_bound_to_the_observed_execution(monkeypatch):
    server = _worker_server()
    old = Mock(json=lambda: {"pid": 42, "is_busy": True, "queue_size": 0,
                            "execution_id": "old-execution", "submission_generation": "initial"})
    generation = "initial"
    responses = iter([old, None])
    monkeypatch.setattr(requests, "get", lambda *a, **kw: next(responses) or _idle(generation))
    pending = []

    def post(url, **kwargs):
        nonlocal generation
        if url.endswith("/fence-submissions"):
            generation = kwargs["json"]["generation"]
            return Mock(json=lambda: {"execution_id": "old-execution"})
        pending.append(kwargs.get("json"))
        raise requests.Timeout("request is still pending at worker")

    monkeypatch.setattr(requests, "post", post)
    assert server.stop_worker_scripts(timeout=1)
    assert pending == [{"execution_id": "old-execution"}]


def test_worker_stop_retries_observation_after_lost_interrupt_reply(monkeypatch):
    server = _worker_server()
    post = Mock(side_effect=requests.Timeout("reply lost"))
    generation = "initial"

    def dispatch(url, **kwargs):
        nonlocal generation
        if url.endswith("/fence-submissions"):
            generation = kwargs["json"]["generation"]
            return Mock(json=lambda: {"execution_id": "old"})
        return post(url, **kwargs)

    monkeypatch.setattr(requests, "post", dispatch)
    running = Mock(json=lambda: {"pid": 42, "is_busy": True, "queue_size": 0,
                                "execution_id": "old", "submission_generation": "initial"})
    replies = iter([running, requests.Timeout("busy"), None])

    def get(*args, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply or _idle(generation)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr("dex_scale.server.server.time.sleep", lambda _: None)
    assert server.stop_worker_scripts(timeout=1)
    assert post.call_count == 1


@pytest.mark.parametrize("blocker", ["descendant", "worker"])
def test_cleanup_status_waits_for_actual_owned_processes_and_worker_idle(monkeypatch, blocker):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: False)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    assert not server.stop_script("run")
    descendants = Mock(return_value=[object()] if blocker == "descendant" else [])
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", descendants)
    busy = Mock(json=lambda: {"pid": 42, "is_busy": True, "queue_size": 0})
    monkeypatch.setattr(requests, "get", Mock(return_value=busy))
    assert server.script_stop_status("run", "job-1")["confirmed"] is False
    assert server._worker_claims == {0: "run"}
    descendants.return_value = []
    monkeypatch.setattr(requests, "get", Mock(return_value=_idle()))
    # Descendant cleanup failed before the fence was attempted. Idle alone
    # cannot confirm that delayed submissions have been invalidated.
    assert server.script_stop_status("run", "job-1")["confirmed"] is False
    server._script_stop_records["run"].workers[0]["stop_generation"] = "initial"
    assert server.script_stop_status("run", "job-1")["confirmed"] is True
    assert "run" not in server.standalone_processes
    assert server.script_stop_status("run", "job-1")["confirmed"] is True
    assert server.script_stop_status("run", "other")["confirmed"] is False


def test_old_stop_receipt_cannot_confirm_reused_name(monkeypatch):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    server.stop_worker_scripts = Mock(return_value=True)
    assert server.stop_script("run")
    server.standalone_processes["run"] = Mock(poll=Mock(return_value=None))
    server._script_job_tokens["run"] = "job-2"
    assert server.script_stop_status("run", "job-1")["confirmed"] is False
    assert not server.stop_script("run", expected_job_id="job-1")
    server.standalone_processes["run"].terminate.assert_not_called()


@pytest.mark.parametrize("lost_reply", [True, False])
def test_cli_reconciles_delayed_cleanup_without_resending_delete(monkeypatch, lost_reply):
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": "run", "job_id": "job-1"}]}
    if lost_reply:
        client.stop_script.side_effect = DexScaleClientError("timeout", "node:9000")
    else:
        client.stop_script.side_effect = DexScaleClientError("cleanup ongoing", "node:9000", 500)
    client.script_stop_status.side_effect = [
        {"confirmed": False, "message": "worker busy"}, {"confirmed": True, "job_id": "job-1"},
    ]
    client.release_workers.return_value = {"status": "success"}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    monkeypatch.setattr(stop.time, "sleep", lambda _: None)
    assert stop.run_stop("run", ["node:9000"]) == 0
    client.stop_script.assert_called_once_with("run", job_id="job-1")
    client.release_workers.assert_not_called()


def test_cli_does_not_use_empty_claims_or_an_unknown_receipt_as_proof(monkeypatch):
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": "run", "job_id": "job-1"}]}
    client.stop_script.side_effect = DexScaleClientError("timeout", "node:9000")
    client.script_stop_status.return_value = {"confirmed": False, "message": "unknown stop"}
    client.worker_claims.return_value = {}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    monkeypatch.setattr(stop, "_STOP_CONFIRM_TIMEOUT_S", 0)
    assert stop.run_stop("run", ["node:9000"]) == 1
    client.release_workers.assert_not_called()


def test_cli_explicit_refusal_is_not_retried(monkeypatch):
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": "run", "job_id": "job-1"}]}
    client.stop_script.side_effect = DexScaleClientError("different job", "node:9000", 409)
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop("run", ["node:9000"]) == 1
    client.script_stop_status.assert_not_called()
    client.release_workers.assert_not_called()


def test_status_refuses_reused_worker_port_and_changed_gpu_owner(monkeypatch):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: False)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    assert not server.stop_script("run")
    monkeypatch.setattr(requests, "get", Mock(return_value=Mock(
        json=lambda: {"pid": 43, "is_busy": False, "queue_size": 0})))
    assert not server.script_stop_status("run", "job-1")["confirmed"]
    monkeypatch.setattr(requests, "get", Mock(return_value=_idle()))
    server._worker_claims[0] = "other-run"
    assert not server.script_stop_status("run", "job-1")["confirmed"]
    assert server._worker_claims == {0: "other-run"}


def test_status_does_not_finalize_replacement_during_idle_probe(monkeypatch):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: False)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    assert not server.stop_script("run")
    replacement = Mock(poll=Mock(return_value=None))

    def idle(_):
        server.standalone_processes["run"] = replacement
        server._script_job_tokens["run"] = "job-2"
        return True

    server._worker_idle = idle
    assert not server.script_stop_status("run", "job-1")["confirmed"]
    assert server.standalone_processes["run"] is replacement


def test_stop_confirmation_http_requires_identity_without_repeated_signals(monkeypatch):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.script_stop_status.return_value = {"job_id": "job-1", "confirmed": True}
    server.get_script_status.return_value = {"name": "run", "job_id": "job-2"}
    client = DexScaleServerHTTPAPI(server).app.test_client()
    assert client.get("/scripts/run/stop").status_code == 400
    assert client.get("/scripts/run/stop?job_id=job-1").get_json()["confirmed"] is True
    assert client.delete("/scripts/run?job_id=job-1").status_code == 409
    server.stop_script.assert_not_called()
    server.release_workers.assert_not_called()


def test_confirmed_stop_releases_claims_before_same_name_can_relaunch(monkeypatch):
    server = _worker_server()
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    server.stop_worker_scripts = Mock(return_value=True)
    assert server.stop_script("run", expected_job_id="job-1")
    assert server._worker_claims == {}
    server._script_job_tokens["run"] = "job-2"
    server.standalone_processes["run"] = Mock(poll=Mock(return_value=None))
    server._worker_claims[0] = "run"
    assert not server.script_stop_status("run", "job-1")["confirmed"]
    assert server._worker_claims == {0: "run"}


def test_one_rank_stop_keeps_claims_until_all_named_ranks_finish(monkeypatch):
    server = _worker_server()
    server.standalone_processes["run_rank1"] = Mock(poll=Mock(return_value=None))
    server._script_job_tokens["run_rank1"] = "job-rank1"
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *a, **kw: None)
    server.stop_worker_scripts = Mock(return_value=True)
    assert server.stop_script("run", expected_job_id="job-1")
    assert server._worker_claims == {0: "run"}
    assert server.stop_script("run_rank1", expected_job_id="job-rank1")
    assert server._worker_claims == {}


def test_script_status_cannot_mix_old_pid_with_a_replacement_identity():
    from concurrent.futures import ThreadPoolExecutor

    server = _worker_server()
    server._script_errors = {}
    entered, allow_poll, replaced = threading.Event(), threading.Event(), threading.Event()

    def poll():
        entered.set()
        assert allow_poll.wait(5)
        return 0

    def replace():
        with server.lock:
            server.standalone_processes["run"] = Mock(pid=100, poll=Mock(return_value=None))
            server._script_job_tokens["run"] = "job-2"
        replaced.set()

    server.standalone_processes["run"].poll.side_effect = poll
    with ThreadPoolExecutor(max_workers=2) as pool:
        status = pool.submit(server.get_script_status, "run")
        assert entered.wait(5)
        replacement = pool.submit(replace)
        replaced.wait(0.1)
        allow_poll.set()
        result = status.result(timeout=5)
        replacement.result(timeout=5)
    assert result["pid"] == 99 and result["job_id"] == "job-1"
