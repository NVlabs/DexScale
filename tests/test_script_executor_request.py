"""A running script reads its own ScriptRequest through the ``dex_scale_sim_worker`` global,
and the /submit flags reach it through the queue file's marker lines."""
import ctypes
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP
from dex_scale.sim_worker.script_executor import (
    CREATE_NEW_STAGE_MARKER,
    REUSE_SIM_MARKER,
    ScriptExecutor,
    ScriptRequest,
)

_BODY = """from pathlib import Path
req = dex_scale_sim_worker.current_request
Path({out!r}).write_text(f"{{req.create_new_stage}} {{req.reuse_sim}}")
"""


@pytest.fixture
def executor(tmp_path, monkeypatch):
    from flask.testing import FlaskClient
    ex = ScriptExecutor(
        script_dir=tmp_path / "scripts",
        completed_dir=tmp_path / "completed",
        failed_dir=tmp_path / "failed",
        simulation_app=None,
        args_cli=None,
        enable_interrupt_trace=False,
    )
    for d in (ex.script_dir, ex.completed_dir, ex.failed_dir):
        d.mkdir()
    # Hot-reloading dex_scale mid-session would swap class identities under
    # the other tests; the post-script CUDA purge is not what is under test.
    ex.reload_prefixes.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original_open = FlaskClient.open

    def open_with_generation(client, *args, **kwargs):
        if args and args[0] == "/submit":
            kwargs.setdefault("headers", {}).setdefault(
                "X-Dex-Submission-Generation", ex.get_status()["submission_generation"],
            )
        return original_open(client, *args, **kwargs)

    monkeypatch.setattr(FlaskClient, "open", open_with_generation)
    return ex


def _queue(executor, name, body):
    (executor.script_dir / name).write_text(body)
    executor.scan_for_scripts()
    return executor.script_queue.get_nowait()


def _markers(create_new_stage, reuse_sim):
    return ((CREATE_NEW_STAGE_MARKER + "\n") if create_new_stage else "") + \
           ((REUSE_SIM_MARKER + "\n") if reuse_sim else "")


@pytest.mark.parametrize("create_new_stage, reuse_sim", [(True, False), (False, True), (False, False)])
def test_script_sees_its_request_then_it_is_cleared(executor, tmp_path, create_new_stage, reuse_sim):
    out = tmp_path / "seen.txt"
    request = _queue(executor, "probe.py", _markers(create_new_stage, reuse_sim) + _BODY.format(out=str(out)))
    assert (request.create_new_stage, request.reuse_sim) == (create_new_stage, reuse_sim)

    assert executor.execute_script(request) is True

    assert out.read_text() == f"{create_new_stage} {reuse_sim}"
    assert executor.current_request is None
    assert executor.currently_executing is None


@pytest.mark.parametrize("markers", [
    REUSE_SIM_MARKER + "\n" + CREATE_NEW_STAGE_MARKER,
    CREATE_NEW_STAGE_MARKER + "\n" + REUSE_SIM_MARKER,
])
def test_conflicting_filesystem_markers_are_rejected(executor, markers):
    path = executor.script_dir / "conflict.py"
    path.write_text(markers + "\nraise AssertionError('must not execute')\n")
    executor.scan_for_scripts()
    assert executor.script_queue.empty()
    assert not path.exists()
    assert (executor.failed_dir / "conflict.py").exists()
    assert "reuse_sim" in (executor.failed_dir / "conflict.error").read_text()


def test_direct_request_rejects_conflicting_flags(tmp_path):
    with pytest.raises(ValueError, match="reuse_sim.*create_new_stage"):
        ScriptRequest(tmp_path / "conflict.py", reuse_sim=True, create_new_stage=True)


def test_unmarked_script_defaults_to_no_reuse(executor):
    request = _queue(executor, "plain.py", "pass\n")
    assert request.create_new_stage is False and request.reuse_sim is False


def test_request_cleared_after_failed_script(executor):
    request = _queue(executor, "boom.py", "raise RuntimeError('boom')\n")
    assert executor.execute_script(request) is False
    assert executor.current_request is None


@pytest.mark.parametrize("error_type", [None, "KeyboardInterrupt", "RuntimeError"])
@pytest.mark.parametrize("reuse_filename", [False, True])
def test_stop_keeps_claim_while_stage_cleanup_is_blocked(executor, inject_interrupt, monkeypatch, error_type, reuse_filename):
    from dex_scale.server.server import DexScaleServer

    entered, finish, fenced = threading.Event(), threading.Event(), threading.Event()

    def cleanup(*args):
        entered.set()
        assert finish.wait(5), "test did not release cleanup"

    monkeypatch.setattr(executor, "_dump_leak_inventory" if error_type is None else "_create_new_stage", cleanup)
    body = "pass\n" if error_type is None else f"raise {error_type}('stop')\n"
    request = _queue(executor, "stopping.py", body)
    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0)
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.RLock()
    server._worker_claims = {0: "run"}
    server._script_job_tokens = {"run": "job"}
    server._script_stop_records = {}
    server.standalone_processes = {"run": Mock(pid=99, poll=Mock(return_value=0))}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": os.getpid()}]}],
    }

    def get_status(*args, **kwargs):
        response = api.app.test_client().get("/status")
        assert response.status_code == 200
        return Mock(json=response.get_json, raise_for_status=lambda: None)

    def kill(url, **kwargs):
        response = api.app.test_client().post("/" + url.rsplit("/", 1)[1], json=kwargs["json"])
        assert response.status_code == 200
        if url.endswith("/kill"):
            assert response.get_json()["interrupted"] is False
            fenced.set()
        return Mock(json=response.get_json, raise_for_status=lambda: None)

    monkeypatch.setattr("dex_scale.server.server.requests.get", get_status)
    monkeypatch.setattr("dex_scale.server.server.requests.post", kill)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(executor.execute_script, request)
        try:
            assert entered.wait(5)
            status = get_status().json()
            assert status["queue_size"] == 0
            assert status["is_busy"] is True
            assert status["execution_id"] == request.execution_id
            assert not request.script_path.exists()
            if reuse_filename:
                reply = api.app.test_client().post("/submit", json={
                    "script_name": request.script_path.name,
                    "script_content": "raise AssertionError('cancelled script ran')\n",
                    "create_new_stage": False,
                })
                assert reply.status_code == 200
                assert reply.get_json()["script_path"] == str(request.script_path)
                pending_count = get_status().json()["queue_size"]
            if reuse_filename:
                stopping = pool.submit(server.stop_script, "run", timeout=2)
                assert fenced.wait(5)
                assert not stopping.done()
            else:
                assert not server.stop_script("run", timeout=0)
            assert not request.script_path.exists()
            if reuse_filename:
                assert pending_count == 1
            assert get_status().json()["queue_size"] == 0
            assert not server.script_stop_status("run", "job")["confirmed"]
            assert server._worker_claims == {0: "run"}
            inject_interrupt.assert_not_called()
            if reuse_filename:
                finish.set()
                assert stopping.result(timeout=5)
        finally:
            finish.set()
        assert running.result(timeout=5) is (error_type is None)
    executor.scan_for_scripts()
    assert executor.script_queue.empty()
    assert get_status().json()["is_busy"] is False
    assert server.script_stop_status("run", "job")["confirmed"]
    assert server._worker_claims == {}


@pytest.mark.parametrize("error_type", ["KeyboardInterrupt", "RuntimeError"])
def test_failed_stage_cleanup_never_publishes_idle(executor, monkeypatch, error_type):
    monkeypatch.setattr(executor, "_create_new_stage", Mock(side_effect=RuntimeError("teardown failed")))
    request = _queue(executor, "broken.py", f"raise {error_type}('stop')\n")
    with pytest.raises(SystemExit, match="cleanup.*worker process must be replaced"):
        executor.execute_script(request)
    assert executor.currently_executing == request.script_path
    assert executor.current_request is request


def test_pinned_consumer_failure_exits_before_cleanup_retry_or_next_script(
    executor: ScriptExecutor,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from dex_scale.utils import revision_pins

    package = tmp_path / "pinned" / "dextrah"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package.parent / "dex_tensors").mkdir()
    (package.parent / "dex_tensors" / "__init__.py").touch()
    # Isolate Git/module swapping while retaining the real pin-context failure path.
    monkeypatch.setattr(revision_pins, "checkout_root", lambda _: package.parent)
    monkeypatch.setattr(revision_pins, "_worktree", lambda *args: package.parent)
    monkeypatch.setattr(revision_pins, "_purge", lambda *args: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(executor, "prepare_simulation", lambda **kwargs: None)
    cleanup = Mock()
    # Recovery must never enter Kit; a successful stub exposes an unsafe retry/admission.
    monkeypatch.setattr(executor, "_create_new_stage", cleanup)
    failed = _queue(
        executor,
        "pinned.py",
        """from dex_scale.utils.revision_pins import pinned_imports
def release():
    raise RuntimeError("one-shot consumer teardown failure")
with pinned_imports({"dex": "test"}, release_consumers=release):
    pass
""",
    )
    marker = tmp_path / "unpinned-ran"
    following = _queue(executor, "unpinned.py", f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")

    with pytest.raises(SystemExit, match="worker process must be replaced") as failure:
        for request in (failed, following):
            executor.execute_script(request)
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert not marker.exists()
    assert executor.current_request is failed
    assert executor.get_status()["is_busy"] is True
    assert sys.path[0] == str(package.parent)
    cleanup.assert_not_called()


@pytest.mark.parametrize("pending_interrupt", [False, True])
def test_pinned_playback_stop_during_teardown_preserves_worker(
    executor: ScriptExecutor, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pending_interrupt: bool
) -> None:
    from dex_scale.runners import eval_policy
    from dex_scale.utils import revision_pins

    package = tmp_path / "pinned" / "dextrah"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package.parent / "dex_tensors").mkdir()
    (package.parent / "dex_tensors" / "__init__.py").touch()
    # Isolate checkout creation and module swapping; exercise the real pin context and executor.
    monkeypatch.setattr(revision_pins, "checkout_root", lambda _: package.parent)
    monkeypatch.setattr(revision_pins, "_worktree", lambda *args: package.parent)
    monkeypatch.setattr(revision_pins, "_purge", lambda *args: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(eval_policy, "_simulation", lambda _: (None, executor))
    monkeypatch.setattr(eval_policy, "_report_task_code", lambda _: None)
    segment_finished = []
    monkeypatch.setattr(eval_policy, "_main_segment", lambda *args, **kwargs: segment_finished.append(True))
    begin_cleanup = executor.begin_cleanup
    pending = pending_interrupt

    def enter_cleanup() -> None:
        nonlocal pending
        if pending:
            pending = False
            raise KeyboardInterrupt("already submitted before cleanup")
        begin_cleanup()

    monkeypatch.setattr(executor, "begin_cleanup", enter_cleanup)
    retired = []

    def prepare_simulation(*, reuse_sim: bool, create_new_stage: bool) -> None:
        if segment_finished:
            # The same public operation used by /kill must refuse injection during retirement.
            assert executor.request_interrupt() is False
            retired.append(True)

    monkeypatch.setattr(executor, "prepare_simulation", prepare_simulation)
    request = _queue(
        executor,
        "play.py",
        "from dex_scale.runners.eval_policy import main\n"
        "main(['--checkpoint', 'native.pth', '--task', 'Test', '--pin', 'dex=test'])\n",
    )
    assert executor.execute_script(request) is True
    assert retired == [True]
    assert executor.current_request is None
    assert executor.get_status()["is_busy"] is False


def test_cleanup_failure_cannot_archive_a_new_file_with_the_same_name(executor, monkeypatch):
    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    client = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0).app.test_client()
    running = _queue(executor, "same.py", "pass\n")
    replacement = "# replacement submission\npass\n"

    def fail_after_archive(*args):
        assert not running.script_path.exists()
        reply = client.post("/submit", json={
            "script_name": running.script_path.name, "script_content": replacement, "create_new_stage": False,
        })
        assert reply.status_code == 200
        assert reply.get_json()["script_path"] == str(running.script_path)
        raise RuntimeError("cleanup failed after the original file was archived")

    monkeypatch.setattr(executor, "_dump_leak_inventory", fail_after_archive)
    assert not executor.execute_script(running)
    assert running.script_path.read_text() == replacement
    assert not (executor.failed_dir / running.script_path.name).exists()
    assert executor.get_status()["queue_size"] == 1
    monkeypatch.setattr(executor, "_dump_leak_inventory", lambda *args: None)
    executor.scan_for_scripts()
    assert executor.execute_script(executor.script_queue.get_nowait())


@pytest.mark.parametrize("phase", ["published", "queued", "dequeued"])
def test_stop_cancels_pending_submission_in_one_attempt(executor, monkeypatch, phase):
    from dex_scale.server.server import DexScaleServer

    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    client = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0).app.test_client()
    response = client.post("/submit", json={"script_name": "pending.py", "script_content": "pass\n",
                                           "create_new_stage": False})
    assert response.status_code == 200
    pending = None
    if phase != "published":
        executor.scan_for_scripts()
    if phase == "dequeued":
        pending = executor.script_queue.get_nowait()
        # Membership must survive even if the source file disappears at handoff.
        pending.script_path.unlink()

    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.RLock()
    server._worker_claims = {0: "run"}
    server._script_job_tokens = {"run": "job"}
    server._script_stop_records = {}
    server.standalone_processes = {"run": Mock(pid=99, poll=Mock(return_value=0))}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": os.getpid()}]}],
    }

    def get_status(*args, **kwargs):
        response = client.get("/status")
        assert response.status_code == 200
        return Mock(json=response.get_json, raise_for_status=lambda: None)

    monkeypatch.setattr("dex_scale.server.server.requests.get", get_status)
    monkeypatch.setattr("dex_scale.server.server.requests.post", lambda url, **kwargs: Mock(
        json=client.post("/" + url.rsplit("/", 1)[1], json=kwargs["json"]).get_json,
        raise_for_status=lambda: None,
    ))
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    assert server.stop_script("run", timeout=0)
    assert server.script_stop_status("run", "job")["confirmed"]
    assert server._worker_claims == {}
    assert get_status().json()["queue_size"] == 0
    executor.scan_for_scripts()
    assert executor.script_queue.empty()
    if pending is not None:
        prepare = Mock(side_effect=AssertionError("cancelled request must not touch simulation"))
        monkeypatch.setattr(executor, "prepare_simulation", prepare)
        assert not executor.execute_script(pending)
        assert pending.status == "cancelled"
        prepare.assert_not_called()


@pytest.mark.parametrize("blocked_call", ["get_request_json", "publish_submission"])
@pytest.mark.parametrize("fail", [False, True])
def test_stop_waits_for_accepted_submission(executor, monkeypatch, blocked_call, fail):
    from dex_scale.server.server import DexScaleServer
    from dex_scale.sim_worker import http_api

    entered, finish = threading.Event(), threading.Event()
    target = http_api if blocked_call == "get_request_json" else executor
    original = getattr(target, blocked_call)

    def blocked(*args, **kwargs):
        if http_api.request.path != "/submit":
            return original(*args, **kwargs)
        entered.set()
        assert finish.wait(5), "test did not release submission"
        if fail:
            raise RuntimeError("submission failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, blocked_call, blocked)
    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0)
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.RLock()
    server._worker_claims = {0: "run"}
    server._script_job_tokens = {"run": "job"}
    server._script_stop_records = {}
    server.standalone_processes = {"run": Mock(pid=99, poll=Mock(return_value=0))}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": os.getpid()}]}],
    }

    def get_status(*args, **kwargs):
        response = api.app.test_client().get("/status")
        assert response.status_code == 200
        return Mock(json=response.get_json, raise_for_status=lambda: None)

    def submit():
        return api.app.test_client().post("/submit", json={
            "script_name": "late.py", "script_content": "pass\n", "create_new_stage": False,
        })

    monkeypatch.setattr("dex_scale.server.server.requests.get", get_status)
    monkeypatch.setattr("dex_scale.server.server.requests.post", lambda url, **kwargs: Mock(
        json=api.app.test_client().post("/" + url.rsplit("/", 1)[1], json=kwargs["json"]).get_json,
        raise_for_status=lambda: None,
    ))
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    with ThreadPoolExecutor(max_workers=1) as pool:
        submitting = pool.submit(submit)
        try:
            assert entered.wait(5)
            assert not list(executor.script_dir.glob("*.py"))
            assert not server.stop_script("run", timeout=0)
            assert not server.script_stop_status("run", "job")["confirmed"]
            assert server._worker_claims == {0: "run"}
        finally:
            finish.set()
        submitting.result(timeout=5)
    assert get_status().json()["pending_submissions"] == 0
    assert not list(executor.script_dir.glob("*.py"))
    executor.scan_for_scripts()
    assert executor.script_queue.empty()
    assert server.script_stop_status("run", "job")["confirmed"]
    assert server._worker_claims == {}


@pytest.mark.parametrize("lost_fence_reply", [False, True])
def test_pre_route_submission_cannot_cross_stop_generation(executor, monkeypatch, lost_fence_reply):
    import requests

    from dex_scale.server.server import DexScaleServer

    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0)
    entered, finish = threading.Event(), threading.Event()
    original = api.app.view_functions["submit_script"]

    def delayed_route():
        entered.set()
        assert finish.wait(5)
        return original()

    monkeypatch.setitem(api.app.view_functions, "submit_script", delayed_route)
    client = api.app.test_client()
    generation = client.get("/status").get_json()["submission_generation"]
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.RLock()
    server._worker_claims = {0: "run"}
    server._script_job_tokens = {"run": "job"}
    server._script_stop_records = {}
    server.standalone_processes = {"run": Mock(pid=99, poll=Mock(return_value=0))}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": os.getpid()}]}],
    }

    def get(*args, **kwargs):
        return Mock(json=api.app.test_client().get("/status").get_json, raise_for_status=lambda: None)

    def post(url, **kwargs):
        reply = api.app.test_client().post("/" + url.rsplit("/", 1)[1], json=kwargs["json"])
        assert reply.status_code == 200
        if lost_fence_reply:
            raise requests.Timeout("fence reply lost")
        return Mock(json=reply.get_json, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("dex_scale.server.server.record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr("dex_scale.utils.job_processes.stop_job_processes", lambda _: True)
    monkeypatch.setattr("dex_scale.utils.job_processes.job_processes", lambda _: [])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(lambda: api.app.test_client().post("/submit", headers={
            "X-Dex-Submission-Generation": generation,
        }, json={"script_name": "old.py", "script_content": "pass\n"}))
        try:
            assert entered.wait(5)
            assert server.stop_script("run", timeout=0) is (not lost_fence_reply)
            assert server.script_stop_status("run", "job")["confirmed"]
            assert server._worker_claims == {}
            next_generation = client.get("/status").get_json()["submission_generation"]
            assert next_generation != generation
            assert client.get("/status").get_json()["queue_size"] == 0
        finally:
            finish.set()
        assert pending.result(timeout=5).status_code == 409
    assert not list(executor.script_dir.glob("*.py"))
    # A delayed duplicate fence cannot invalidate the next generation.
    assert client.post("/fence-submissions", json={
        "expected_generation": generation, "generation": "late-fence",
    }).status_code == 409
    assert client.post("/submit", headers={"X-Dex-Submission-Generation": next_generation},
                       json={"script_name": "new.py", "script_content": "pass\n"}).status_code == 200


def test_submit_requires_generation_and_client_never_refreshes_stale_token(executor, monkeypatch):
    from dex_scale.utils.worker_requests import submit_script

    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0)
    client = api.app.test_client()
    payload = {"script_name": "old.py", "script_content": "pass\n"}
    assert client.post("/submit", headers={"X-Dex-Submission-Generation": ""}, json=payload).status_code == 409
    generation = executor.get_status()["submission_generation"]
    get = Mock(return_value=Mock(json=lambda: {"submission_generation": generation}))

    def post(url, **kwargs):
        executor.fence_submissions(generation, "new-generation")
        return client.post("/submit", headers=kwargs["headers"], json=kwargs["json"])

    post_mock = Mock(side_effect=post)
    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr("requests.post", post_mock)
    assert submit_script("http://worker/submit", json=payload, timeout=1).status_code == 409
    get.assert_called_once()
    post_mock.assert_called_once()
    assert not list(executor.script_dir.glob("*.py"))


def test_stop_interrupts_execution_that_started_after_initial_status(executor, monkeypatch):
    from dex_scale.server.server import DexScaleServer

    entered, finish = threading.Event(), threading.Event()

    def prepare(**kwargs):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(executor, "prepare_simulation", prepare)
    pending = _queue(executor, "handoff.py", "pass\n")
    worker = SimpleNamespace(executor=executor, script_dir=executor.script_dir,
                             completed_dir=executor.completed_dir, failed_dir=executor.failed_dir)
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0)
    server = DexScaleServer.__new__(DexScaleServer)
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        "pools": [{"gpu_id": 0, "workers": [{"port": 1234, "pid": os.getpid()}]}],
    }
    killed = []

    def interrupt(**kwargs):
        killed.append(kwargs["execution_id"])
        finish.set()
        return True

    monkeypatch.setattr(executor, "request_interrupt", interrupt)

    def get(*args, **kwargs):
        return Mock(json=api.app.test_client().get("/status").get_json, raise_for_status=lambda: None)

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = []

        def post(url, **kwargs):
            if url.endswith("/fence-submissions"):
                # The initial GET saw idle; execution wins the lock before fencing.
                running.append(pool.submit(executor.execute_script, pending))
                assert entered.wait(5)
            response = api.app.test_client().post("/" + url.rsplit("/", 1)[1], json=kwargs["json"])
            assert response.status_code == 200
            if url.endswith("/fence-submissions"):
                assert pending.script_path.exists()
            return Mock(json=response.get_json, raise_for_status=lambda: None)

        monkeypatch.setattr("requests.get", get)
        monkeypatch.setattr("requests.post", post)
        try:
            assert server.stop_worker_scripts(timeout=2)
        finally:
            finish.set()
        assert running[0].result(timeout=5)
    assert killed == [pending.execution_id]


def test_duplicate_fence_preserves_new_generation_queue(executor):
    generation = executor.get_status()["submission_generation"]
    assert executor.fence_submissions(generation, "next") is None
    path = executor.publish_submission("next", "new.py", "pass\n")
    executor.scan_for_scripts()
    assert executor.fence_submissions(generation, "next") is None
    assert path.exists()
    assert executor.script_queue.qsize() == 1
    assert executor.execute_script(executor.script_queue.get_nowait())


def test_failed_cancellation_cannot_publish_completed_fence(executor, monkeypatch):
    _queue(executor, "pending.py", "pass\n")
    generation = executor.get_status()["submission_generation"]
    monkeypatch.setattr(executor, "_move_script", Mock(side_effect=OSError("archive unavailable")))
    with pytest.raises(OSError, match="archive unavailable"):
        executor.fence_submissions(generation, "next")
    assert executor.get_status()["submission_generation"] == generation
    assert executor.get_status()["queue_size"] == 1


def test_interrupt_immediately_after_execution_handoff_cleans_up(executor, monkeypatch):
    import builtins

    pending = _queue(executor, "handoff_interrupt.py", "pass\n")
    original_print = builtins.print

    def interrupt_at_start(*args, **kwargs):
        if args and str(args[0]).startswith("[ScriptExecutor] Executing script:"):
            raise KeyboardInterrupt("stop during handoff")
        original_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", interrupt_at_start)
    assert executor.execute_script(pending) is False
    assert pending.status == "interrupted"
    assert executor.get_status()["is_busy"] is False


def test_incoming_stage_preparation_runs_before_script_and_not_after(executor, tmp_path, monkeypatch):
    out = tmp_path / "order.txt"
    out.write_text("")

    def prepare(**kwargs):
        assert kwargs == {"reuse_sim": False, "create_new_stage": True}
        out.write_text(out.read_text() + "prepare\n")

    monkeypatch.setattr(executor, "prepare_simulation", prepare)
    monkeypatch.setattr(executor, "_create_new_stage", Mock(side_effect=AssertionError("late stage reset")))
    request = _queue(executor, "fresh.py", CREATE_NEW_STAGE_MARKER + "\n"
                     f"from pathlib import Path\np = Path({str(out)!r})\n"
                     "p.write_text(p.read_text() + 'execute\\n')\n")
    assert executor.execute_script(request)
    assert out.read_text() == "prepare\nexecute\n"


def test_failed_preparation_never_executes_the_next_script(executor, tmp_path, monkeypatch):
    out = tmp_path / "must_not_exist.txt"
    failure = Mock(side_effect=RuntimeError("cannot detach old physics"))
    monkeypatch.setattr(executor, "prepare_simulation", failure)
    request = _queue(executor, "next.py", f"from pathlib import Path\nPath({str(out)!r}).touch()\n")
    assert not executor.execute_script(request)
    assert not out.exists()
    assert executor.current_request is None
    assert "cannot detach old physics" in (executor.failed_dir / "next.error").read_text()


@pytest.fixture
def inject_interrupt(monkeypatch):
    inject = Mock()
    monkeypatch.setattr(ctypes.pythonapi, "PyThreadState_SetAsyncExc", inject)
    monkeypatch.setattr("dex_scale.sim_worker.script_executor._install_quiet_unraisablehook", lambda: None)
    return inject


def test_cleanup_disables_trace_and_ignores_duplicate_kills(executor, inject_interrupt):
    executor.enable_interrupt_trace = True
    request = _queue(executor, "cleanup.py", """import sys
assert sys.gettrace() is not None
dex_scale_sim_worker.begin_cleanup()
assert sys.gettrace() is None
dex_scale_sim_worker.request_interrupt()
dex_scale_sim_worker.request_interrupt()
check_interrupt()
assert not dex_scale_sim_worker.interrupt_requested
""")
    assert executor.execute_script(request)
    inject_interrupt.assert_not_called()


def test_next_script_is_interruptible_after_the_previous_cleanup(executor, inject_interrupt):
    assert executor.execute_script(_queue(executor, "first.py", "dex_scale_sim_worker.begin_cleanup()\n"))
    request = _queue(executor, "second.py", """dex_scale_sim_worker.request_interrupt()
dex_scale_sim_worker.request_interrupt()
assert dex_scale_sim_worker.interrupt_requested
""")
    assert executor.execute_script(request)
    inject_interrupt.assert_called_once()


def test_cleanup_clears_an_already_requested_interrupt(executor, inject_interrupt):
    request = _queue(executor, "pending.py", """dex_scale_sim_worker.request_interrupt()
dex_scale_sim_worker.begin_cleanup()
check_interrupt()
dex_scale_sim_worker.request_interrupt()
""")
    assert executor.execute_script(request)
    inject_interrupt.assert_called_once()


@pytest.mark.parametrize("current_name, expected_calls", [("old.py", 1), ("new.py", 0)])
def test_conditional_interrupt_cannot_kill_a_reused_worker(executor, inject_interrupt, current_name, expected_calls):
    executor.currently_executing = executor.script_dir / current_name
    worker = Mock(executor=executor)
    client = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0,
                           gpu_pool="cuda:0", dex_server_port=9000).app.test_client()
    reply = client.post("/kill", json={"script_name": "old.py"}).get_json()
    assert reply["status"] == "success"
    assert inject_interrupt.call_count == expected_calls


def test_conditional_interrupt_checks_identity_at_injection(executor, inject_interrupt, monkeypatch):
    executor.currently_executing = executor.script_dir / "old.py"
    interrupt = executor.request_interrupt

    def next_script(**kwargs):
        executor.currently_executing = executor.script_dir / "new.py"
        return interrupt(**kwargs)

    monkeypatch.setattr(executor, "request_interrupt", next_script)
    client = DexScaleSimWorkerHTTP(dex_worker=Mock(executor=executor), host="127.0.0.1", port=0,
                           gpu_pool="cuda:0", dex_server_port=9000).app.test_client()
    client.post("/kill", json={"script_name": "old.py"})
    inject_interrupt.assert_not_called()


def test_delayed_interrupt_cannot_kill_a_new_execution_of_the_same_file(executor, inject_interrupt):
    path = executor.script_dir / "reused.py"
    executor.currently_executing = path
    executor.current_request = ScriptRequest(path)
    executor.current_request.execution_id = "new-execution"
    client = DexScaleSimWorkerHTTP(dex_worker=Mock(executor=executor), host="127.0.0.1", port=0).app.test_client()
    reply = client.post("/kill", json={"execution_id": "old-execution"}).get_json()
    assert reply["interrupted"] is False
    inject_interrupt.assert_not_called()
    reply = client.post("/kill", json={"execution_id": "new-execution"}).get_json()
    assert reply["interrupted"] is True
    inject_interrupt.assert_called_once()


@pytest.mark.parametrize("name", ["", 7, "../old.py"])
def test_invalid_interrupt_identity_is_rejected_without_signaling(executor, inject_interrupt, name):
    executor.currently_executing = executor.script_dir / "old.py"
    client = DexScaleSimWorkerHTTP(dex_worker=Mock(executor=executor), host="127.0.0.1", port=0,
                           gpu_pool="cuda:0", dex_server_port=9000).app.test_client()
    assert client.post("/kill", json={"script_name": name}).status_code == 400
    inject_interrupt.assert_not_called()


@pytest.mark.parametrize("payload, expected", [
    ({}, (True, False)),                                       # develop defaults
    ({"create_new_stage": False}, (False, False)),
    ({"reuse_sim": True}, (False, True)),
    ({"create_new_stage": False, "reuse_sim": True}, (False, True)),
])
def test_submit_flags_round_trip_through_the_queue_file(executor, payload, expected):
    worker = Mock()
    worker.script_dir = executor.script_dir
    worker.executor = executor
    client = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0,
                           gpu_pool="cuda:0", dex_server_port=9000).app.test_client()

    reply = client.post("/submit", json={"script_content": "pass\n", "script_name": "flags.py",
                                         "modify_script": False, "reload_modules": ["my_task.reward"], **payload}).get_json()
    assert reply["status"] == "success"
    assert (reply["create_new_stage"], reply["reuse_sim"]) == expected

    executor.scan_for_scripts()
    request = executor.script_queue.get_nowait()
    assert (request.create_new_stage, request.reuse_sim) == expected
    assert request.reload_modules == ["my_task.reward"]


def test_http_rejects_explicit_conflicting_flags(executor):
    worker = Mock(script_dir=executor.script_dir, executor=executor)
    client = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0,
                           gpu_pool="cuda:0", dex_server_port=9000).app.test_client()
    response = client.post("/submit", json={
        "script_content": "pass", "script_name": "conflict.py", "modify_script": False,
        "reuse_sim": True, "create_new_stage": True,
    })
    assert response.status_code == 400
    assert "reuse_sim" in response.get_json()["message"]
    assert not (executor.script_dir / "conflict.py").exists()


def test_explicit_reload_runs_before_stage_preparation(executor, monkeypatch):
    from dex_scale.utils import task_reload
    events = []
    monkeypatch.setattr(task_reload, "reload_task_modules", lambda names: events.append(tuple(names)))
    monkeypatch.setattr(executor, "prepare_simulation", lambda **kw: events.append("prepare"))
    request = _queue(executor, "reload.py", task_reload.reload_marker(["my_task.reward"]) + "\n" + REUSE_SIM_MARKER + "\npass\n")
    assert request.reload_modules == ["my_task.reward"]
    assert executor.execute_script(request)
    assert events == [("my_task.reward",), "prepare"]


def test_failed_reload_does_not_run_script_and_blocks_next_job(executor, tmp_path, monkeypatch):
    from dex_scale.utils import task_reload
    def fail(names):
        raise RuntimeError("broken reward module")
    monkeypatch.setattr(task_reload, "reload_task_modules", fail)
    monkeypatch.setattr(executor, "_create_new_stage", lambda: None)
    out = tmp_path / "must_not_exist"
    body = f"from pathlib import Path\nPath({str(out)!r}).touch()\n"
    request = _queue(executor, "reload_fail.py", task_reload.reload_marker(["my_task.reward"]) + "\n" + body)
    assert not executor.execute_script(request)
    assert request.status == "failed"
    assert not executor.execute_script(_queue(executor, "next.py", body))
    assert not out.exists()
    assert "restart" in (executor.failed_dir / "next.error").read_text()


def test_malformed_reload_marker_never_executes(executor):
    from dex_scale.utils.task_reload import RELOAD_MARKER
    path = executor.script_dir / "bad_reload.py"
    path.write_text(RELOAD_MARKER + "not json\nraise AssertionError()\n")
    executor.scan_for_scripts()
    assert executor.script_queue.empty()
    assert (executor.failed_dir / "bad_reload.error").exists()


def test_deps_http_marker_and_update_precede_reload(executor, monkeypatch):
    from contextlib import contextmanager

    from dex_scale.sim_worker import script_executor
    from dex_scale.utils import task_reload

    events = []
    @contextmanager
    def update(config, modules):
        assert config.deps[0].branch == "reward-edit"
        assert modules == ["my_task.reward"]
        events.append("update")
        yield {"/workspace/task": "a" * 40}
        events.append("unlock")

    monkeypatch.setattr(script_executor, "update_collector_deps", update)
    monkeypatch.setattr(task_reload, "reload_task_modules", lambda names: events.append("reload") or {})
    monkeypatch.setattr(executor, "prepare_simulation", lambda **kw: events.append("prepare"))
    worker = Mock(script_dir=executor.script_dir, executor=executor)
    client = DexScaleSimWorkerHTTP(worker, host="127.0.0.1", port=0).app.test_client()
    response = client.post("/submit", json={
        "script_content": "pass", "script_name": "deps.py", "modify_script": False,
        "reuse_sim": True, "reload_modules": ["my_task.reward"],
        "deps_config": {"deps_root": "/workspace", "deps": [{"path": "task", "branch": "reward-edit"}]},
    })
    assert response.status_code == 200
    executor.scan_for_scripts()
    request = executor.script_queue.get_nowait()
    assert request.reuse_sim and executor.execute_script(request)
    assert request.dependency_revisions == {"/workspace/task": "a" * 40}
    assert events == ["update", "reload", "unlock", "prepare"]


def test_deps_update_failure_prevents_reload_and_script(executor, monkeypatch, tmp_path):
    from dex_scale.sim_worker import script_executor
    from dex_scale.utils import task_reload
    reload_call = Mock()
    monkeypatch.setattr(task_reload, "reload_task_modules", reload_call)
    def fail(*args):
        raise RuntimeError("checkout refused")
    monkeypatch.setattr(script_executor, "update_collector_deps", fail)
    monkeypatch.setattr(executor, "_create_new_stage", lambda: None)
    out = tmp_path / "must_not_exist"
    request = _queue(executor, "failure.py", f"from pathlib import Path\nPath({str(out)!r}).touch()\n")
    request.deps_config = {"deps": [{"path": "task"}]}
    request.reload_modules = ["my_task.reward"]
    assert not executor.execute_script(request)
    reload_call.assert_not_called()
    assert not out.exists()
    assert "checkout refused" in (executor.failed_dir / "failure.error").read_text()


@pytest.mark.parametrize("error_type,message", [
    ("RuntimeError", "CUDA error: an illegal memory access was encountered"),
    ("RuntimeError", "CUDA error: device-side assert triggered"),
    ("torch.AcceleratorError", "device-side assert triggered"),
])
def test_poisoned_cuda_worker_exits_after_recording_failure(executor, error_type, message, monkeypatch):
    cleanup = Mock()
    monkeypatch.setattr(executor, "_create_new_stage", cleanup)
    request = _queue(executor, "poison.py", f"raise {error_type}({message!r})")
    with pytest.raises(SystemExit):
        executor.execute_script(request)
    assert request.status == "failed"
    assert message in (executor.failed_dir / "poison.error").read_text()
    cleanup.assert_not_called()


def test_ordinary_script_error_keeps_worker_reusable(executor):
    request = _queue(executor, "bad.py", "raise ValueError('bad reward config')")
    assert executor.execute_script(request) is False
    request = _queue(executor, "good.py", "pass")
    assert executor.execute_script(request) is True


def test_nonsticky_accelerator_error_does_not_retire_worker(executor):
    request = _queue(executor, "argument.py", "raise torch.AcceleratorError('invalid argument')")
    assert executor.execute_script(request) is False
    assert executor.execute_script(_queue(executor, "next.py", "pass")) is True


def test_failure_is_persisted_before_exception_cleanup(executor, monkeypatch):
    from dex_scale.sim_worker import script_executor

    request = _queue(executor, 'startup_failure.py', "raise ValueError('startup cause')")
    original = script_executor._clear_exception_frames
    recorded = []

    def check_recorded(exc):
        path = executor.failed_dir / 'startup_failure.error'
        recorded.append(path.read_text() if path.exists() else '')
        original(exc)

    monkeypatch.setattr(script_executor, '_clear_exception_frames', check_recorded)
    assert not executor.execute_script(request)
    assert recorded and 'ValueError: startup cause' in recorded[0]
