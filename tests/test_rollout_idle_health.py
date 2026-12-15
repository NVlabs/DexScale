import time
from unittest.mock import Mock

from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment


def _idle_worker_manager(tmp_path, monkeypatch, *, start_time=100.0):
    manager = RolloutManager(tasks=["Ant"], envs_per_rollout=4, buffer_name="replay", enable_http=True)
    request = RolloutAssignment(100, "cuda:0", {"pid": 100, "port": 9100}, task="Ant")
    manager.rollout_assignments = {100: request}
    request.status, request.script_path, request.start_time = (
        ProcessStatus.RUNNING,
        str(tmp_path / "rollout_request_100.py"),
        start_time,
    )
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.project_root", lambda: tmp_path)
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.os.kill", lambda *_: None)
    response = Mock(status_code=200)
    response.json.return_value = {"is_busy": False}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    return manager, request


def test_a_timestamped_finished_marker_is_still_this_collectors_marker(tmp_path, monkeypatch):
    # The worker renames to <stem>_<timestamp>.py on a name collision (re-admitted collector on the
    # same worker); health checks must still find the completion.
    manager, request = _idle_worker_manager(tmp_path, monkeypatch)
    done = tmp_path / "logs" / "dex_workers" / "script_completed_100"
    done.mkdir(parents=True)
    (done / "rollout_request_100_20261008_185436.py").write_text("")
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.STOPPED
    other = tmp_path / "other"
    manager, request = _idle_worker_manager(other, monkeypatch)
    failed = other / "logs" / "dex_workers" / "script_failed_100"
    failed.mkdir(parents=True)
    (failed / "rollout_request_100_20261008_190001.py").write_text("")
    (failed / "rollout_request_100.error").write_text("RuntimeError: boom")
    assert [r.worker_id for r in manager.check_rollout_health()] == [100]
    assert request.status == ProcessStatus.FAILED and request.last_error == "RuntimeError: boom"


def test_an_idle_worker_without_any_marker_fails_the_collector_after_a_grace(tmp_path, monkeypatch):
    manager, request = _idle_worker_manager(tmp_path, monkeypatch, start_time=0.0)
    clock = {"t": 1000.0}
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.time.time", lambda: clock["t"])
    assert manager.check_rollout_health() == [] and request.status == ProcessStatus.RUNNING
    clock["t"] = 1010.0
    assert manager.check_rollout_health() == []
    clock["t"] = 1040.0
    assert [r.worker_id for r in manager.check_rollout_health()] == [100]
    assert request.status == ProcessStatus.FAILED and "no completed/failed marker" in request.last_error


def test_finished_marker_does_not_match_another_invocation(tmp_path):
    from pathlib import Path

    (tmp_path / "rollout_request_100_other.py").write_text("")
    (tmp_path / "rollout_request_1000.py").write_text("")
    assert RolloutManager._finished_marker(tmp_path, Path("rollout_request_100.py"), None) is None


def _busy_worker_manager(tmp_path, monkeypatch, *, start_time=None, executing="rollout_request_7.py"):
    """A local worker that answers busy with this request's script and no heartbeat yet."""
    manager = RolloutManager(tasks=["Ant"], envs_per_rollout=4, buffer_name="replay", enable_http=True)
    request = RolloutAssignment(worker_id=7, dex_worker={"pid": 7, "port": 1}, assigned_gpu="cuda:0")
    request.script_path = "rollout_request_7.py"
    request.start_time = time.time() if start_time is None else start_time
    request.status = ProcessStatus.STARTING
    manager.rollout_assignments[7] = request
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.project_root", lambda: tmp_path)
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.os.kill", lambda *_: None)
    response = Mock(status_code=200)
    response.json.return_value = {"is_busy": True, "currently_executing": executing, "queue_size": 0}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    return manager, request


def test_a_busy_worker_without_a_heartbeat_stays_starting(tmp_path, monkeypatch):
    """The first busy probe used to promote a local collector to RUNNING, which cut the probe timeout to
    10 s and let is_stale restart a collector mid stage build (8063, 2026-10-11)."""
    manager, request = _busy_worker_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "dex_scale.orchestration.rollout_manager.Path.read_text", lambda self: (_ for _ in ()).throw(OSError())
    )
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.STARTING
    assert request.setup_complete is False


def test_a_busy_worker_with_a_fresh_heartbeat_is_running(tmp_path, monkeypatch):
    manager, request = _busy_worker_manager(tmp_path, monkeypatch)
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.Path.read_text", lambda self: str(time.time() + 1.0))
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.RUNNING
    assert request.setup_complete is True


def test_a_starting_collector_times_out_only_after_the_startup_budget(tmp_path, monkeypatch):
    manager, request = _busy_worker_manager(tmp_path, monkeypatch, start_time=0.0)
    manager.startup_timeout = 100.0
    monkeypatch.setattr(
        "dex_scale.orchestration.rollout_manager.Path.read_text", lambda self: (_ for _ in ()).throw(OSError())
    )
    clock = {"t": 99.0}
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.time.time", lambda: clock["t"])
    assert manager.check_rollout_health() == []
    clock["t"] = 101.0
    failed = manager.check_rollout_health()
    assert [r.worker_id for r in failed] == [7]
    assert "heartbeat missing" in request.last_error


def test_restart_is_withdrawn_while_the_worker_still_runs_the_script(tmp_path, monkeypatch):
    """A restart onto a worker that is executing this very script queued a duplicate behind the live
    collector; its death was then read as the task's."""
    manager, request = _busy_worker_manager(tmp_path, monkeypatch)
    request.mark_failed()
    request.last_error = "stale"
    submitted = []
    monkeypatch.setattr(manager, "submit_rollout_assignment", lambda *a, **k: submitted.append(1) or True)
    assert manager.restart_rollout_assignment(request, "rollout.py", available_workers=None) is True
    assert submitted == []
    assert request.status == ProcessStatus.STARTING
    assert request.restart_count == 0


def test_restart_proceeds_when_the_worker_is_idle(tmp_path, monkeypatch):
    manager, request = _idle_worker_manager(tmp_path, monkeypatch)
    request.mark_failed()
    submitted = []
    monkeypatch.setattr(manager, "submit_rollout_assignment", lambda *a, **k: submitted.append(1) or True)
    assert manager.restart_rollout_assignment(request, "rollout.py", available_workers=None) is True
    assert submitted == [1]
    assert request.restart_count == 1


def _starting_remote_collector(monkeypatch, status):
    """A STARTING collector on another node (submitted at t=1000, now t=1400) whose idle worker
    answers ``/status`` with ``status``, the payload ``SimWorkerHTTPAPI._get_worker_status`` builds."""
    manager = RolloutManager(tasks=["Ant"], envs_per_rollout=4, buffer_name="replay", enable_http=True)
    request = RolloutAssignment(
        worker_id=9, dex_worker={"pid": 9, "port": 1, "host": "10.1.2.3"}, assigned_gpu="cuda:4"
    )
    request.script_path = "rollout_request_9.py"
    request.start_time = 1000.0
    request.status = ProcessStatus.STARTING
    manager.rollout_assignments[9] = request
    manager.startup_timeout = 1800.0
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.time.time", lambda: 1400.0)
    response = Mock(status_code=200)
    response.json.return_value = {"is_busy": False, "queue_size": 0, "currently_executing": None, **status}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    return manager, request


def test_a_remote_collector_that_died_during_startup_fails_at_once(monkeypatch):
    """c7 (2026-10-13): three of node B's GraspHold collectors crashed in their first reset; the
    coordinator never saw it (Total Restarts 0) because a STARTING remote request was only
    re-examined at startup_timeout, while the lockstep cohort waited on their empty shards.
    The worker carries the reason in ``last_failure.error`` (the newest ``.error`` file's last line)."""
    manager, request = _starting_remote_collector(
        monkeypatch,
        {
            "script_state": "failed",
            "script_error": "ValueError: Robot reset range cannot provide table clearance",
            "last_failure": {
                "script": "rollout_request_9.py",
                "at": 1300.0,
                "error": "ValueError: Robot reset range cannot provide table clearance",
                "tail": "Traceback (most recent call last):\n  ...\nValueError: Robot reset range cannot provide table clearance",
            },
        },
    )
    failed = manager.check_rollout_health()
    assert [r.worker_id for r in failed] == [9]
    assert request.status == ProcessStatus.FAILED
    assert "table clearance" in request.last_error and "startup" in request.last_error


def test_a_remote_startup_failure_does_not_borrow_another_scripts_reason(monkeypatch):
    """``last_failure`` is the worker's newest failed script of any collector: an earlier crash of
    another submission on that worker is not presented as this one's cause."""
    manager, request = _starting_remote_collector(
        monkeypatch,
        {
            "script_state": "failed",
            "last_failure": {"script": "rollout_request_3.py", "at": 900.0, "error": "CUDA out of memory", "tail": ""},
        },
    )
    assert [r.worker_id for r in manager.check_rollout_health()] == [9]
    assert request.status == ProcessStatus.FAILED
    assert "CUDA" not in request.last_error and "see the worker log" in request.last_error


def test_a_remote_collector_still_queued_during_startup_is_left_alone(monkeypatch):
    manager, request = _starting_remote_collector(monkeypatch, {"queue_size": 1, "script_state": "queued"})
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.STARTING


def test_remote_failure_uses_script_state_without_cross_host_clock(monkeypatch):
    manager, request = _starting_remote_collector(
        monkeypatch,
        {
            "script_state": "failed",
            "script_error": "ValueError: reset failed",
            "last_failure": {"script": "rollout_request_9_123.py", "at": 10.0, "error": "wrong attribution"},
        },
    )
    assert manager.check_rollout_health() == [request]
    assert "reset failed" in request.last_error
    import requests

    assert requests.get.call_count == 1
    assert requests.get.call_args.kwargs["params"] == {"script_name": "rollout_request_9.py"}


def test_remote_unknown_does_not_make_a_second_status_request(monkeypatch):
    manager, request = _starting_remote_collector(monkeypatch, {"script_state": "unknown"})
    manager.check_rollout_health()
    import requests

    assert requests.get.call_count == 1


def test_repeated_remote_submissions_use_distinct_uuid_script_names(monkeypatch):
    import re

    manager = RolloutManager(tasks=["Ant"], envs_per_rollout=4, buffer_name="replay", enable_http=False)
    worker = {"pid": 7, "port": 9000, "host": "remote-worker", "gpu": 0}
    names = []
    monkeypatch.setattr(manager, "_script_args", lambda **kwargs: [])
    monkeypatch.setattr(
        manager, "_submit_via_filesystem", lambda request, template, name, args: names.append(name) or True
    )
    for _ in range(2):
        request = RolloutAssignment(worker_id=7, dex_worker=worker, assigned_gpu="cuda:0")
        assert manager.submit_rollout_assignment(request, "rollout.py")
    assert len(set(names)) == 2
    assert all(re.fullmatch(r"rollout_request_7_[0-9a-f]{32}\.py", name) for name in names)


def test_local_health_probe_uses_filesystem_without_remote_script_lookup(tmp_path, monkeypatch):
    import requests

    manager, _ = _busy_worker_manager(tmp_path, monkeypatch)
    manager.check_rollout_health()
    assert requests.get.call_args.kwargs.get("params") == {}


def test_remote_completion_before_setup_enters_failure_recovery(monkeypatch):
    manager, request = _starting_remote_collector(monkeypatch, {"script_state": "completed"})
    assert manager.check_rollout_health() == [request]
    assert request.status == ProcessStatus.FAILED
    assert "startup" in request.last_error
    assert "completed" in request.last_error
