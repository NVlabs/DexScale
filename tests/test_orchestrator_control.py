"""Local lifecycle control stays responsive and preserves rollout processes."""

import json
import os
import socket
import threading
from unittest.mock import Mock

import pytest

from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.orchestration.control import LearnerControl, control_path, request_control
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment


@pytest.fixture
def controlled(tmp_path, monkeypatch):
    monkeypatch.setattr("dex_scale.orchestration.control.CONTROL_DIRECTORY", tmp_path)
    owner = object.__new__(BaseOrchestrator)
    owner.running = True
    owner.shutdown_requested = False
    owner._learner_monitor_paused = False
    owner._learner_lifecycle_lock = threading.RLock()
    owner.experiment_name = "example"
    owner.run_name = "example_run"
    owner.rollout_stage = "reuse"
    owner.rank, owner.world_size = 0, 1
    owner.learner_gpus = ["cuda:0"]
    owner.learner_timeout = 10
    owner.effective_startup_timeout = 10   # barrier off: restart / replacement waits use the node-local budget
    owner._write_state_file = Mock()
    owner.rollout_manager = Mock()
    owner.rollout_manager.get_active_rollouts.return_value = []
    state = {"pid": 123, "alive": True, "state": "ready", "generation": "first", "restart_supported": True,
             "training_started": False}
    manager = owner.learner_manager = Mock()
    manager.buffer_name = f"live-control-test-{os.getpid()}"
    manager.lifecycle_status.side_effect = lambda: dict(state)
    manager.validate_restart.return_value = "a" * 64
    manager.get_exit_code.return_value = None

    def stop(**kwargs):
        state.update(alive=False, state="waiting")
        return True

    def start(**kwargs):
        state.update(pid=456, alive=True, state="ready", generation="second")
        return True

    manager.stop.side_effect = stop
    manager.start_replacement.side_effect = start
    manager.wait_for_ready.return_value = True
    control = LearnerControl(owner)
    control.start()
    yield owner, state, control
    control.close()
    assert not control_path(os.getpid()).exists()


def phase(action, **payload):
    return request_control(os.getpid(), action, operation_id="op", **payload)


def prepare(intent="restart", **payload):
    if intent in {"start", "restart"} and "checkpoint" not in payload:
        payload["fresh_start"] = True
    return phase("prepare", intent=intent, **payload)


def test_stop_restart_and_status_use_existing_lifecycle_methods(controlled):
    owner, _, _ = controlled
    assert request_control(os.getpid(), "status")["learner"]["run_name"] == "example_run"
    assert prepare("stop")["ok"] and phase("stop")["ok"]
    paused = phase("complete")
    assert paused["ok"] and paused["learner"]["monitor_paused"]
    assert not paused["learner"]["learner_alive"]
    assert prepare(checkpoint="/remote/checkpoint.pth")["ok"]
    assert phase("stop")["ok"] and phase("start")["ok"]
    restored = phase("complete")
    assert restored["ok"] and not restored["learner"]["monitor_paused"]
    assert restored["learner"]["generation"] == "second"
    assert restored["learner"]["active_command"] is None
    owner.learner_manager.start_replacement.assert_called_once_with(
        checkpoint="/remote/checkpoint.pth", fresh_start=False, learner_config=None,
        expected_learner_config_digest="a" * 64
    )
    assert all(call[0] == "get_active_rollouts" for call in owner.rollout_manager.mock_calls)


def test_status_reports_active_rollout_placement_after_retirement(
    controlled: tuple[BaseOrchestrator, dict[str, str | int | bool], LearnerControl],
) -> None:
    owner, _, _ = controlled
    owner.rollout_manager = RolloutManager(["Ant"], 16, "placement")
    owner.rollout_manager.rollout_assignments = {
        worker: RolloutAssignment(worker, gpu, {}, status=status)
        for worker, gpu, status in (
            (1, "cuda:2", ProcessStatus.RUNNING),
            (2, "cuda:2", ProcessStatus.RUNNING),
            (3, "cuda:10", ProcessStatus.STARTING),
            (4, "cuda:3", ProcessStatus.STOPPED),
            (5, "cuda:4", ProcessStatus.FAILED),
        )
    }
    assert request_control(os.getpid(), "status")["learner"]["rollout_gpus"] == ["cuda:2", "cuda:10"]
    del owner.rollout_manager.rollout_assignments[1]
    del owner.rollout_manager.rollout_assignments[2]
    assert request_control(os.getpid(), "status")["learner"]["rollout_gpus"] == ["cuda:10"]
    owner.rollout_manager.rollout_assignments[3].status = ProcessStatus.STOPPED
    assert request_control(os.getpid(), "status")["learner"]["rollout_gpus"] == []


def test_start_uses_stopped_experiment_without_another_stop(controlled):
    owner, _, _ = controlled
    assert prepare("stop")["ok"] and phase("stop")["ok"] and phase("complete")["ok"]
    owner.learner_manager.stop.reset_mock()
    prepared = prepare("start", learner_config="/configs/learner.yaml")
    assert prepared["ok"]
    assert prepared["learner"]["operation"]["config_digest"] == "a" * 64
    assert phase("start")["ok"] and phase("complete")["ok"]
    owner.learner_manager.stop.assert_not_called()
    owner.learner_manager.start_replacement.assert_called_once_with(
        checkpoint=None, fresh_start=True, learner_config="/configs/learner.yaml",
        expected_learner_config_digest="a" * 64)
    assert all(call[0] == "get_active_rollouts" for call in owner.rollout_manager.mock_calls)


def test_start_refuses_live_learner_before_mutation(controlled):
    owner, _, _ = controlled
    result = prepare("start")
    assert result["status_code"] == 409
    assert not owner._learner_monitor_paused
    owner.learner_manager.stop.assert_not_called()
    owner.learner_manager.start_replacement.assert_not_called()


def test_changed_generation_is_rejected_before_mutation(controlled):
    owner, _, _ = controlled
    result = prepare(expected_generation="old")
    assert result["status_code"] == 409
    assert not owner._learner_monitor_paused
    owner.learner_manager.stop.assert_not_called()


def test_prepare_publication_failure_restores_monitor(controlled):
    owner, _, _ = controlled
    owner._write_state_file.side_effect = OSError("disk full")
    assert prepare()["status_code"] == 500
    assert not owner._learner_monitor_paused
    assert request_control(os.getpid(), "status")["learner"]["operation"] is None
    owner.learner_manager.stop.assert_not_called()


def test_status_remains_available_and_overlapping_mutation_is_refused(controlled):
    owner, state, _ = controlled
    started, finish = threading.Event(), threading.Event()
    results = []
    assert prepare()["ok"] and phase("stop")["ok"]

    def start(**kwargs):
        started.set()
        assert finish.wait(3)
        state.update(alive=True, state="ready")
        return True

    owner.learner_manager.start_replacement.side_effect = start
    thread = threading.Thread(target=lambda: results.append(phase("start")))
    thread.start()
    try:
        assert started.wait(2)
        assert request_control(os.getpid(), "status")["learner"]["active_command"] == "start"
        assert phase("abort")["status_code"] == 409
        owner.learner_manager.stop.assert_called_once()
    finally:
        finish.set()
        thread.join(3)
    assert results[0]["ok"]


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "delete"},
        {"action": []},
        {"action": "stop", "checkpoint": "x"},
        {"action": "prepare", "intent": [], "operation_id": "op"},
        {"action": "prepare", "intent": "restart", "operation_id": "op"},
        {"action": "prepare", "intent": "restart", "operation_id": "op", "fresh_start": "false"},
        {"action": "prepare", "intent": "restart", "operation_id": "op", "fresh_start": True, "checkpoint": "x"},
        {"action": "prepare", "intent": "restart", "operation_id": "op", "fresh_start": True, "config": "other.yaml"},
    ],
)
def test_invalid_requests_cannot_change_training(controlled, payload):
    owner, _, _ = controlled
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(control_path(os.getpid())))
        client.sendall(json.dumps(payload).encode() + b"\n")
        reply = json.loads(client.makefile("rb").readline())
    assert reply["status_code"] == 400
    owner.learner_manager.stop.assert_not_called()
    owner.learner_manager.start_replacement.assert_not_called()


def test_transport_timeout_does_not_cancel_or_repeat_operation(controlled):
    owner, state, control = controlled
    started, finish = threading.Event(), threading.Event()
    assert prepare("stop")["ok"]

    def stop(**kwargs):
        started.set()
        assert finish.wait(3)
        state.update(alive=False, state="waiting")
        return True

    owner.learner_manager.stop.side_effect = stop
    try:
        with pytest.raises(TimeoutError):
            phase("stop", timeout=0.02)
        assert started.is_set()
        assert request_control(os.getpid(), "status")["learner"]["active_command"] == "stop"
    finally:
        finish.set()
    with control._mutation:
        owner.learner_manager.stop.assert_called_once()


@pytest.mark.parametrize("was_monitor_paused", [False, True])
def test_abort_prepared_restores_monitor_without_stopping_learner(controlled, was_monitor_paused):
    owner, _, _ = controlled
    owner._learner_monitor_paused = was_monitor_paused
    assert prepare()["ok"] and phase("abort")["ok"]
    assert owner._learner_monitor_paused == was_monitor_paused
    owner.learner_manager.stop.assert_not_called()


def test_abort_prepared_after_natural_exit_releases_reservation(controlled):
    owner, state, _ = controlled
    assert prepare()["ok"]
    state.update(alive=False, state="waiting")
    aborted = phase("abort")
    assert aborted["ok"] and aborted["learner"]["operation"] is None
    assert aborted["learner"]["monitor_paused"]
    owner.learner_manager.stop.assert_not_called()
    assert prepare("start")["ok"]
    assert phase("start")["ok"] and phase("complete")["ok"]


@pytest.mark.parametrize("ready", [False, True])
def test_abort_failed_cohort_start_stops_replacement_before_releasing_reservation(controlled, ready):
    owner, state, _ = controlled
    assert prepare()["ok"] and phase("stop")["ok"]
    owner.learner_manager.wait_for_ready.return_value = ready
    assert phase("start")["ok"] == ready
    assert state["alive"]
    result = phase("abort")
    assert result["ok"] and not state["alive"]
    assert result["learner"]["monitor_paused"] and result["learner"]["operation"] is None
    assert all(call[0] == "get_active_rollouts" for call in owner.rollout_manager.mock_calls)


def test_abort_keeps_reservation_when_replacement_cannot_drain(controlled):
    owner, state, _ = controlled
    assert prepare()["ok"] and phase("stop")["ok"] and phase("start")["ok"]
    owner.learner_manager.stop.side_effect = lambda **kwargs: False
    result = phase("abort")
    assert result["status_code"] == 409
    assert result["learner"]["operation"]["id"] == "op"
    assert state["alive"] and owner._learner_monitor_paused


def test_peer_pid_must_match_the_managed_process(controlled, monkeypatch):
    path = control_path(os.getpid())
    monkeypatch.setattr("dex_scale.orchestration.control.control_path", lambda pid: path)
    with pytest.raises(RuntimeError, match="PID"):
        request_control(os.getpid() + 1, "status")


def test_direct_multinode_restart_cannot_stop_one_node(controlled):
    owner, _, _ = controlled
    owner.world_size = 2
    with pytest.raises(ValueError, match="multi-node"):
        owner.restart_learner(fresh_start=True)
    owner.learner_manager.stop.assert_not_called()
    owner.learner_manager.restart.assert_not_called()


def test_multinode_stop_requires_cohort_preparation(controlled):
    owner, _, _ = controlled
    owner.world_size = 2
    with pytest.raises(ValueError, match="multi-node"):
        owner.stop_learner()
    owner.learner_manager.stop.assert_not_called()
    assert prepare("stop")["ok"] and phase("stop")["ok"]


def test_live_modify_round_trip_and_reserved_restart_rejection(controlled):
    owner, _, control = controlled
    outcome = {"ok": True, "operation_id": "live", "iteration": 5, "changes": {"num_epochs": 2}}
    owner.modify_learner = Mock(return_value=outcome)
    payload = {"operation_id": "live", "experiment": {"task_args": {"algo_cfg.num_epochs": 2}},
               "generations": {"0": "first"}, "checkpoint": None, "restore_training_state": False}
    response = request_control(os.getpid(), "modify", **payload)
    assert response["ok"] and response["learner"]["modification"] == outcome
    owner.modify_learner.assert_called_once()
    assert control.status()["active_command"] is None
    assert prepare()["ok"]
    owner.modify_learner.reset_mock()
    refused = request_control(os.getpid(), "modify", **payload)
    assert refused["status_code"] == 409
    owner.modify_learner.assert_not_called()


def test_rollout_mutations_are_journaled_by_operation_id_and_never_re_applied(controlled):
    owner, _, control = controlled
    owner.rollout_status = Mock(return_value=[])
    gate = threading.Event()
    record = {"worker_id": 7, "gpu": "cuda:1", "task": "Ant", "rollout_idx": 1, "status": "starting"}

    def slow_add(task, gpu, **kwargs):
        gate.wait(5)
        return record

    owner.add_rollout = Mock(side_effect=slow_add)
    results = {}
    worker = threading.Thread(
        target=lambda: results.update(first=request_control(os.getpid(), "rollout_add", operation_id="op1", task="Ant", gpu="cuda:1")))
    worker.start()
    for _ in range(100):
        if owner.add_rollout.call_count:
            break
        threading.Event().wait(0.02)
    # The same id while it runs: a poll, not a second mutation. A fresh id is refused while the lock is held.
    again = request_control(os.getpid(), "rollout_add", operation_id="op1", task="Ant", gpu="cuda:1")
    assert again["ok"] and again["operation"]["phase"] == "running" and "rollout" not in again
    polled = request_control(os.getpid(), "rollout_operation", operation_id="op1")
    assert polled["ok"] and polled["operation"]["phase"] == "running"
    other = request_control(os.getpid(), "rollout_add", operation_id="op2", task="Ant", gpu="cuda:2")
    assert not other["ok"] and other["status_code"] == 409 and other["active_command"] == "rollout_add"
    gate.set()
    worker.join(5)
    assert results["first"]["ok"] and results["first"]["rollout"] == record
    done = request_control(os.getpid(), "rollout_operation", operation_id="op1")
    assert done["ok"] and done["operation"]["phase"] == "complete" and done["rollout"] == record
    replay = request_control(os.getpid(), "rollout_add", operation_id="op1", task="Ant", gpu="cuda:1")
    assert replay["ok"] and replay["rollout"] == record
    assert owner.add_rollout.call_count == 1
    unknown = request_control(os.getpid(), "rollout_operation", operation_id="never")
    assert not unknown["ok"] and unknown["status_code"] == 404
    assert request_control(os.getpid(), "status")["learner"]["active_command"] is None


def test_failed_rollout_mutations_keep_their_outcome_in_the_journal(controlled):
    owner, _, control = controlled
    owner.rollout_status = Mock(return_value=[])
    owner.remove_rollout = Mock(side_effect=ValueError("no rollout found for gpu=cuda:9"))
    first = request_control(os.getpid(), "rollout_remove", operation_id="rm1", gpu="cuda:9")
    assert not first["ok"] and first["status_code"] == 400
    again = request_control(os.getpid(), "rollout_operation", operation_id="rm1")
    assert not again["ok"] and again["status_code"] == 400 and again["operation"]["phase"] == "failed"
    assert "no rollout found" in again["error"]
    assert owner.remove_rollout.call_count == 1


def test_journal_rejects_same_id_with_a_different_command(controlled):
    owner, _, control = controlled
    owner.add_rollout = Mock(return_value={"worker_id": 7})
    owner.rollout_status = Mock(return_value=[])
    payload = {"operation_id": "same", "task": "Ant", "gpu": "cuda:1"}
    assert control.execute("rollout_add", payload)["ok"]
    for action, changed in (("rollout_add", {**payload, "gpu": "cuda:2"}),
                            ("rollout_remove", {"operation_id": "same", "worker_id": 7})):
        response = control.execute(action, changed)
        assert not response["ok"] and response["status_code"] == 409
    owner.add_rollout.assert_called_once()


def test_journal_rechecks_after_waiting_to_acquire_mutation_lock(controlled):
    owner, _, control = controlled
    owner.add_rollout = Mock(return_value={"worker_id": 7})
    owner.rollout_status = Mock(return_value=[])
    reached, resume = threading.Event(), threading.Event()
    lock = threading.Lock()

    class DelayedLock:
        def acquire(self, **kwargs):
            if threading.current_thread().name == "delayed":
                reached.set()
                assert resume.wait(5)
            return lock.acquire(**kwargs)

        def release(self):
            lock.release()

    control._mutation = DelayedLock()
    payload = {"operation_id": "same", "task": "Ant", "gpu": "cuda:1"}
    result = []
    thread = threading.Thread(name="delayed", target=lambda: result.append(control.execute("rollout_add", payload)))
    thread.start()
    try:
        assert reached.wait(5)
        assert control.execute("rollout_add", payload)["ok"]
    finally:
        resume.set()
        thread.join(5)
    assert result[0]["ok"]
    owner.add_rollout.assert_called_once()
