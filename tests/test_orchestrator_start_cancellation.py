"""Final shutdown cancels startup before it submits further rollout work."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.orchestration import base_orchestrator
from dex_scale.orchestration.base_orchestrator import BaseOrchestrator


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.on_sleep = lambda: None

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.now += delay
        self.on_sleep()


@pytest.fixture
def starting(monkeypatch, tmp_path):
    owner = object.__new__(BaseOrchestrator)
    owner.run_name = "test-job"
    owner.logdir = str(tmp_path)   # no launch record: playback presets are not recorded
    owner.shutdown_requested = False
    owner.running = False
    owner.distributed = False
    owner.learner_timeout = 30.0
    owner.effective_startup_timeout = 30.0   # = learner_timeout with the barrier off
    owner.num_rollout_workers = 2
    owner.rollout_gpus = ["cuda:0"]
    owner.learner_manager = Mock()
    owner.learner_manager.start.return_value = True
    owner.learner_manager.wait_for_ready.return_value = True
    owner.worker_discovery = Mock()
    owner.worker_discovery.discover_workers.return_value = [{"pid": 1, "gpu_pool": "0"}, {"pid": 2, "gpu_pool": "0"}]
    owner.rollout_manager = Mock()
    owner.rollout_manager.order_workers_for_presets.side_effect = lambda workers: workers
    owner.rollout_manager.create_rollout_assignments.return_value = ["first", "second"]
    owner.rollout_manager.rollout_assignments = {1: "first", 2: "second"}
    owner.rollout_manager.all_failed_on_disk.return_value = False
    owner.rollout_manager.get_failed_rollouts.return_value = []
    owner.shutdown = Mock()
    owner._write_state_file = Mock()
    owner._get_rollout_script_path = Mock(return_value="rollout.py")
    clock = Clock()
    monkeypatch.setattr(base_orchestrator, "time", clock)
    controller = Mock()
    monkeypatch.setattr(base_orchestrator, "LearnerControl", Mock(return_value=controller))
    monitor = Mock()
    monkeypatch.setattr(base_orchestrator, "threading", SimpleNamespace(Thread=monitor))
    return SimpleNamespace(owner=owner, clock=clock, controller=controller, monitor=monitor)


def test_stop_before_start_does_not_spawn_learner(starting):
    owner = starting.owner
    owner.shutdown_requested = True
    assert owner.start() is False
    owner.shutdown.assert_called_once()
    owner.learner_manager.start.assert_not_called()
    owner.rollout_manager.submit_rollout_assignment.assert_not_called()


def test_stop_during_control_binding_does_not_spawn_learner(starting):
    owner = starting.owner
    starting.controller.start.side_effect = lambda: setattr(owner, "shutdown_requested", True)
    assert owner.start() is False
    owner.learner_manager.start.assert_not_called()
    owner.shutdown.assert_called_once()


def test_stop_after_learner_launch_skips_worker_discovery(starting):
    owner = starting.owner

    def spawn(**kwargs):
        owner.shutdown_requested = True
        return True

    owner.learner_manager.start.side_effect = spawn
    assert owner.start() is False
    owner.worker_discovery.discover_workers.assert_not_called()
    owner.rollout_manager.submit_rollout_assignment.assert_not_called()
    owner.shutdown.assert_called_once()


def test_discovery_sleep_cancels_within_one_poll(starting):
    owner = starting.owner
    owner.worker_discovery.discover_workers.return_value = []
    starting.clock.on_sleep = lambda: setattr(owner, "shutdown_requested", True)
    assert owner.start() is False
    assert starting.clock.now <= 0.1
    owner.worker_discovery.discover_workers.assert_called_once()
    owner.rollout_manager.create_rollout_assignments.assert_not_called()
    owner.learner_manager.wait_for_ready.assert_not_called()
    owner.shutdown.assert_called_once()


def test_discovery_cadence_stays_fifteen_seconds(starting):
    owner = starting.owner
    owner.worker_discovery.discover_workers.side_effect = [[], owner.worker_discovery.discover_workers.return_value]
    assert owner.start() is True
    assert starting.clock.now == pytest.approx(15.0)
    assert max(starting.clock.sleeps) <= 0.1
    assert owner.worker_discovery.discover_workers.call_count == 2
    assert owner.rollout_manager.submit_rollout_assignment.call_count == 2
    owner.shutdown.assert_not_called()


def test_stop_during_submission_prevents_remaining_work(starting):
    owner = starting.owner
    owner.rollout_manager.submit_rollout_assignment.side_effect = lambda *args: setattr(owner, "shutdown_requested", True)
    assert owner.start() is False
    owner.rollout_manager.submit_rollout_assignment.assert_called_once_with("first", "rollout.py")
    owner.learner_manager.wait_for_ready.assert_not_called()
    owner.shutdown.assert_called_once()


def test_initial_readiness_wait_observes_shutdown(starting):
    owner = starting.owner

    def wait(*, timeout, abort_check_fn):
        assert timeout == 30.0
        assert not abort_check_fn()
        owner.shutdown_requested = True
        assert abort_check_fn()
        return False

    owner.learner_manager.wait_for_ready.side_effect = wait
    assert owner.start() is False
    starting.monitor.assert_not_called()
    owner.shutdown.assert_called_once()


def test_shutdown_wins_a_simultaneous_readiness_signal(starting):
    owner = starting.owner

    def wait(**kwargs):
        owner.shutdown_requested = True
        return True

    owner.learner_manager.wait_for_ready.side_effect = wait
    assert owner.start() is False
    assert not owner.running
    starting.monitor.assert_not_called()
    owner.shutdown.assert_called_once()


def test_readiness_still_aborts_when_all_rollouts_fail(starting):
    owner = starting.owner
    owner.rollout_manager.all_failed_on_disk.return_value = True

    def wait(*, timeout, abort_check_fn):
        assert abort_check_fn()
        return False

    owner.learner_manager.wait_for_ready.side_effect = wait
    assert owner.start() is False
    owner.shutdown.assert_called_once()


def test_rollout_reload_failure_is_reported_instead_of_timeout(starting, capsys):
    owner = starting.owner
    owner.learner_manager.wait_for_ready.return_value = False
    owner.rollout_manager.get_failed_rollouts.return_value = [
        SimpleNamespace(worker_id=42, last_error='Reload failed: invalid reward module; worker tainted')]
    assert owner.start() is False
    output = capsys.readouterr().out
    assert 'invalid reward module' in output
    assert 'Learner buffer timeout' not in output
    assert 'worker 42' in owner._failure_reason
