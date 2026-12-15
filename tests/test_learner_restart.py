"""Learner replacement keeps its simulator workers and discovery input alive."""

import threading
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

from dex_scale.orchestration.learner_manager import LearnerManager

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("profile", [False, True])
def test_explicit_cold_start_and_profiling_bypass_warm_service(tmp_path, monkeypatch, profile):
    from dex_scale.lifecycle.learner_session import LearnerSession

    manager = _manager(profile=profile)
    manager._cleanup_stale_shm = Mock()
    monkeypatch.setattr(
        "dex_scale.orchestration.learner_manager.LearnerSession", lambda name: LearnerSession(name, directory=tmp_path)
    )
    monkeypatch.setenv("DEX_SCALE_WARM_LEARNERS", "/pool-broker.sock")
    if not profile:
        monkeypatch.setenv("DEX_SCALE_COLD_LEARNERS", "1")
    warm = Mock(side_effect=AssertionError("warm service must not be used"))
    cold = Mock()
    monkeypatch.setattr("dex_scale.utils.warm_broker.RemoteWarmProcess", warm)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.subprocess.Popen", cold)
    assert manager.start()
    command = cold.call_args.args[0]
    assert (command[:2] == ["nsys", "profile"]) == profile
    assert "dex_scale.runners.warm_python" not in command
    warm.assert_not_called()


def test_failed_warm_service_never_spawns_cold_learner(tmp_path, monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerSession

    manager = _manager()
    manager._cleanup_stale_shm = Mock()
    monkeypatch.setattr(
        "dex_scale.orchestration.learner_manager.LearnerSession", lambda name: LearnerSession(name, directory=tmp_path)
    )
    monkeypatch.setenv("DEX_SCALE_WARM_LEARNERS", "/missing.sock")
    warm = Mock(side_effect=ConnectionRefusedError("broker unavailable"))
    cold = Mock(side_effect=AssertionError("cold fallback is forbidden"))
    monkeypatch.setattr("dex_scale.utils.warm_broker.RemoteWarmProcess", warm)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.subprocess.Popen", cold)
    assert not manager.start()
    warm.assert_called_once()
    cold.assert_not_called()


def _manager(**overrides):
    options = {
        "task": "test",
        "envs_per_rollout": 64,
        "learner_gpus": ["cuda:0"],
        "logdir": "/tmp/logs",
        "buffer_name": "restart_test",
        "experiment_name": "restart",
    }
    options.update(overrides)
    return LearnerManager(**options)


def test_restart_validates_checkpoint_before_stopping(tmp_path):
    manager = _manager()
    manager.stop = Mock()
    manager.start = Mock()
    with pytest.raises(FileNotFoundError):
        manager.restart(checkpoint=str(tmp_path / "missing.pth"))
    manager.stop.assert_not_called()
    manager.start.assert_not_called()


def test_explicit_fresh_replacement_does_not_resume_own_wandb_run(monkeypatch):
    manager = _manager(resume_own_run=True, wandb_run_id="stable-id")
    manager.start = Mock(return_value=True)
    session = Mock()
    session.read.return_value = SimpleNamespace(state="waiting")
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", lambda _: session)
    assert manager.start_replacement(fresh_start=True)
    assert "--resume_own_run" not in manager._build_learner_args()


def test_restart_rejects_unknown_or_topology_overrides_before_stopping(tmp_path):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    manager = _manager()
    manager.stop = Mock()
    for override in (
        {"process": None},
        {"buffer_name": "other"},
        {"typo": 1},
        {"task_args": ["algo_cfg.lr=0.001"]},
        {"config_file": "different.yaml"},
    ):
        with pytest.raises(ValueError, match="override"):
            manager.restart(checkpoint=str(checkpoint), **override)
    manager.stop.assert_not_called()


def test_restart_waits_for_exit_and_preserves_environment_discovery(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    manager = _manager()
    events = []
    manager.stop = Mock(side_effect=lambda **kw: events.append("stop") or True)
    manager.process = Mock()
    manager.process.poll.return_value = 0
    manager.start = Mock(side_effect=lambda **kw: events.append(kw) or True)
    session = Mock()
    session.read.return_value.state = "waiting"
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    assert manager.restart(checkpoint=str(checkpoint), wandb_name="replacement")
    assert events == ["stop", {"output_callback": None, "preserve_env_info": True}]
    assert manager.checkpoint == str(checkpoint)
    assert manager.wandb_name == "replacement"


def test_restart_refuses_to_replace_an_owner_that_has_not_exited(tmp_path):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    manager = _manager()
    manager.stop = Mock(return_value=True)
    manager.process = Mock()
    manager.process.poll.return_value = None
    manager.start = Mock()
    assert manager.restart(checkpoint=str(checkpoint)) is False
    manager.start.assert_not_called()


def test_restart_does_not_launch_after_failed_stop(tmp_path):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    manager = _manager()
    manager.stop = Mock(return_value=False)
    manager.start = Mock()
    assert manager.restart(checkpoint=str(checkpoint)) is False
    manager.start.assert_not_called()


def test_cleanup_preserves_env_info_only_when_requested(tmp_path, monkeypatch):
    manager = _manager()
    env_info = tmp_path / "restart_test_env_info.json"
    old_config = tmp_path / "restart_test_config.json"
    env_info.write_text("environment dimensions")
    old_config.write_text("old owner")
    monkeypatch.setattr(
        "dex_scale.orchestration.learner_manager.glob.glob", lambda pattern: [str(env_info), str(old_config)]
    )
    manager._cleanup_stale_shm(preserve_env_info=True)
    assert env_info.read_text() == "environment dimensions"
    assert not old_config.exists()


def test_start_never_cleans_shared_memory_under_a_running_owner(monkeypatch):
    manager = _manager()
    manager.process = Mock()
    manager.process.poll.return_value = None
    manager._cleanup_stale_shm = Mock()
    monkeypatch.setattr("dex_scale.utils.warm_broker.RemoteWarmProcess", Mock())
    with pytest.raises(RuntimeError, match="running"):
        manager.start()
    manager._cleanup_stale_shm.assert_not_called()


@pytest.mark.parametrize("state", ["ready", "draining", "stopped", "starting"])
def test_restart_requires_verified_drain_before_new_owner(tmp_path, monkeypatch, state):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    manager = _manager()
    manager.stop = Mock(return_value=True)
    manager.process = Mock()
    manager.process.poll.return_value = 0
    manager.start = Mock()
    session = Mock()
    session.read.return_value = SimpleNamespace(state=state)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    with pytest.raises(RuntimeError, match="clean IPC drain"):
        manager.restart(checkpoint=str(checkpoint))
    manager.start.assert_not_called()


def test_fresh_restart_requires_explicit_choice():
    manager = _manager()
    manager.stop = Mock()
    with pytest.raises(ValueError, match="checkpoint"):
        manager.restart()
    manager.stop.assert_not_called()
    manager.validate_restart(checkpoint=None, fresh_start=True)


@pytest.mark.parametrize("options", [{"distributed": True}, {"learner_gpus": ["cuda:0", "cuda:1"]}])
def test_restart_validation_accepts_distributed_learner_groups(options):
    manager = _manager(**options)
    manager.stop = Mock()
    manager.validate_restart(checkpoint=None, fresh_start=True)
    manager.stop.assert_not_called()


def _orchestrator():
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

    orchestrator = object.__new__(BaseOrchestrator)
    orchestrator.running = True
    orchestrator.world_size = 1
    orchestrator.shutdown_requested = False
    orchestrator._learner_lifecycle_lock = threading.RLock()
    orchestrator._rollout_mutation_lock = threading.RLock()
    orchestrator._learner_monitor_paused = False
    orchestrator.learner_manager = Mock()
    orchestrator.rollout_manager = Mock()
    orchestrator.rollout_manager.rollout_assignments = {}
    orchestrator.learner_timeout = 30
    orchestrator.effective_startup_timeout = 30   # barrier off: the restart wait is the node-local budget
    orchestrator._write_state_file = Mock()
    return orchestrator


def test_orchestrator_restart_keeps_rollout_scripts_running():
    orchestrator = _orchestrator()
    assert orchestrator.restart_learner(fresh_start=True)
    orchestrator.rollout_manager.assert_not_called()
    assert orchestrator.rollout_manager.mock_calls == []
    orchestrator.learner_manager.restart.assert_called_once_with(checkpoint=None, fresh_start=True)
    orchestrator.learner_manager.wait_for_ready.assert_called_once_with(timeout=30, abort_check_fn=ANY)
    orchestrator._write_state_file.assert_called_once()
    assert orchestrator._learner_monitor_paused is False


def test_orchestrator_can_stop_learner_and_leave_scripts_loaded():
    orchestrator = _orchestrator()
    assert orchestrator.stop_learner()
    assert orchestrator._learner_monitor_paused is True
    orchestrator.learner_manager.stop.assert_called_once_with(sigint_timeout=60.0)
    assert orchestrator.rollout_manager.mock_calls == []
    orchestrator.learner_manager.request_experiment_stop.assert_not_called()


@pytest.mark.parametrize("failure", ["restart", "ready"])
def test_failed_replacement_leaves_scripts_waiting_for_retry(failure):
    orchestrator = _orchestrator()
    method = (
        orchestrator.learner_manager.restart if failure == "restart" else orchestrator.learner_manager.wait_for_ready
    )
    method.return_value = False
    assert not orchestrator.restart_learner(fresh_start=True)
    assert orchestrator._learner_monitor_paused is True
    assert orchestrator.rollout_manager.mock_calls == []
    method.return_value = True
    assert orchestrator.restart_learner(fresh_start=True)
    assert orchestrator._learner_monitor_paused is False


def test_monitor_keeps_running_through_intentional_learner_pause(monkeypatch):
    orchestrator = _orchestrator()
    orchestrator.stop_learner()
    orchestrator.learner_manager.is_alive.return_value = False
    orchestrator.learner_manager.get_exit_code.return_value = -2
    orchestrator.status_reporter = Mock()
    orchestrator.shutdown = Mock()
    ticks = []

    def tick(delay):
        ticks.append(delay)
        assert orchestrator._learner_monitor_paused
        if len(ticks) == 3:
            orchestrator.running = False

    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", tick)
    assert orchestrator.run() == 0
    assert len(ticks) == 3
    orchestrator.learner_manager.get_exit_code.assert_not_called()
    orchestrator.rollout_manager.stop_all_rollouts.assert_not_called()


def test_final_shutdown_stops_paused_experiment():
    orchestrator = _orchestrator()
    orchestrator._learner_monitor_paused = True
    orchestrator._shutdown_complete = False
    orchestrator._monitor_triggered_shutdown = False
    orchestrator.status_reporter = Mock()
    orchestrator.shutdown()
    orchestrator.learner_manager.request_experiment_stop.assert_called_once()
    orchestrator.rollout_manager.stop_all_rollouts.assert_called_once_with(wait_for_idle=False)
    orchestrator.learner_manager.stop.assert_called_once()
    assert orchestrator._shutdown_complete


@pytest.mark.parametrize("failure", ["request", "not_requested", "stop"])
def test_final_shutdown_reaches_cleanup_after_control_failure(failure: str) -> None:
    orchestrator = _orchestrator()
    orchestrator._shutdown_complete = False
    orchestrator._monitor_triggered_shutdown = True
    orchestrator.learner_graceful_exit_timeout = 0.1
    orchestrator.status_reporter = Mock()
    manager = orchestrator.learner_manager
    manager.stop.return_value = failure != "stop"
    if failure == "request":
        manager.request_experiment_stop.side_effect = RuntimeError("control unavailable")
    elif failure == "not_requested":
        manager.request_experiment_stop.return_value = False
    orchestrator.shutdown()
    orchestrator.rollout_manager.stop_all_rollouts.assert_called_once_with(wait_for_idle=False)
    manager.stop.assert_called_once()
    if failure != "stop":
        manager.wait_for_exit.assert_not_called()
        assert orchestrator._shutdown_complete
    else:
        assert not orchestrator._shutdown_complete
        assert "cleanup" in orchestrator._failure_reason
    if failure == "request":
        assert "control unavailable" in orchestrator._failure_reason


def test_final_shutdown_cancels_replacement_readiness_wait():
    orchestrator = _orchestrator()
    orchestrator._shutdown_complete = False
    orchestrator._monitor_triggered_shutdown = False
    orchestrator.status_reporter = Mock()
    waiting = threading.Event()
    cancelled = threading.Event()
    release = threading.Event()
    results = []

    def wait_for_ready(*, timeout, abort_check_fn=None):
        waiting.set()
        while not release.wait(0.01):
            if abort_check_fn is not None and abort_check_fn():
                cancelled.set()
                return False
        return False

    orchestrator.learner_manager.wait_for_ready.side_effect = wait_for_ready
    replacement = threading.Thread(target=lambda: results.append(orchestrator.restart_learner(fresh_start=True)))
    shutdown = threading.Thread(target=orchestrator.shutdown)
    replacement.start()
    try:
        assert waiting.wait(2)
        shutdown.start()
        assert cancelled.wait(2), "shutdown must cancel setup without waiting for the lifecycle lock"
        replacement.join(timeout=2)
        shutdown.join(timeout=2)
        assert not replacement.is_alive() and not shutdown.is_alive()
        assert results == [False]
        orchestrator.learner_manager.request_experiment_stop.assert_called_once()
        orchestrator.rollout_manager.stop_all_rollouts.assert_called_once_with(wait_for_idle=False)
        orchestrator.learner_manager.stop.assert_called_once()
        assert orchestrator._shutdown_complete
    finally:
        release.set()
        replacement.join(timeout=2)
        if shutdown.ident is not None:
            shutdown.join(timeout=2)


def test_orchestrator_restart_serializes_with_learner_monitor():
    orchestrator = _orchestrator()
    entered = threading.Event()
    finish = threading.Event()

    def restart(**kwargs):
        entered.set()
        assert finish.wait(2)
        return True

    orchestrator.learner_manager.restart.side_effect = restart
    thread = threading.Thread(target=orchestrator.restart_learner, kwargs={"fresh_start": True})
    thread.start()
    try:
        assert entered.wait(2)
        assert not orchestrator._learner_lifecycle_lock.acquire(blocking=False)
    finally:
        finish.set()
        thread.join(2)
    assert not thread.is_alive()


def test_orchestrator_cannot_restart_after_final_shutdown():
    orchestrator = _orchestrator()
    orchestrator.shutdown_requested = True
    with pytest.raises(RuntimeError, match="stopped"):
        orchestrator.restart_learner(fresh_start=True)
    orchestrator.learner_manager.restart.assert_not_called()


def test_initial_start_refuses_another_live_owner_before_cleanup(tmp_path, monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerSession

    owner = LearnerSession("restart_test", directory=tmp_path)
    owner.begin()
    manager = _manager()
    manager._cleanup_stale_shm = Mock()
    monkeypatch.setattr(
        "dex_scale.orchestration.learner_manager.LearnerSession", lambda name: LearnerSession(name, directory=tmp_path)
    )
    spawn = Mock()
    monkeypatch.setattr("dex_scale.utils.warm_broker.RemoteWarmProcess", spawn)
    try:
        with pytest.raises(RuntimeError, match="live learner owner"):
            manager.start()
        manager._cleanup_stale_shm.assert_not_called()
        spawn.assert_not_called()
    finally:
        owner.release_owner()


def test_cleanup_holds_owner_reservation_until_all_stale_files_are_removed(tmp_path, monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerSession

    manager = _manager()
    monkeypatch.setattr(
        "dex_scale.orchestration.learner_manager.LearnerSession", lambda name: LearnerSession(name, directory=tmp_path)
    )

    def cleanup(**kwargs):
        contender = LearnerSession("restart_test", directory=tmp_path)
        with pytest.raises(RuntimeError, match="live learner owner"):
            contender.begin()

    manager._cleanup_stale_shm = Mock(side_effect=cleanup)
    spawn = Mock()
    monkeypatch.setattr("dex_scale.utils.warm_broker.RemoteWarmProcess", spawn)
    monkeypatch.setenv("DEX_SCALE_WARM_LEARNERS", "/tmp/test-broker.sock")
    assert manager.start()
    manager._cleanup_stale_shm.assert_called_once_with(preserve_env_info=False)
    spawn.assert_called_once()


def test_experiment_stop_cannot_stop_another_managers_owner(tmp_path, monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerEndpoint

    manager = _manager()
    manager.process = Mock(pid=100)
    session = Mock()
    session.read.return_value = LearnerEndpoint("other-generation", 200, "ready")
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.getpgid", lambda pid: 200)
    assert manager.request_experiment_stop() is False
    session.stop.assert_not_called()


def test_experiment_stop_can_stop_waiting_clients_after_its_owner_exits(monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerEndpoint

    manager = _manager()
    manager.process = Mock(pid=100)
    manager._session_generation = "mine"
    session = Mock()
    session.read.return_value = LearnerEndpoint("mine", 101, "waiting")
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.getpgid", Mock(side_effect=ProcessLookupError))
    assert manager.request_experiment_stop()
    session.stop.assert_called_once_with(expected_generation="mine", env_info_name="restart_test")


def test_ready_is_bound_to_the_managed_owner_generation(monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerEndpoint

    manager = _manager()
    manager.process = Mock(pid=100)
    session = Mock()
    session.read.return_value = LearnerEndpoint("mine", 101, "ready")
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    owner = Mock()
    owner.parents.return_value = [SimpleNamespace(pid=100)]
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.psutil.Process", Mock(return_value=owner))
    assert manager.wait_for_ready(timeout=1)
    assert manager._session_generation == "mine"


@pytest.mark.parametrize('launch_id,shards,expected', [
    ('old', (0, 1), False), ('current', (0,), False), ('current', (0, 1), True),
])
def test_training_confirmation_requires_owned_generation_and_all_local_shards(monkeypatch, launch_id, shards, expected):
    from dex_scale.lifecycle.learner_session import LearnerEndpoint

    manager = _manager(learner_gpus=['cuda:0', 'cuda:1'])
    manager.process = Mock(pid=100)
    manager._launch_id = 'current'
    manager.is_alive = Mock(return_value=True)
    endpoint = LearnerEndpoint('generation', 100, 'ready', launch_id='allocation-owner', trained_shards={shard: launch_id for shard in shards})
    session = Mock()
    session.read.return_value = endpoint
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.LearnerSession', lambda name: session)
    owner = Mock()
    owner.parents.return_value = []
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.psutil.Process', lambda pid: owner)
    assert manager.lifecycle_status()['training_started'] is expected


def test_elastic_shard_confirmation_uses_its_token_not_the_allocation_owner(monkeypatch):
    from dex_scale.lifecycle.learner_session import LearnerEndpoint

    manager = _manager(shard_layout={'index': 7, 'shards': 16, 'create': False})
    manager._launch_id = 'joiner'
    manager.is_alive = Mock(return_value=True)
    endpoint = LearnerEndpoint('generation', 101, 'ready', launch_id='owner', trained_shards={0: 'owner', 7: 'old'})
    session = Mock()
    session.read.return_value = endpoint
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.LearnerSession', lambda name: session)
    assert not manager.lifecycle_status()['training_started']
    endpoint.trained_shards[7] = 'joiner'
    assert manager.lifecycle_status()['training_started']
