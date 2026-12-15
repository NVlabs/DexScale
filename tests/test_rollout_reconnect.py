"""Loaded rollout objects survive replacement of learner-owned allocations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.rollouts.base import Rollout as BaseRollout
from dex_scale.lifecycle.learner_session import ExperimentStopped, LearnerSession


class Rollout(BaseRollout):
    def __init__(self, tmp_path):
        super().__init__({"task": "stub", "device": "cpu", "buffer_name": tmp_path.name})
        self._session = LearnerSession(tmp_path.name, directory=tmp_path)
        self.env = object()
        self.policy = object()
        self._env_info_cache = {"obs_shape_metadata": {}}
        self.events = []
        self.created = []
        self.policy_version = 0

    def create_environment(self):
        raise AssertionError("a learner restart must not rebuild the environment")

    def create_policy_wrapper(self):
        raise AssertionError("a learner restart must keep the loaded policy module")

    def fill_buffer(self, slot_start, slot_count):
        pass

    def _attach_storage(self):
        storage = SimpleNamespace(
            configure_obs_metadata=Mock(),
            is_shutdown_requested=lambda: False,
            config=SimpleNamespace(
                timesteps=2, input_shape=(2,), output_shape=(1,), extra_tensors=[], trailing_steps={}
            ),
            close=lambda: self.events.append("storage close"),
            abandon_slots=lambda start, count: self.events.append("abandon"),
        )
        self.events.append("storage attach")
        self.created.append(storage)
        return storage

    def _connect_to_policy(self):
        assert self.storage is not None, "register buffer client before mapping policy IPC"
        self.events.append("policy attach")
        return SimpleNamespace(
            load_policy=lambda force: self.events.append("load"),
            close=lambda: self.events.append("policy close"),
            current_version=self.policy_version,
        )


def test_reconnect_keeps_env_and_policy_but_replaces_storage(tmp_path):
    rollout = Rollout(tmp_path)
    owner = rollout._session
    generation = owner.begin()
    owner.publish_ready(generation)
    env, policy = rollout.env, rollout.policy
    rollout.connect_learner()
    assert rollout._initial_policy_version == 0
    rollout.policy_manager.current_version = 8
    first_storage = rollout.storage
    rollout.slot_start, rollout.slot_count = 0, 2
    owner.invalidate(generation)
    rollout.disconnect_learner()
    assert rollout.events[-3:] == ["abandon", "policy close", "storage close"]
    assert rollout.env is env and rollout.policy is policy
    assert rollout.slot_start is None and rollout.storage is None
    owner.finish(generation)
    owner.release_owner()
    second = owner.begin()
    owner.publish_ready(second)
    rollout.policy_version = 3
    rollout.connect_learner()
    assert rollout._initial_policy_version == rollout.policy_manager.current_version == 3
    assert rollout.storage is not first_storage
    assert rollout._connection_generation == second
    assert rollout.env is env and rollout.policy is policy
    rollout.disconnect_learner()
    owner.invalidate(second)
    owner.finish(second)
    owner.release_owner()


def test_final_stop_ends_wait_instead_of_reattaching(tmp_path):
    rollout = Rollout(tmp_path)
    rollout._session.stop()
    with pytest.raises(ExperimentStopped):
        rollout.connect_learner()
    assert not rollout.created


def test_failed_policy_attach_releases_registered_storage(tmp_path):
    rollout = Rollout(tmp_path)
    generation = rollout._session.begin()
    rollout._session.publish_ready(generation)
    rollout._connect_to_policy = Mock(side_effect=ValueError("incompatible network"))
    try:
        with pytest.raises(ValueError, match="incompatible network"):
            rollout.connect_learner()
        assert rollout.events == ["storage attach", "storage close"]
        assert rollout.storage is None
    finally:
        rollout._session.release_owner()


def test_abandon_failure_still_closes_ipc_clients(tmp_path):
    rollout = Rollout(tmp_path)
    rollout.storage = rollout._attach_storage()
    rollout.policy_manager = rollout._connect_to_policy()
    rollout.release_rollout_claims = Mock(side_effect=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        rollout.disconnect_learner()
    assert rollout.events[-2:] == ["policy close", "storage close"]
    assert rollout.policy_manager is None and rollout.storage is None


def test_failed_policy_fence_keeps_writer_registered_for_retry(tmp_path):
    rollout = Rollout(tmp_path)
    rollout.storage = rollout._attach_storage()
    rollout.policy_manager = rollout._connect_to_policy()
    rollout.policy_manager.close = Mock(side_effect=RuntimeError("unfinished GPU work"))
    with pytest.raises(RuntimeError, match="unfinished GPU work"):
        rollout.disconnect_learner()
    assert "storage close" not in rollout.events
    assert rollout.storage is not None and rollout.policy_manager is not None


def test_ready_wait_honours_a_startup_budget_beyond_the_default(tmp_path, monkeypatch):
    """With the fleet barrier on, the learner publishes ``ready`` only after every node is up,
    which can be well past the old 900 s default. ``connect_learner`` at the budget setup()
    passes must not raise before then; the bare default still does."""
    from types import SimpleNamespace

    rollout = Rollout(tmp_path)
    generation = rollout._session.begin()             # 'starting': env build / barrier still running
    monkeypatch.setattr(rollout, "_write_heartbeat", lambda ts: None)

    def clock(*ticks):
        it = iter(ticks)
        return lambda: next(it, ticks[-1])

    # the bare default (no startup_timeout): 1000 s into a 'starting' session -> gives up
    fake = SimpleNamespace(monotonic=clock(0.0, 1000.0), time=lambda: 0.0,
                           sleep=lambda s: pytest.fail("gave up before sleeping? no: raised first"))
    monkeypatch.setattr("dex_scale.rollouts.base.time", fake)
    with pytest.raises(TimeoutError, match="ready learner allocation"):
        rollout.connect_learner(timeout=rollout.config.get("metadata_timeout", 900.0))

    # the budget setup() passes: 1000 s is inside 3600 s -> keeps polling, attaches once ready
    rollout.config["startup_timeout"] = 3600.0
    assert rollout._startup_wait_timeout() == 3600.0
    fake.monotonic = clock(0.0, 1000.0)
    fake.sleep = lambda s: rollout._session.publish_ready(generation)   # the fleet comes up
    rollout.connect_learner(timeout=rollout._startup_wait_timeout())
    assert rollout.events[-3:] == ["storage attach", "policy attach", "load"]
