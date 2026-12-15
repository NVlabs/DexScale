"""Every CUDA shard owner must drain the clients that map all node shards."""

from __future__ import annotations

from threading import Event, Thread
from typing import Any
from unittest.mock import Mock

import pytest

from dex_scale.learners.base import Learner
from dex_scale.replay_buffers import StorageTensorSpec

pytestmark = pytest.mark.replay_buffer


class _Learner(Learner):
    def load_algorithm_config(self) -> dict[str, Any]:
        return {}

    def create_policy(self, env_info: dict[str, Any]) -> None:
        pass

    def get_extra_buffer_tensors(self, env_info: dict[str, Any]) -> list[StorageTensorSpec]:
        return []

    def run(self) -> None:
        pass


class _Storage:
    """A shard exporter with one writer still mapping its CUDA allocation."""

    def __init__(self, *, role: str = "owner", drain: bool | Exception = True) -> None:
        self.role = role
        self.drain = drain
        self.shutdown_requested = Event()
        self.wait_started = Event()
        self.writer_detached = Event()
        self.closed = Event()
        self.calls: list[str] = []
        self.closed_while_mapped = False

    def request_shutdown(self) -> None:
        self.calls.append("request")
        self.shutdown_requested.set()

    def wait_for_all_connections_closed(self, timeout: float) -> bool:
        assert timeout == 30.0
        self.calls.append("wait")
        self.wait_started.set()
        if isinstance(self.drain, Exception):
            raise self.drain
        if not self.drain:
            return False
        return self.writer_detached.wait(timeout=3.0)

    def close(self) -> None:
        self.calls.append("close")
        self.closed_while_mapped = not self.writer_detached.is_set()
        self.closed.set()

    def unlink(self) -> None:
        self.calls.append("unlink")


def _learner(storage: _Storage, local_rank: int, monkeypatch: pytest.MonkeyPatch) -> tuple[_Learner, Mock]:
    learner = _Learner({"task": "stub", "policy_device": "cpu", "rank": local_rank})
    learner.local_rank = local_rank
    learner.distributed = True
    learner.storage = storage
    monkeypatch.setattr(learner, "_upload_checkpoint_to_wandb", lambda: None)
    monkeypatch.setattr("dex_scale.utils.wandb_utils.finish_wandb_sync", lambda: None)
    monkeypatch.setattr("dex_scale.learners.base.dist.destroy_process_group", lambda: None)
    barrier = Mock(side_effect=AssertionError("teardown cannot depend on healthy peer ranks"))
    monkeypatch.setattr("dex_scale.learners.base.dist.barrier", barrier)
    return learner, barrier


@pytest.mark.parametrize("local_rank", [0, 1])
def test_each_shard_owner_keeps_storage_until_writer_detaches(local_rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = _Storage()
    learner, barrier = _learner(storage, local_rank, monkeypatch)
    # The secondary owner shuts down independently, with no rank-0 participant.
    shutdown = Thread(target=learner.on_shutdown, daemon=True)
    shutdown.start()
    try:
        assert storage.wait_started.wait(timeout=1.0), "shard owner skipped the client drain"
        assert storage.shutdown_requested.is_set(), "writers were not told to detach"
        assert not storage.closed.is_set(), "CUDA allocation freed while writer remained mapped"
    finally:
        storage.writer_detached.set()
        shutdown.join(timeout=3.0)
    assert not shutdown.is_alive()
    assert not storage.closed_while_mapped
    assert storage.calls == ["request", "wait", "close", "unlink"]
    assert learner.storage is None
    barrier.assert_not_called()


def test_attacher_closes_without_waiting_for_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    storage = _Storage(role="reader")
    learner, barrier = _learner(storage, 1, monkeypatch)
    learner.on_shutdown()
    assert storage.calls == ["close", "unlink"]
    barrier.assert_not_called()


@pytest.mark.parametrize("drain", [False, RuntimeError("drain failed")])
def test_forced_teardown_retains_existing_failed_drain_behavior(
    drain: bool | Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout/error cleanup remains best effort, not a successful lifetime proof."""
    storage = _Storage(drain=drain)
    learner, barrier = _learner(storage, 1, monkeypatch)
    learner.on_shutdown()
    assert storage.calls == ["request", "wait", "close", "unlink"]
    assert storage.closed_while_mapped
    assert learner.storage is None
    barrier.assert_not_called()


def test_session_replacement_waits_for_all_shard_owners(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.lifecycle.learner_session import LearnerSession

    session = LearnerSession("multishard", directory=tmp_path)
    generation = session.begin(owner_count=2)
    session.publish_ready(generation)
    storages = [_Storage(), _Storage()]
    learners = [_learner(storage, rank, monkeypatch)[0] for rank, storage in enumerate(storages)]
    for learner in learners:
        learner._session = LearnerSession("multishard", directory=tmp_path)
        learner._connection_generation = generation
    storages[0].writer_detached.set()
    learners[0].on_shutdown()
    assert session.read().state == "draining"
    assert session.read().drained_ranks == (0,)
    storages[1].writer_detached.set()
    learners[1].on_shutdown()
    assert session.read().state == "waiting"
    assert session.read().drained_ranks == (0, 1)
    session.release_owner()


def test_failed_secondary_drain_prevents_session_replacement(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.lifecycle.learner_session import LearnerSession

    session = LearnerSession("multishard", directory=tmp_path)
    generation = session.begin(owner_count=2)
    storages = [_Storage(), _Storage(drain=False)]
    storages[0].writer_detached.set()
    for rank, storage in enumerate(storages):
        learner, _ = _learner(storage, rank, monkeypatch)
        learner._session = LearnerSession("multishard", directory=tmp_path)
        learner._connection_generation = generation
        learner.on_shutdown()
    assert session.read().state == "draining"
    assert session.read().drained_ranks == (0,)
    session.release_owner()


def test_retiring_shard_withdraws_policy_before_drain_and_preserves_session(monkeypatch):
    storage = _Storage()
    storage._last_present = False
    storage.writer_detached.set()
    learner, _ = _learner(storage, 1, monkeypatch)
    learner._retiring = True
    learner._session = Mock()
    learner._connection_generation = "generation"
    events = []
    learner._update_policy_topology = lambda **kwargs: events.append("withdraw")
    storage.retire_shard = lambda **kwargs: events.append("drain") or True
    learner.on_shutdown()
    assert events == ["withdraw", "drain"]
    learner._session.invalidate.assert_not_called()
    learner._session.finish.assert_not_called()


@pytest.mark.parametrize("failure", [False, RuntimeError("retirement failed")])
def test_failed_retirement_keeps_storage_and_session_owned(monkeypatch, failure):
    storage = _Storage()
    storage._last_present = False
    learner, _ = _learner(storage, 1, monkeypatch)
    learner._retiring = True
    learner._session = Mock()
    learner._connection_generation = "generation"
    learner._update_policy_topology = Mock()
    learner._on_storage_drained = Mock()
    storage.retire_shard = Mock(side_effect=failure) if isinstance(failure, Exception) else Mock(return_value=False)
    with pytest.raises(RuntimeError, match="retir"):
        learner.on_shutdown()
    assert learner.storage is storage
    assert not storage.closed.is_set()
    assert "unlink" not in storage.calls
    assert not learner._shutdown_done
    learner._session.invalidate.assert_not_called()
    learner._session.finish.assert_not_called()
    learner._on_storage_drained.assert_not_called()
