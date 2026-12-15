"""Real collection/control loops over production shared-memory slot management.

Only GPU payload copies, inference and the simulator are replaced by CPU objects.
The session fence, blocking allocator, claim identities and client counts are real.
"""

from dataclasses import dataclass
from threading import Event, Thread
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.rollouts.base import Rollout
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import SharedMetadata, StorageShutdown
from dex_scale.replay_buffers.slot_manager import SlotManager


@dataclass
class _Environment:
    steps: int = 0

    def step(self) -> float:
        self.steps += 1
        return float(self.steps)


class _Owner:
    def __init__(self, name, directory, mode):
        self.session = LearnerSession(name, directory=directory)
        self.generation = self.session.begin()
        self.metadata = SharedMetadata(name, max_num_slots=4, create=True, window_mode=mode)
        replay = BufferConfig(
            window_mode=mode,
            round_slots=2,
            retention="RecycleOldest" if mode == "trailing" else None,
            learner_read="copy_out" if mode == "trailing" else "zero_copy",
        )
        self.config = SimpleNamespace(
            timesteps=2,
            input_shape=(1,),
            output_shape=(1,),
            extra_tensors=[],
            trailing_steps={"observations": 2} if mode == "trailing" else {},
            replay_buffer=replay,
        )
        self.payload = torch.zeros(2, 4, 1)
        self.blocked = Event()
        self.detached = Event()
        self.shutdown_seen = Event()
        self.events = []
        self.closed = False

    def ready(self):
        self.session.publish_ready(self.generation, config_digest="same-experiment")

    def retire(self):
        self.session.invalidate(self.generation)
        with self.metadata:
            self.metadata.request_shutdown()

    def close(self):
        if not self.closed:
            self.metadata.close()
            self.metadata.unlink()
            self.session.release_owner()
            self.closed = True


class _CPUStorage(SharedGPUStorage):
    def __init__(self, owner):
        self.owner = owner
        self.config = owner.config
        self.metadata = SharedMetadata(
            owner.metadata.buffer_name,
            max_num_slots=4,
            create=False,
            window_mode=owner.config.replay_buffer.window_mode,
        )
        self.slot_manager = SlotManager(
            self.metadata, replay_buffer=self.config.replay_buffer, timesteps=2, stale_timeout=60
        )
        self.writer_claim = None
        self.writer_slot_start = None
        self.writer_worker_id = None
        self.closed = False
        with self.metadata:
            self.metadata.increment_writer_connections()
        owner.events.append("storage attach")

    def claim_slots(self, worker_id, num_slots, block=True, timeout=None):
        if self.slot_manager.table.count(Status.EMPTY) == 0:
            self.owner.blocked.set()
        try:
            start, count, sequence, generation = self.slot_manager.claim_range(
                worker_id, num_slots, block=block, timeout=timeout
            )
        except StorageShutdown:
            self.owner.shutdown_seen.set()
            raise
        self.writer_worker_id = worker_id
        self.writer_slot_start, self.writer_claim = start, (sequence, generation)
        return start, count

    def mark_complete(self, start, count, policy_version=0, *, expected_claim=None):
        return self.slot_manager.mark_complete(
            start,
            count,
            policy_version,
            worker_id=self.writer_worker_id,
            expected_claim=expected_claim or self.writer_claim,
        )

    def abandon_slots(self, start, count, *, expected_claim=None):
        self.owner.events.append("abandon")
        return self.slot_manager.abandon_slots(
            start, count, worker_id=self.writer_worker_id, expected_claim=expected_claim or self.writer_claim
        )

    def configure_obs_metadata(self, metadata):
        pass

    def flush_pending_copies(self):
        pass

    def synchronize_writes(self, start, count):
        pass

    def close(self):
        if not self.closed:
            with self.metadata:
                self.metadata.decrement_writer_connections()
            self.metadata.close()
            self.closed = True
            self.owner.events.append("storage close")


class _PolicyClient:
    current_version = 0

    def __init__(self, owner, *, fail_load=False):
        self.owner = owner
        self.fail_load = fail_load
        owner.events.append("policy attach")

    def update_policy_if_needed(self):
        return False

    def load_policy(self, force=False):
        if self.fail_load:
            raise ValueError("incompatible policy")

    def close(self):
        assert self.owner.metadata.get_active_writer_connections() == 1
        self.owner.events.append("policy close")


class _Rollout(DexRLRollout):
    def __init__(self, name, directory, owners):
        Rollout.__init__(
            self, {"task": "cpu", "device": "cpu", "buffer_name": name, "worker_id": 7, "envs_per_rollout": 2}
        )
        self._session = LearnerSession(name, directory=directory)
        self.owners = owners
        self.env = _Environment()
        self._exp = SimpleNamespace(rollout_horizon=2)
        self.policy = torch.nn.Linear(1, 1)
        self.policy.predict_bus_specs = {"action": SimpleNamespace(shape=(1,))}
        self.rollout_policy = SimpleNamespace(decision_horizon=2, policy=self.policy)
        self._env_info_cache = {"obs_shape_metadata": {}}
        self._pending_rollouts = []
        self.attached = []
        self.collected = []
        self.fail_load = False
        self.local_scalar_aggregates = {"reward": torch.ones(2)}

    def create_environment(self):
        raise AssertionError("reconnection must retain the loaded environment")

    def create_policy_wrapper(self):
        raise AssertionError("reconnection must retain the loaded policy")

    def _attach_storage(self):
        generation = self._session.read().generation
        self.attached.append(generation)
        return _CPUStorage(self.owners[generation])

    def _connect_to_policy(self):
        return _PolicyClient(self.storage.owner, fail_load=self.fail_load)

    def on_learner_connected(self):
        pass

    def disconnect_learner(self):
        owner = self.storage.owner if self.storage is not None else None
        super().disconnect_learner()
        if owner is not None:
            owner.detached.set()

    def fill_buffer(self, start, count):
        for row in range(2):
            self.check_connection()
            value = self.env.step()
            self.storage.owner.payload[row, start : start + count] = value
            self.collected.append((self.storage.owner.generation, value))

    def flush_scalar_aggregates_to_buffer(self):
        pass


@pytest.fixture
def harness(tmp_path):
    name = f"loop_{uuid4().hex[:12]}"
    owners = {}
    rollout = _Rollout(name, tmp_path, owners)
    failures = []

    def run():
        try:
            rollout._run_continuous()
        except BaseException as error:
            failures.append(error)
        finally:
            try:
                rollout.disconnect_learner()
            except BaseException as error:
                failures.append(error)

    thread = Thread(target=run, daemon=True)

    def owner(mode="default"):
        instance = _Owner(name, tmp_path, mode)
        owners[instance.generation] = instance
        return instance

    yield SimpleNamespace(owner=owner, rollout=rollout, thread=thread, failures=failures)
    rollout._session.stop()
    for instance in owners.values():
        if not instance.closed:
            instance.retire()
    if thread.ident is not None:
        thread.join(5)
    assert not thread.is_alive(), "rollout remained stuck after shutdown"
    rollout.disconnect_learner()
    for instance in owners.values():
        instance.close()


@pytest.mark.parametrize("mode", ["default", "trailing"])
def test_full_buffer_wait_reconnects_and_final_stop_ends_disconnected_loop(harness, mode):
    first = harness.owner(mode)
    first.ready()
    rollout = harness.rollout
    env, policy = rollout.env, rollout.policy
    rollout.connect_learner(timeout=1)
    harness.thread.start()
    assert first.blocked.wait(5), "collection never filled the first allocation"
    first.retire()
    assert first.detached.wait(5), "blocked claim ignored learner shutdown"
    assert first.shutdown_seen.is_set(), "real SlotManager did not raise StorageShutdown"
    assert first.metadata.get_active_writer_connections() == 0
    if mode == "trailing":
        assert not rollout._pending_rollouts
        assert np.all(first.metadata.slot_status == Status.EMPTY)
        assert first.events.count("abandon") == 2
    else:
        assert np.all(first.metadata.slot_status == Status.COMPLETE)
    assert first.events[-2:] == ["policy close", "storage close"]
    assert harness.thread.is_alive(), "learner shutdown terminated the rollout script"
    assert rollout.env is env and rollout.policy is policy
    assert rollout.slot_start is None
    assert not rollout.local_scalar_aggregates["reward"].any()
    first.session.finish(first.generation)
    first.close()

    second = harness.owner(mode)
    second.ready()
    assert second.blocked.wait(5), "loaded rollout did not resume into the new allocation"
    second.retire()
    assert second.detached.wait(5)
    second.session.finish(second.generation)
    second.close()
    assert rollout.attached == [first.generation, second.generation]
    first_values = [value for generation, value in rollout.collected if generation == first.generation]
    second_values = [value for generation, value in rollout.collected if generation == second.generation]
    assert min(second_values) > max(first_values), "the environment was reset during learner replacement"
    assert rollout.env is env and rollout.policy is policy
    assert rollout._connection_generation == second.generation
    assert rollout.storage is None and rollout.policy_manager is None
    rollout._session.stop()
    harness.thread.join(5)
    assert not harness.thread.is_alive()
    assert not harness.failures


def test_failed_reconnection_releases_new_claims_and_all_registered_clients(harness):
    first = harness.owner()
    first.ready()
    rollout = harness.rollout
    rollout.connect_learner(timeout=1)
    env, policy = rollout.env, rollout.policy
    harness.thread.start()
    assert first.blocked.wait(5)
    first.retire()
    assert first.detached.wait(5)
    first.session.finish(first.generation)
    first.close()

    rollout.fail_load = True
    second = harness.owner()
    second.ready()
    harness.thread.join(5)
    assert not harness.thread.is_alive()
    assert len(harness.failures) == 1
    assert str(harness.failures[0]) == "incompatible policy"
    assert second.metadata.get_active_writer_connections() == 0
    assert second.events == ["storage attach", "policy attach", "policy close", "storage close"]
    assert np.all(second.metadata.slot_status == Status.EMPTY)
    assert rollout.storage is None and rollout.policy_manager is None
    assert rollout.slot_start is None and not rollout._pending_rollouts
    assert rollout.env is env and rollout.policy is policy
    assert rollout._connection_generation == first.generation


def test_shutdown_during_a_horizon_abandons_current_claim_without_resetting_env(harness):
    owner = harness.owner()
    owner.ready()
    rollout = harness.rollout
    rollout.connect_learner(timeout=1)
    entered = Event()
    continue_step = Event()

    def fill(start, count):
        owner.payload[0, start : start + count] = rollout.env.step()
        entered.set()
        assert continue_step.wait(5), "test did not release the interrupted environment step"
        rollout.check_connection()
        raise AssertionError("a retired allocation must not finish its partial horizon")

    rollout.fill_buffer = fill
    harness.thread.start()
    try:
        assert entered.wait(5)
        assert np.count_nonzero(owner.metadata.slot_status == Status.FILLING) == 2
        owner.retire()
    finally:
        continue_step.set()
    assert owner.detached.wait(5)
    assert np.all(owner.metadata.slot_status == Status.EMPTY)
    assert owner.events[-3:] == ["abandon", "policy close", "storage close"]
    assert rollout.slot_start is None and rollout.slot_count is None
    assert rollout.env.steps == 1
    assert harness.thread.is_alive(), "partial-horizon cancellation ended the rollout script"
    rollout._session.stop()
    harness.thread.join(5)
    assert not harness.thread.is_alive()
    assert not harness.failures
