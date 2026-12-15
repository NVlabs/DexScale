"""A faster simulator can wait for a slower peer without losing its rollout."""

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

import dex_scale.replay_buffers.slot_manager as slot_module
from dex_scale.rollouts.base import Rollout
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata, StorageShutdown
from dex_scale.replay_buffers.slot_manager import SlotManager


@pytest.fixture
def blocked_local_shard(monkeypatch):
    metadata = SharedMetadata(f"claim_startup_{uuid4().hex}", max_num_slots=4, create=True)
    manager = SlotManager(
        metadata,
        num_shards=2,
        slots_per_shard=2,
        replay_buffer=BufferConfig(claim_locality="require"),
    )
    manager.claim_slots(7, 2, preferred_shard=0)
    manager.mark_complete(0, 2, worker_id=7)
    clock = SimpleNamespace(elapsed=0.0, shutdown=False)

    def advance(_seconds):
        clock.elapsed += 31.0
        if clock.shutdown:
            with metadata:
                metadata.request_shutdown()
        elif clock.elapsed >= 90.0:
            manager.release_slots(np.arange(2))

    monkeypatch.setattr(slot_module, "time", SimpleNamespace(time=lambda: 1000.0 + clock.elapsed, sleep=advance))
    monkeypatch.setattr("dex_scale.utils.hang_debug.dump_now", lambda _message: None)
    fills = []
    rollout = SimpleNamespace(
        config={"envs_per_rollout": 2},
        worker_id=7,
        rollout_control_horizon=24,
        slot_start=None,
        slot_count=None,
        policy_manager=SimpleNamespace(current_version=1),
        _initial_policy_version=1,
        check_connection=lambda: None,
        sync_policy_if_updated=lambda: None,
        fill_buffer=lambda start, count: fills.append((start, count)),
        flush_scalar_aggregates_to_buffer=lambda: None,
        complete_rollout=lambda start, count, version: manager.mark_complete(start, count, version, worker_id=7),
        storage=SimpleNamespace(
            config=SimpleNamespace(timesteps=24),
            claim_slots=lambda **kwargs: manager.claim_slots(preferred_shard=0, **kwargs),
            refresh_membership=lambda before_detach=None: ([], []),
        ),
        _before_shards_detach=lambda left: None,
    )
    try:
        yield rollout, clock, fills
    finally:
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("startup_timeout", [None, 1800.0])
def test_first_completed_horizon_waits_for_slower_simulator(blocked_local_shard, startup_timeout):
    rollout, clock, fills = blocked_local_shard
    if startup_timeout is not None:
        rollout.config["startup_timeout"] = startup_timeout
    Rollout.collect_rollout(rollout)
    assert clock.elapsed == 93.0
    assert fills == [(0, 2)]  # Never take the empty remote shard to evade the wait.


def test_startup_budget_lasts_across_horizons_until_policy_progress(blocked_local_shard):
    rollout, clock, fills = blocked_local_shard
    for _ in range(2):
        clock.elapsed = 0.0
        Rollout.collect_rollout(rollout)
        assert clock.elapsed == 93.0
    assert fills == [(0, 2), (0, 2)]


def test_policy_progress_restores_regular_claim_timeout(blocked_local_shard):
    rollout, clock, fills = blocked_local_shard
    rollout.policy_manager.current_version = 2
    rollout.config["startup_timeout"] = 1800.0
    with pytest.raises(TimeoutError):
        Rollout.collect_rollout(rollout)
    assert clock.elapsed == 62.0
    assert fills == []


def test_explicit_short_startup_budget_still_times_out(blocked_local_shard):
    rollout, clock, fills = blocked_local_shard
    rollout.config["startup_timeout"] = 30.0
    with pytest.raises(TimeoutError):
        Rollout.collect_rollout(rollout)
    assert clock.elapsed == 31.0
    assert fills == []


def test_shutdown_interrupts_claim_wait_without_waiting_for_budget(blocked_local_shard):
    rollout, clock, fills = blocked_local_shard
    rollout.config["startup_timeout"] = 1800.0
    clock.shutdown = True
    with pytest.raises(StorageShutdown):
        Rollout.collect_rollout(rollout)
    assert clock.elapsed == 31.0
    assert fills == []


def test_full_shard_with_a_live_learner_keeps_waiting_past_the_regular_timeout(blocked_local_shard, monkeypatch):
    """A lockstep cohort can hold a shard's lease longer than 60 s; the collector must not die."""
    from types import SimpleNamespace

    rollout, clock, fills = blocked_local_shard
    rollout._initial_policy_version = 0          # a policy update was observed: regular 60 s claims
    rollout.config["startup_timeout"] = 1000.0
    live = SimpleNamespace(state="ready", generation="g1")
    rollout._session = SimpleNamespace(read=lambda: live)
    rollout._connection_generation = "g1"
    attempts = []

    def claim_slots(**kwargs):
        attempts.append(kwargs["timeout"])
        if len(attempts) < 3:
            raise TimeoutError("full")
        return 0, 2

    rollout.storage.claim_slots = claim_slots
    Rollout.collect_rollout(rollout)
    assert attempts == [60.0, 60.0, 60.0] and fills == [(0, 2)]
    # The same wait ends once the learner's session is no longer ready for this generation.
    live.state = "draining"
    attempts.clear(); rollout.slot_start = None
    rollout.storage.claim_slots = lambda **kwargs: (_ for _ in ()).throw(TimeoutError("full"))
    with pytest.raises(TimeoutError):
        Rollout.collect_rollout(rollout)
