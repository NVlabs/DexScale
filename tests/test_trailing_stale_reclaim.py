"""Pending tails survive claim backpressure and safely drop lost claims."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.replay_buffers import slot_manager
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.config import BufferConfig

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def host():
    md = SharedMetadata(f"trailing_stale_{uuid4().hex}", 8, create=True, window_mode="trailing")
    config = BufferConfig(window_mode="trailing", retention="RecycleOldest", round_slots=2)
    manager = SlotManager(md, stale_timeout=0.05, replay_buffer=config, timesteps=1)
    try:
        yield manager
    finally:
        md.close()
        md.unlink()


def test_pending_tail_survives_a_claim_wait_longer_than_stale_timeout(host, monkeypatch):
    now = [100.0]
    released = [False]
    md = host.metadata
    pending, count = host.claim_slots(7, 2, block=False)
    sequence = int(md.slot_claim_seq[pending])
    blocked = []
    for _ in range(3):
        start, size = host.claim_slots(9, 2, block=False)
        assert host.mark_complete(start, size, worker_id=9)
        blocked.append(start)
    md.slot_last_updated[pending:pending + count] = now[0]

    def sleep(seconds):
        now[0] += seconds
        host.detect_and_clear_stale()
        if now[0] >= 100.3 and not released[0]:
            with md:
                host.table.free(torch.arange(blocked[0], blocked[0] + count).numpy())
            released[0] = True

    monkeypatch.setattr(slot_manager, "time", SimpleNamespace(time=lambda: now[0], sleep=sleep))
    start, size = host.claim_slots(7, 2, block=True, timeout=1.0)
    assert now[0] >= 100.3
    assert (start, size) == (blocked[0], count)
    assert (md.slot_status[pending:pending + count] == Status.FILLING).all()
    assert (md.slot_claim_seq[pending:pending + count] == sequence).all()
    # Once the writer stops polling/filling, normal dead-writer reclamation
    # still works. Heartbeats do not turn pending slots into permanent leases.
    now[0] += host.stale_timeout * 2
    host.detect_and_clear_stale()
    assert (md.slot_status[pending:pending + count] == Status.EMPTY).all()


def test_claim_wait_heartbeat_excludes_other_owners_old_generations_and_complete_slots(host, monkeypatch):
    md = host.metadata
    old, count = host.claim_slots(7, 2, block=False)
    host.clear()  # FILLING claims survive, but must not be kept alive after a swap.
    live, _ = host.claim_slots(7, count, block=False)
    foreign, _ = host.claim_slots(8, count, block=False)
    complete, _ = host.claim_slots(7, count, block=False)
    assert host.mark_complete(complete, count, worker_id=7)
    md.slot_last_updated[:] = 0
    monkeypatch.setattr(slot_manager, "time", SimpleNamespace(time=lambda: 100.0))
    assert host.claim_slots(7, count, block=False) == (0, 0)
    assert (md.slot_last_updated[live:live + count] == 100).all()
    for start in (old, foreign, complete):
        assert (md.slot_last_updated[start:start + count] == 0).all()
    host.detect_and_clear_stale()
    assert (md.slot_status[live:live + count] == Status.FILLING).all()
    assert (md.slot_status[foreign:foreign + count] == Status.EMPTY).all()
    assert (md.slot_status[old:old + count] == Status.EMPTY).all()
    assert (md.slot_status[complete:complete + count] == Status.COMPLETE).all()


class BufferWithCPUPayload(SharedGPUStorage):
    """Use production metadata guards with synchronous stand-in payload writes."""

    def __init__(self, host):
        self.slot_manager = host
        self.metadata = host.metadata
        self.config = SimpleNamespace(timesteps=1, trailing_steps={"observations": 2},
                                      replay_buffer=host.replay_buffer)
        self.writer_worker_id = 7
        self.writer_claim = None
        self.writer_slot_start = None
        self.role = "reader"  # no CUDA synchronization needed for CPU payloads
        self.writes = []
        self.after_write = None

    def write_timestep(self, start, count, row, **fields):
        self.writes.append((start, count, row))
        if self.after_write is not None:
            self.after_write()

    def flush_pending_copies(self):
        pass

    def synchronize_writes(self, start, count):
        pass


def make_rollout(host):
    rollout = object.__new__(DexRLRollout)
    rollout.storage = BufferWithCPUPayload(host)
    rollout._pending_rollouts = []
    return rollout


def claim_through(rollout, host, worker_id=7):
    """Claim as the storage would: the writer remembers its (sequence, generation)."""
    start, count, sequence, generation = host.claim_range(worker_id, 2, block=False)
    rollout.storage.writer_slot_start, rollout.storage.writer_claim = start, (sequence, generation)
    return start, count


def defer(rollout, host):
    start, count = claim_through(rollout, host)
    assert rollout.complete_rollout(start, count, policy_version=3)
    return start, count


@pytest.mark.parametrize("replacement_worker", [7, 9])
def test_reclaimed_pending_tail_is_dropped_without_writing_replacement(host, replacement_worker):
    rollout = make_rollout(host)
    start, count = defer(rollout, host)
    host.metadata.slot_last_updated[start:start + count] = 0
    host.detect_and_clear_stale()
    replacement = host.claim_slots(replacement_worker, count, block=False)
    assert replacement == (start, count)
    fresh, fresh_count = defer(rollout, host)
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout.storage.writes == [(fresh, fresh_count, 1)]
    assert len(rollout._pending_rollouts) == 1
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()
    assert (host.metadata.slot_worker_ids[start:start + count] == replacement_worker).all()
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout._pending_rollouts == []
    assert (host.metadata.slot_status[fresh:fresh + fresh_count] == Status.COMPLETE).all()


@pytest.mark.parametrize("replacement_worker", [7, 9])
def test_reclaim_before_publication_drops_tail_without_completing_replacement(host, replacement_worker):
    rollout = make_rollout(host)
    start, count = defer(rollout, host)
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})

    def reclaim():
        host.metadata.slot_last_updated[start:start + count] = 0
        host.detect_and_clear_stale()
        assert host.claim_slots(replacement_worker, count, block=False) == (start, count)

    rollout.storage.after_write = reclaim
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout._pending_rollouts == []
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()
    assert (host.metadata.slot_worker_ids[start:start + count] == replacement_worker).all()


@pytest.mark.parametrize("replacement_worker", [7, 9])
def test_stale_full_horizon_is_not_queued_for_trailing_rows(host, replacement_worker):
    """Even a re-claimant with the SAME worker id (PID reuse) is not adopted: the
    writer judges by its own remembered claim, not by what the slots carry now."""
    rollout = make_rollout(host)
    start, count = claim_through(rollout, host)
    host.metadata.slot_last_updated[start:start + count] = 0
    host.detect_and_clear_stale()
    assert host.claim_slots(replacement_worker, count, block=False) == (start, count)
    replacement_seq = int(host.metadata.slot_claim_seq[start])
    assert rollout.complete_rollout(start, count, policy_version=3) is False
    assert rollout._pending_rollouts == []
    # The replacement's live horizon is untouched: still FILLING, still its claim.
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()
    assert (host.metadata.slot_worker_ids[start:start + count] == replacement_worker).all()
    assert (host.metadata.slot_claim_seq[start:start + count] == replacement_seq).all()
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout.storage.writes == []
    rollout._discard_pending_rollouts()
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()


def test_complete_rollout_refuses_a_range_that_is_not_the_current_claim(host):
    rollout = make_rollout(host)
    start, count = host.claim_slots(7, 2, block=False)          # claimed behind the storage's back
    with pytest.raises(RuntimeError, match="not this writer's current claim"):
        rollout.complete_rollout(start, count, policy_version=3)


def test_clear_drops_pending_tail_and_retires_its_surviving_filling_claim(host):
    rollout = make_rollout(host)
    start, count = defer(rollout, host)
    host.clear()
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout._pending_rollouts == []
    assert rollout.storage.writes == []
    assert (host.metadata.slot_status[start:start + count] == Status.EMPTY).all()


def test_generation_change_before_publication_cannot_complete_reused_claim_sequence(host):
    rollout = make_rollout(host)
    start, count = defer(rollout, host)
    sequence = int(host.metadata.slot_claim_seq[start])
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})

    def clear_and_reuse():
        host.clear()
        host.abandon_slots(start, count)
        assert host.claim_slots(7, count, block=False) == (start, count)
        assert host.metadata.slot_claim_seq[start] == sequence

    rollout.storage.after_write = clear_and_reuse
    rollout._write_trailing_rows(count, {"observations": torch.ones(count, 2)})
    assert rollout._pending_rollouts == []
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()


@pytest.mark.parametrize("replacement_worker", [7, 9])
def test_shutdown_never_abandons_a_replacement_claim(host, replacement_worker):
    rollout = make_rollout(host)
    start, count = defer(rollout, host)
    host.abandon_slots(start, count)
    assert host.claim_slots(replacement_worker, count, block=False) == (start, count)
    rollout._discard_pending_rollouts()
    assert rollout._pending_rollouts == []
    assert (host.metadata.slot_status[start:start + count] == Status.FILLING).all()


def test_malformed_tail_data_still_fails_loudly(host):
    rollout = make_rollout(host)
    _, count = defer(rollout, host)
    with pytest.raises(KeyError, match="observations"):
        rollout._write_trailing_rows(count, {})
    with pytest.raises(ValueError, match="environment batch"):
        rollout._write_trailing_rows(count + 1, {"observations": torch.ones(count + 1, 2)})
    assert rollout.storage.writes == []
