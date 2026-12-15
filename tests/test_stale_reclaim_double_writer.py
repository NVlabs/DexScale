"""Stale-reclaim safety: throttled writer heartbeat + ownership-checked complete.

The latent race being guarded: reclaiming a FILLING range under a live
writer creates a double-writer on the same GPU tensors, and an
ownership-blind ``mark_complete`` would then flip a half-overwritten range
to COMPLETE (learner trains on interleaved rows) while walking counters for
slots the caller no longer owns.

Design:
  1. writers refresh ``slot_last_updated`` at ``stale_timeout/2`` cadence
     (throttled in the buffer wrapper), so "stale" means the writer stopped
     touching for a full ``stale_timeout`` — dead or wedged, never merely
     slow;
  2. a range that does stop touching is reclaimed;
  3. ``mark_complete`` refuses after ownership is lost and the rollout drops
     its horizon;
  4. the writer remembers its claim identity ``(sequence, generation)`` and
     probes it lock-free before every payload write, so a stalled writer whose
     range was handed to another writer stops copying into the new owner's
     rows, and its default publication/abandon are fenced on the same identity.
"""
import os
import time
from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts.base import Rollout
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
    STATUS_FILLING,
    SharedMetadata,
)
from dex_scale.replay_buffers.slot_manager import SlotManager

SLOTS = 64
BLOCK = 32  # one worker's claim


@pytest.fixture
def sm():
    md = SharedMetadata(f"test_srdw_{os.getpid()}", max_num_slots=SLOTS, create=True)
    mgr = SlotManager(metadata=md, stale_timeout=0.05, num_shards=1,
                      slots_per_shard=SLOTS)
    yield mgr
    md.close()
    md.unlink()


def _backdate(sm, start, count, by=1.0):
    sm.metadata.slot_last_updated[start:start + count] -= by


def test_heartbeat_keeps_live_writer(sm):
    start, count = sm.claim_slots(worker_id=7, num_slots=BLOCK, block=False)
    _backdate(sm, start, count)          # slow horizon, way past stale_timeout...
    sm.touch_slots(start, count)         # ...but the writer heartbeats
    sm.detect_and_clear_stale()
    assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()


def test_silent_writer_is_reclaimed(sm):
    start, count = sm.claim_slots(worker_id=7, num_slots=BLOCK, block=False)
    _backdate(sm, start, count)          # no touches for > stale_timeout
    sm.detect_and_clear_stale()
    assert (sm.metadata.slot_status[start:start + count] == STATUS_EMPTY).all()


def test_lost_ownership_mark_complete_refuses(sm):
    start, count = sm.claim_slots(worker_id=7, num_slots=BLOCK, block=False)
    _backdate(sm, start, count)
    sm.detect_and_clear_stale()          # worker 7 reclaimed (stopped touching)

    start2, count2 = sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False)
    assert (start2, count2) == (start, count)  # same grid position re-issued

    filling_before = sm.metadata.get_filling_count()
    complete_before = sm.metadata.get_complete_count()

    # Original writer finishes late: refuse, flip nothing, walk no counters.
    assert sm.mark_complete(start, count, policy_version=3, worker_id=7) is False
    assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()
    assert (sm.metadata.slot_worker_ids[start:start + count] == 9).all()
    assert sm.metadata.get_filling_count() == filling_before
    assert sm.metadata.get_complete_count() == complete_before

    # New owner completes normally.
    assert sm.mark_complete(start, count, policy_version=4, worker_id=9) is True
    assert (sm.metadata.slot_status[start:start + count] == STATUS_COMPLETE).all()


def test_owned_mark_complete_still_works(sm):
    start, count = sm.claim_slots(worker_id=7, num_slots=BLOCK, block=False)
    assert sm.mark_complete(start, count, policy_version=11, worker_id=7) is True
    assert (sm.metadata.slot_status[start:start + count] == STATUS_COMPLETE).all()


# ---------------------------------------------------------------------------
# Claim identity fence on the writer's payload / publication / abandon paths
# ---------------------------------------------------------------------------

def _writer(sm, worker_id=7):
    """A SharedGPUStorage writer over ``sm`` with CPU stand-ins for the CUDA-only steps."""
    storage = object.__new__(SharedGPUStorage)
    storage.slot_manager = sm
    storage.metadata = sm.metadata
    storage.role = "reader"          # skips the writer-stream synchronize in mark_complete/abandon
    storage.device = "cpu"
    storage.num_shards = sm.num_shards
    storage.slots_per_shard = sm.slots_per_shard
    storage.shard_devices = ["cpu"] * sm.num_shards
    storage.shard_tensors = [{} for _ in range(sm.num_shards)]
    storage.config = SimpleNamespace(stale_timeout=1e9,
                                     replay_buffer=SimpleNamespace(window_mode="default"))
    storage.writer_worker_id = None
    storage.writer_slot_start = None
    storage.writer_claim = None
    storage._claim_lost_logged = False
    storage._last_slot_touch = time.monotonic()
    storage.flush_pending_copies = lambda *a, **k: None
    storage.synchronize_writes = lambda *a, **k: None
    storage.p2p_processes = {}

    def payload_issued(*args, **kwargs):
        raise AssertionError("payload copy issued for a range this writer no longer holds")
    storage._route_via_p2p = payload_issued
    storage._compute_preferred_shard = lambda: None
    return storage


def _reclaim(sm, start, count):
    _backdate(sm, start, count)
    sm.detect_and_clear_stale()


def test_claim_range_returns_the_identity_stamped_on_the_slots(sm):
    start, count, sequence, generation = sm.claim_range(worker_id=7, num_slots=BLOCK, block=False)
    assert (sm.metadata.slot_claim_seq[start:start + count] == sequence).all()
    assert (sm.metadata.slot_claim_generation[start:start + count] == generation).all()
    assert generation == sm.metadata.get_generation()
    assert sm.claim_range(worker_id=8, num_slots=SLOTS, block=False) == (0, 0, -1, -1)


def test_writer_stops_copying_once_its_range_is_handed_to_another_writer(sm):
    writer = _writer(sm)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    assert writer.writer_claim == (int(sm.metadata.slot_claim_seq[start]), sm.metadata.get_generation())
    assert SharedGPUStorage._claim_still_held(writer, start, count)
    with pytest.raises(AssertionError, match="payload copy issued"):   # held: the copy path is reached
        SharedGPUStorage.write_timestep(writer, start, count, 0, obs=torch.zeros(count, 1))

    _reclaim(sm, start, count)
    assert sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False) == (start, count)
    assert not SharedGPUStorage._claim_still_held(writer, start, count)
    # Neither per-step nor horizon-end writes reach the new owner's rows.
    SharedGPUStorage.write_timestep(writer, start, count, 1, obs=torch.zeros(count, 1))
    writer.role = "writer"
    SharedGPUStorage.set_batch_tensor(writer, "last_obs", start, count, torch.zeros(count, 1))
    assert (sm.metadata.slot_worker_ids[start:start + count] == 9).all()


def test_probe_ignores_ranges_other_than_the_current_claim(sm):
    writer = _writer(sm)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    other, _ = sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False)
    assert SharedGPUStorage._claim_still_held(writer, other, BLOCK)   # trailing tails fence themselves
    assert SharedGPUStorage._claim_still_held(writer, start, count)


def test_default_publication_is_fenced_on_the_claim_even_when_the_worker_id_is_reused(sm):
    writer = _writer(sm)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    _reclaim(sm, start, count)
    # A restarted process on the same DexScaleSimWorker reuses worker id 7 for the same range.
    assert sm.claim_slots(worker_id=7, num_slots=BLOCK, block=False) == (start, count)
    assert SharedGPUStorage.mark_complete(writer, start, count, policy_version=3) is False
    assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()


def test_shutdown_abandon_cannot_free_another_writers_live_claim(sm):
    writer = _writer(sm)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    _reclaim(sm, start, count)
    assert sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False) == (start, count)
    assert SharedGPUStorage.abandon_slots(writer, start, count) == 0     # on_shutdown's bare call
    assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()
    assert (sm.metadata.slot_worker_ids[start:start + count] == 9).all()

    fresh, _ = writer.claim_slots(7, BLOCK, block=False)
    assert SharedGPUStorage.abandon_slots(writer, fresh, BLOCK) == BLOCK  # its own live claim still returns
    assert (sm.metadata.slot_status[fresh:fresh + BLOCK] == STATUS_EMPTY).all()


def _p2p(alive, flush):
    return SimpleNamespace(process=SimpleNamespace(is_alive=lambda: alive), flush=flush)


def _record_flip(sm, order):
    real = sm.abandon_slots

    def abandon(*args, **kwargs):
        order.append("flip")
        return real(*args, **kwargs)
    sm.abandon_slots = abandon


def test_abandon_fences_queued_copies_before_the_range_becomes_claimable(sm):
    writer = _writer(sm)
    writer.role, writer.device = "writer", "cuda"
    order = []
    writer.p2p_processes = {0: _p2p(True, lambda timeout: order.append(("flush", timeout)))}
    writer.synchronize_writes = lambda s, c: order.append(("sync", s, c))
    _record_flip(sm, order)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    assert SharedGPUStorage.abandon_slots(writer, start, count) == count
    assert order == [("flush", 5.0), ("sync", start, count), "flip"]


def test_abandon_skips_a_dead_p2p_child_and_still_frees_the_range(sm):
    writer = _writer(sm)
    writer.role, writer.device = "writer", "cuda"
    order = []
    writer.p2p_processes = {0: _p2p(False, lambda timeout: pytest.fail("a dead child cannot be flushed"))}
    writer.synchronize_writes = lambda s, c: order.append(("sync", s, c))
    start, count = writer.claim_slots(7, BLOCK, block=False)
    assert SharedGPUStorage.abandon_slots(writer, start, count) == count
    assert order == [("sync", start, count)]
    assert (sm.metadata.slot_status[start:start + count] == STATUS_EMPTY).all()


def test_abandon_refuses_while_a_live_p2p_child_is_wedged(sm):
    writer = _writer(sm)
    writer.role, writer.device = "writer", "cuda"

    def wedged(timeout):
        raise TimeoutError("P2P flush timed out")
    writer.p2p_processes = {0: _p2p(True, wedged)}
    start, count = writer.claim_slots(7, BLOCK, block=False)
    with pytest.raises(TimeoutError):
        SharedGPUStorage.abandon_slots(writer, start, count)
    assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()   # the stale sweep's job now


def test_a_lost_claim_does_not_heartbeat_the_new_owners_range(sm):
    writer = _writer(sm)
    writer.config.stale_timeout = sm.stale_timeout
    writer._last_slot_touch = 0.0                                  # a heartbeat is due on the next write
    start, count = writer.claim_slots(7, BLOCK, block=False)
    _reclaim(sm, start, count)
    assert sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False) == (start, count)
    _backdate(sm, start, count)                                    # B has gone silent
    stamps = sm.metadata.slot_last_updated[start:start + count].copy()
    SharedGPUStorage.write_timestep(writer, start, count, 0, obs=torch.zeros(count, 1))   # suppressed
    assert (sm.metadata.slot_last_updated[start:start + count] == stamps).all()
    sm.detect_and_clear_stale()                                    # A's stale heartbeat did not keep B alive
    assert (sm.metadata.slot_status[start:start + count] == STATUS_EMPTY).all()


def test_probe_rejects_a_reused_sequence_after_clear(sm):
    writer = _writer(sm)
    start, count = writer.claim_slots(7, BLOCK, block=False)
    sequence, generation = writer.writer_claim
    _reclaim(sm, start, count)
    sm.clear()                                            # resets next_claim_seq: B's first claim reuses seq 0
    assert sm.claim_slots(worker_id=9, num_slots=BLOCK, block=False) == (start, count)
    assert int(sm.metadata.slot_claim_seq[start]) == sequence
    assert int(sm.metadata.slot_claim_generation[start]) == generation + 1
    assert not SharedGPUStorage._claim_still_held(writer, start, count)


@pytest.mark.parametrize("fail_fence", [False, True])
def test_rollout_release_fences_its_current_claim_before_reuse(sm, fail_fence):
    writer = _writer(sm)
    writer.role, writer.device = "writer", "cuda"
    start, count = writer.claim_slots(7, BLOCK, block=False)
    rollout = SimpleNamespace(storage=writer, slot_start=start, slot_count=count, local_scalar_aggregates={})
    events = []
    writer.p2p_processes = {0: _p2p(True, lambda timeout: events.append("flush"))}

    def synchronize(claim_start, claim_count):
        assert (claim_start, claim_count) == (start, count)
        assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()
        events.append("sync")
        if fail_fence:
            raise RuntimeError("unfinished GPU writes")

    writer.synchronize_writes = synchronize
    _record_flip(sm, events)
    if fail_fence:
        with pytest.raises(RuntimeError, match="unfinished GPU writes"):
            Rollout.release_rollout_claims(rollout)
        assert events == ["flush", "sync"]
        assert (rollout.slot_start, rollout.slot_count) == (start, count)
        assert (sm.metadata.slot_status[start:start + count] == STATUS_FILLING).all()
    else:
        Rollout.release_rollout_claims(rollout)
        assert events == ["flush", "sync", "flip"]
        assert rollout.slot_start is None and rollout.slot_count is None
        assert sm.claim_slots(9, BLOCK, block=False) == (start, count)
