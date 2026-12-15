"""Grid-aligned, locality-aware claims on the real slot table.

Claims land only on grid positions ``{0, num_slots, 2*num_slots, …}`` so N
writers can never fragment a shard boundary past contiguity; among EMPTY
positions the writer's shard is preferred (pure-local, then straddling,
then foreign). Under the default ``claim_locality=require`` a colocated
writer whose claim fits its shard stays on the pure-local tier; ``prefer``
walks the whole order. Ages and leases decide recycling, not locality.
"""
from __future__ import annotations

import uuid

import pytest

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import STATUS_EMPTY, SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer]

SLOTS, SHARD, CLAIM = 12288, 6144, 4096


@pytest.fixture
def md():
    md = SharedMetadata(f"grid_{uuid.uuid4().hex[:8]}", max_num_slots=SLOTS, create=True)
    try:
        yield md
    finally:
        md.close()
        md.unlink()


@pytest.fixture
def sm(md):
    return SlotManager(md, num_shards=2, slots_per_shard=SHARD, timesteps=1)


def claim(sm, preferred, worker=1):
    start, count = sm.claim_slots(worker, CLAIM, block=False, preferred_shard=preferred)
    return start if count else None


def test_three_workers_two_shards_no_deadlock(sm):
    """3 × 4096 into 2 × 6144: positions 0 (shard 0), 4096 (straddles),
    8192 (shard 1). Linear first-fit handed the straddling position to the
    first local writer and starved the third; the grid keeps it for the
    writer that needs it."""
    assert claim(sm, 0) == 0
    assert claim(sm, 1) == 8192
    assert claim(sm, None) == 4096


def test_pure_local_beats_straddling_beats_foreign(md):
    sm = SlotManager(md, num_shards=2, slots_per_shard=SHARD, timesteps=1,
                     replay_buffer=BufferConfig(claim_locality="prefer"))
    assert claim(sm, 1) == 8192          # pure-local to shard 1 over the straddler
    assert claim(sm, 1) == 4096          # straddling into shard 1 over foreign 0
    assert claim(sm, 1) == 0             # only foreign left
    assert claim(sm, 1) is None          # full; free_after_use never recycles


def test_no_preference_takes_the_lowest_empty_position(sm):
    assert claim(sm, None) == 0
    assert claim(sm, None) == 4096


def test_partially_occupied_position_is_not_claimable(sm):
    sm.metadata.slot_status[0:1] = 1     # one FILLING slot inside position 0
    sm.metadata.slot_status[4096:8192] = 2
    sm.metadata.slot_status[8192:12288] = 1
    assert claim(sm, 0) is None
    sm.metadata.slot_status[:] = STATUS_EMPTY
    assert claim(sm, 0) == 0


def test_stale_reclaim_makes_the_position_reusable(sm):
    sm.stale_timeout = 0.0
    assert claim(sm, 0, worker=7) == 0
    assert claim(sm, 0, worker=7) is None            # the restart waits for its own position
    sm.metadata.slot_last_updated[:] -= 1.0
    sm.detect_and_clear_stale()
    assert claim(sm, 0, worker=8) == 0               # reclaimed, and claimable again


def test_claim_must_tile_the_buffer(sm):
    with pytest.raises(ValueError, match="tile"):
        sm.claim_slots(1, 5000, block=False)
