"""Per-slot ``slot_policy_version`` stamp — the async staleness/version-gap input.

Pins the three correctness properties of the new metadata column:
  1. the four per-slot arrays don't alias (distinct sentinels survive),
  2. create and attach map the column at the SAME offset (cross-process: the
     rollout writes the version, the learner reads it from the same shm),
  3. ``SlotManager.mark_complete`` stamps the version on exactly the marked slots.
"""
import os

import numpy as np
import pytest

from dex_scale.replay_buffers.shared_metadata import (
    STATUS_COMPLETE,
    SharedMetadata,
)
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer]


@pytest.fixture
def meta():
    md = SharedMetadata(f"test_spv_{os.getpid()}", max_num_slots=64, create=True)
    yield md
    md.close()
    md.unlink()


def test_arrays_do_not_alias(meta):
    meta.slot_worker_ids[:] = np.arange(64, dtype=np.int32)
    meta.slot_status[:] = (np.arange(64) % 4).astype(np.int8)
    meta.slot_last_updated[:] = np.arange(64, dtype=np.float64) * 1.5
    meta.slot_policy_version[:] = np.arange(100, 164, dtype=np.int64)

    assert np.array_equal(meta.slot_worker_ids, np.arange(64))
    assert np.array_equal(meta.slot_status, (np.arange(64) % 4).astype(np.int8))
    assert np.array_equal(meta.slot_last_updated, np.arange(64) * 1.5)
    assert np.array_equal(meta.slot_policy_version, np.arange(100, 164))


def test_create_and_attach_agree_on_offset(meta):
    # Writer (rollout) attaches the same shm with create=False; the version it
    # writes must land where the owner (learner) reads it.
    meta.slot_policy_version[:] = np.arange(200, 264, dtype=np.int64)
    attached = SharedMetadata(meta.buffer_name, max_num_slots=64, create=False)
    try:
        assert np.array_equal(attached.slot_policy_version, np.arange(200, 264))
        attached.slot_policy_version[7] = 9999
        assert meta.slot_policy_version[7] == 9999   # write is visible to owner
    finally:
        attached.close()


def test_mark_complete_stamps_version(meta):
    sm = SlotManager(metadata=meta, num_shards=1, slots_per_shard=64)
    for worker in range(3):                                 # positions 0, 4, 8 claimed
        sm.claim_slots(worker_id=worker, num_slots=4, block=False)
    sm.mark_complete(start_idx=8, count=4, policy_version=42, worker_id=2)

    assert np.all(meta.slot_policy_version[8:12] == 42)
    assert np.all(meta.slot_status[8:12] == STATUS_COMPLETE)
    assert np.all(meta.slot_policy_version[:8] == 0)      # neighbours untouched
    assert np.all(meta.slot_policy_version[12:] == 0)
