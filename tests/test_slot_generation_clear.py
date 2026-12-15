"""Buffer generation + clear(): the learner-swap boundary on the SlotManager.

CPU-shm host (no GPU), like test_slot_host.py. Pins the two mechanics Feature B
(detachable buffer) needs: a slot remembers the generation it was claimed at, and
clear() retires the resident pool + bumps the generation so a fill that started
before a swap never becomes COMPLETE.
"""
import uuid

import numpy as np
import pytest

from dex_scale.replay_buffers.shared_metadata import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
    STATUS_FILLING,
    SharedMetadata,
)
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.config import BufferConfig

pytestmark = [pytest.mark.replay_buffer]

T = 4
RNG = np.random.default_rng(0)


@pytest.fixture
def md():
    m = SharedMetadata(f"gen_test_{uuid.uuid4().hex[:8]}", max_num_slots=16, create=True)
    yield m
    m.close()
    m.unlink()


def _mgr(md) -> SlotManager:
    return SlotManager(md, num_shards=1, replay_buffer=BufferConfig(round_slots=4),
                       timesteps=T)


def test_claim_stamps_the_current_generation(md):
    sm = _mgr(md)
    assert md.get_generation() == 0
    s, c = sm.claim_slots(worker_id=7, num_slots=4, block=False)
    assert (md.slot_claim_generation[s:s + c] == 0).all()
    sm.clear()  # -> generation 1
    s2, c2 = sm.claim_slots(worker_id=7, num_slots=4, block=False)
    assert (md.slot_claim_generation[s2:s2 + c2] == 1).all()


def test_clear_bumps_generation_resets_complete_and_leaves_filling(md):
    sm = _mgr(md)
    # one COMPLETE slot-block, one still FILLING (claimed, not completed).
    s_done, c_done = sm.claim_slots(worker_id=1, num_slots=4, block=False)
    assert sm.mark_complete(s_done, c_done, policy_version=5, worker_id=1) is True
    s_fill, c_fill = sm.claim_slots(worker_id=2, num_slots=4, block=False)
    md.add_inserted_units(16)
    status_before = md.slot_status  # identity check: reset is in-place, no realloc

    gen = sm.clear()

    assert gen == 1 and md.get_generation() == 1
    assert md.slot_status is status_before                       # same SHM view, no realloc
    # COMPLETE block retired to EMPTY, its columns back to defaults
    assert (md.slot_status[s_done:s_done + c_done] == STATUS_EMPTY).all()
    assert (md.slot_worker_ids[s_done:s_done + c_done] == -1).all()
    assert (md.slot_policy_version[s_done:s_done + c_done] == 0).all()
    assert (md.slot_claim_generation[s_done:s_done + c_done] == -1).all()
    # FILLING block untouched — it belongs to its writer
    assert (md.slot_status[s_fill:s_fill + c_fill] == STATUS_FILLING).all()
    assert (md.slot_worker_ids[s_fill:s_fill + c_fill] == 2).all()
    # slot-table counters zeroed
    assert md.get_inserted_units() == 0 and md.get_trained_units() == 0


def test_pre_swap_fill_is_retired_at_mark_complete(md, capsys):
    """The peer's pin: claim (gen 0) -> clear() (gen 1) -> mark_complete ->
    slots EMPTY not COMPLETE, discard logged; a claim after clear completes."""
    sm = _mgr(md)
    s, c = sm.claim_slots(worker_id=3, num_slots=4, block=False)   # generation 0
    assert (md.slot_status[s:s + c] == STATUS_FILLING).all()

    sm.clear()                                                     # generation 1, FILLING left alone
    assert (md.slot_status[s:s + c] == STATUS_FILLING).all()

    completed = sm.mark_complete(s, c, policy_version=9, worker_id=3)
    assert completed is False                                     # pre-reset horizon refused
    assert (md.slot_status[s:s + c] == STATUS_EMPTY).all()        # WHOLE range retired, not COMPLETE
    assert (md.slot_worker_ids[s:s + c] == -1).all()             # worker cleared
    assert md.get_inserted_units() == 0                          # abandon doesn't drive inserted negative
    assert "older generation" in capsys.readouterr().out

    # a fresh claim at the current generation completes normally
    s2, c2 = sm.claim_slots(worker_id=3, num_slots=4, block=False)
    assert sm.mark_complete(s2, c2, policy_version=9, worker_id=3) is True
    assert (md.slot_status[s2:s2 + c2] == STATUS_COMPLETE).all()


def test_mark_complete_raises_on_a_mixed_generation_range(md):
    """A claim block shares one generation; a range with mixed generations is
    table corruption, not a stale-swap — fail loud rather than retire a subset."""
    sm = _mgr(md)
    s, c = sm.claim_slots(worker_id=1, num_slots=4, block=False)
    md.slot_claim_generation[s + 1] = 5                          # corrupt one slot's generation
    with pytest.raises(RuntimeError, match="mixed claim generations"):
        sm.mark_complete(s, c, policy_version=1, worker_id=1)


def test_clear_refuses_while_a_slot_is_leased(md):
    """A leased COMPLETE slot is under an in-flight read; clearing it out from
    under the reader is a torn read. clear() must refuse until the learner
    detaches (releases its batch)."""
    sm = _mgr(md)
    s, c = sm.claim_slots(worker_id=1, num_slots=4, block=False)
    sm.mark_complete(s, c, policy_version=1, worker_id=1)
    idx = sm.select_batch(0, 16, run=4, block=4, strategy=None, rng=RNG)  # leases the block
    assert (md.slot_lease_count[idx] == 1).all()
    with pytest.raises(RuntimeError, match="still leased"):
        sm.clear()
    sm.consume_batch(idx)                                        # learner detaches: leases released
    assert sm.clear() == 1                                       # now it succeeds


def test_clear_on_empty_pool_just_bumps_generation(md):
    sm = _mgr(md)
    assert sm.clear() == 1
    assert md.get_empty_count() == md.max_num_slots
    assert sm.clear() == 2
