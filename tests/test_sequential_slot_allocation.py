"""Tests for sequential first-fit contiguous slot allocation.

claim_slots always performs a linear scan from slot 0 and returns the
lowest-indexed contiguous run.  No locality preference.

Scenario: 2 rollouts × 4096 envs in a 12288-slot buffer (2 shards of 6144).

H1:
  Rollout A → [0:4096]    (entirely within shard 0)
  Rollout B → [4096:8192] (straddles shard boundary at 6144; still contiguous)
  Remaining empty: [8192:12288] — 4096 slots in shard 1

H2:
  First arrival → [8192:12288]
  Second arrival blocks (0 empty) until learner releases

After full release → next claim starts back at slot 0.
"""

import numpy as np
import pytest

from dex_scale.replay_buffers.shared_metadata import (
    SharedMetadata,
)
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_manager(total_slots: int, name: str, num_shards: int = 2) -> tuple[SlotManager, SharedMetadata]:
    md = SharedMetadata(buffer_name=name, max_num_slots=total_slots, create=True)
    slots_per_shard = total_slots // num_shards
    sm = SlotManager(
        metadata=md,
        stale_timeout=30.0,
        num_shards=num_shards,
        slots_per_shard=slots_per_shard,
    )
    return sm, md


# ---------------------------------------------------------------------------
# Core sequential-allocation tests
# ---------------------------------------------------------------------------

class TestSequentialSlotAllocation:
    """Two-rollout / 12288-slot scenario, pure-Python, no CUDA."""

    TOTAL = 12288
    SHARD_SIZE = 6144  # shard boundary: [0:6144] shard 0, [6144:12288] shard 1
    ROLLOUT_SIZE = 4096

    def test_first_claim_starts_at_zero(self):
        """Rollout A claims 4096 → starts at slot 0 (entirely in shard 0)."""
        sm, md = make_manager(self.TOTAL, "seq_first_claim")
        try:
            start, count = sm.claim_slots(worker_id=1, num_slots=self.ROLLOUT_SIZE, block=False)
            assert start == 0
            assert count == self.ROLLOUT_SIZE
        finally:
            md.unlink()

    def test_second_claim_is_contiguous_and_cross_shard(self):
        """Rollout B gets [4096:8192] — straddles the 6144 shard boundary."""
        sm, md = make_manager(self.TOTAL, "seq_second_cross_shard")
        try:
            # A claims [0:4096]
            sm.claim_slots(worker_id=1, num_slots=self.ROLLOUT_SIZE, block=False)

            # B must get [4096:8192]
            start, count = sm.claim_slots(worker_id=2, num_slots=self.ROLLOUT_SIZE, block=False)
            assert start == self.ROLLOUT_SIZE, f"Expected start=4096, got {start}"
            assert count == self.ROLLOUT_SIZE

            # Verify it actually straddles the shard boundary
            end = start + count  # 8192
            assert start <= self.SHARD_SIZE < end, (
                f"Claim [{start}:{end}] does not straddle shard boundary at {self.SHARD_SIZE}"
            )
        finally:
            md.unlink()

    def test_third_claim_is_fully_in_shard_1(self):
        """After A+B fill H1, [8192:12288] is empty — the next 4096-claim starts at 8192."""
        sm, md = make_manager(self.TOTAL, "seq_third_in_shard1")
        try:
            s_a, _ = sm.claim_slots(worker_id=1, num_slots=self.ROLLOUT_SIZE, block=False)
            s_b, _ = sm.claim_slots(worker_id=2, num_slots=self.ROLLOUT_SIZE, block=False)
            # Mark both COMPLETE
            sm.mark_complete(s_a, self.ROLLOUT_SIZE)
            sm.mark_complete(s_b, self.ROLLOUT_SIZE)

            # Third claim should land at 8192 (next empty run in shard 1)
            start, count = sm.claim_slots(worker_id=3, num_slots=self.ROLLOUT_SIZE, block=False)
            assert start == 2 * self.ROLLOUT_SIZE, f"Expected start=8192, got {start}"
            assert count == self.ROLLOUT_SIZE
            assert start >= self.SHARD_SIZE, f"Expected claim entirely in shard 1, got start={start}"
        finally:
            md.unlink()

    def test_fourth_concurrent_claim_returns_zero_zero(self):
        """When all slots are claimed/filled, block=False returns (0, 0)."""
        sm, md = make_manager(self.TOTAL, "seq_fourth_empty")
        try:
            sm.claim_slots(worker_id=1, num_slots=self.ROLLOUT_SIZE, block=False)
            sm.claim_slots(worker_id=2, num_slots=self.ROLLOUT_SIZE, block=False)
            sm.claim_slots(worker_id=3, num_slots=self.ROLLOUT_SIZE, block=False)

            # All 12288 slots are now FILLING; no room for a 4th 4096-claim
            result = sm.claim_slots(worker_id=4, num_slots=self.ROLLOUT_SIZE, block=False)
            assert result == (0, 0), f"Expected (0, 0), got {result}"
        finally:
            md.unlink()

    def test_after_full_release_claim_restarts_at_zero(self):
        """After learner releases all slots, next rollout starts at slot 0 again."""
        sm, md = make_manager(self.TOTAL, "seq_restart_at_zero")
        try:
            # H1: claim all three runs, mark complete
            s_a, _ = sm.claim_slots(worker_id=1, num_slots=self.ROLLOUT_SIZE, block=False)
            s_b, _ = sm.claim_slots(worker_id=2, num_slots=self.ROLLOUT_SIZE, block=False)
            s_c, _ = sm.claim_slots(worker_id=3, num_slots=self.ROLLOUT_SIZE, block=False)
            sm.mark_complete(s_a, self.ROLLOUT_SIZE)
            sm.mark_complete(s_b, self.ROLLOUT_SIZE)
            sm.mark_complete(s_c, self.ROLLOUT_SIZE)

            # Learner releases all 12288 slots
            all_indices = np.arange(self.TOTAL, dtype=np.int64)
            sm.release_slots(all_indices)

            # Next claim must start at 0
            start, count = sm.claim_slots(worker_id=10, num_slots=self.ROLLOUT_SIZE, block=False)
            assert start == 0, f"Expected restart at slot 0, got {start}"
            assert count == self.ROLLOUT_SIZE
        finally:
            md.unlink()


# ---------------------------------------------------------------------------
# Edge-case: single-slot and single-shard still work
# ---------------------------------------------------------------------------

class TestSequentialEdgeCases:

    def test_single_shard_single_slot(self):
        sm, md = make_manager(total_slots=4, name="seq_single_shard", num_shards=1)
        try:
            start, count = sm.claim_slots(worker_id=1, num_slots=2, block=False)
            assert start == 0 and count == 2
        finally:
            md.unlink()

    def test_request_more_than_total_is_a_config_error(self):
        sm, md = make_manager(total_slots=8, name="seq_over_request", num_shards=2)
        try:
            with pytest.raises(ValueError, match="tile"):
                sm.claim_slots(worker_id=1, num_slots=16, block=False)
        finally:
            md.unlink()

    def test_fragmented_no_contiguous_run(self):
        """Alternating FILLING/EMPTY slots: no contiguous run of 2 → (0, 0)."""
        from dex_scale.replay_buffers.shared_metadata import STATUS_FILLING
        sm, md = make_manager(total_slots=8, name="seq_fragmented", num_shards=2)
        try:
            md.acquire_lock()
            # Mark even slots FILLING (0, 2, 4, 6), odd remain EMPTY (1, 3, 5, 7)
            md.slot_status[0] = STATUS_FILLING
            md.slot_status[2] = STATUS_FILLING
            md.slot_status[4] = STATUS_FILLING
            md.slot_status[6] = STATUS_FILLING
            md.metadata[4] -= 4  # empty count
            md.metadata[5] += 4  # filling count
            md.release_lock()

            result = sm.claim_slots(worker_id=1, num_slots=2, block=False)
            assert result == (0, 0), f"Expected (0,0) with fragmented slots, got {result}"
        finally:
            md.unlink()
