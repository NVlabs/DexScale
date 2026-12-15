"""Per-shard scalar-aggregate contribution counters (async-PPO regression fix).

The bug
=======
After the async-PPO change removed the lockstep training flag, the
scalar-aggregate divisor was read inconsistently with its numerator:

  * a SINGLE per-node counter (``metadata[8]``) was read at *wait* time
    (before training), while the all-reduced numerator was finalized at
    *staging* time (after training). In async, producers flush in that
    gap → numerator grew, divisor was stale-low → ``Info/*`` inflated
    above its physical max (e.g. ``hand_to_object`` ≈ 1.36 > 1.0).
  * the shared counter was reset by every owner rank and contributed to
    the all_reduce by rank-0 only — mismatched against the per-rank,
    all-reduced numerator.

The fix
=======
One contribution counter PER SHARD (= per learner local rank). The
writer that routes a horizon's aggregates to shard S bumps S's counter
in the *same lock cycle* as the adds (:meth:`commit_scalar_aggregates`);
shard S's owner reads + resets only its own counter, and every rank
stages its own shard's count into the all_reduce. Numerator and divisor
are then summed over the same shards → no inflation, sync or async.

These tests are CPU-only: ``SharedMetadata`` is plain shared memory and
the routing/commit logic is exercised against a mock buffer with real
CPU tensors, so no CUDA / IPC is required.
"""

from __future__ import annotations

import inspect
from unittest.mock import MagicMock

import pytest
import torch

from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

pytestmark = [pytest.mark.replay_buffer]


def _meta(name: str, slots: int = 8) -> SharedMetadata:
    return SharedMetadata(buffer_name=name, max_num_slots=slots, create=True)


# ---------------------------------------------------------------------------
# SharedMetadata — per-shard counters
# ---------------------------------------------------------------------------

def test_shard_counters_increment_get_reset_isolated():
    """Each shard's counter is independent: incrementing/resetting one
    must not touch another."""
    md = _meta("tpsc_basic")
    try:
        with md:  # holds the lock for the increments
            md.increment_shard_contributions(0)
            md.increment_shard_contributions(0)
            md.increment_shard_contributions(3)
        assert md.get_shard_contributions(0) == 2
        assert md.get_shard_contributions(3) == 1
        assert md.get_shard_contributions(1) == 0
        with md:
            md.reset_shard_contributions(0)
        assert md.get_shard_contributions(0) == 0
        assert md.get_shard_contributions(3) == 1  # sibling untouched
    finally:
        md.close()
        md.unlink()


def test_shard_counter_out_of_range_raises():
    """Index guard fires above _MAX_SHARDS so a too-large local rank is a
    clear error, not silent corruption of an adjacent field."""
    md = _meta("tpsc_range")
    try:
        with pytest.raises(ValueError, match="out of range"):
            md.get_shard_contributions(SharedMetadata._MAX_SHARDS)
    finally:
        md.close()
        md.unlink()


def test_shard_counters_dont_alias_global_fields():
    """The per-shard region sits above the connection/slot counters, so
    bumping a shard counter must not perturb e.g. writer connections."""
    md = _meta("tpsc_alias")
    try:
        with md:
            md.increment_writer_connections()
            md.increment_shard_contributions(0)
        assert md.get_active_writer_connections() == 1
        assert md.get_shard_contributions(0) == 1
    finally:
        md.close()
        md.unlink()


# ---------------------------------------------------------------------------
# commit_scalar_aggregates — adds + count to the SAME shard, atomically
# ---------------------------------------------------------------------------

def _writer_with_meta(name: str, *, device: str, num_shards: int = 4,
                      slots_per_shard: int = 4, writer_slot_start: int = 0):
    buf = MagicMock(spec=SharedGPUStorage)
    buf.verbose = False
    buf.role = "writer"
    buf.config = MagicMock()
    buf.config.device = device
    buf.shard_devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    buf.num_shards = num_shards
    buf.slots_per_shard = slots_per_shard
    buf.writer_slot_start = writer_slot_start
    buf.shard_index = 0
    md = SharedMetadata(buffer_name=name,
                        max_num_slots=num_shards * slots_per_shard, create=True)
    buf.slot_manager = MagicMock()
    buf.slot_manager.metadata = md
    buf._compute_preferred_shard = lambda: SharedGPUStorage._compute_preferred_shard(buf)
    buf._aggregate_shard_for_writer = lambda: SharedGPUStorage._aggregate_shard_for_writer(buf)
    # Real CPU tensors per (shard, name) so .add_ accumulates for real.
    store: dict = {}
    buf._get_shard_extra_tensor = lambda s, t: store.setdefault((s, t), torch.zeros(3))
    return buf, md, store


def test_commit_routes_count_and_adds_to_same_shard(monkeypatch):
    """The contribution count lands on the SAME shard the aggregates do,
    and accumulates one per horizon."""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: MagicMock())
    buf, md, store = _writer_with_meta("tpsc_commit", device="cuda:1")  # colocated → shard 1
    try:
        vals = torch.tensor([1.0, 2.0, 3.0])
        SharedGPUStorage.commit_scalar_aggregates(buf, {"info_a": vals, "info_b": vals})
        assert md.get_shard_contributions(1) == 1  # one horizon, on the routed shard
        assert md.get_shard_contributions(0) == 0
        assert torch.allclose(store[(1, "info_a")], vals)
        assert torch.allclose(store[(1, "info_b")], vals)

        SharedGPUStorage.commit_scalar_aggregates(buf, {"info_a": vals})
        assert md.get_shard_contributions(1) == 2          # count tracks horizons
        assert torch.allclose(store[(1, "info_a")], vals * 2)
    finally:
        md.close()
        md.unlink()


# ---------------------------------------------------------------------------
# Code-shape invariants — the atomicity + per-shard divisor contract
# ---------------------------------------------------------------------------

def test_commit_is_single_lock_cycle_with_count_inside():
    """commit_scalar_aggregates must take the metadata lock exactly once and
    bump the per-shard count INSIDE it — so the shard's tensors and its count
    can never disagree across the read/reset boundary."""
    src = inspect.getsource(SharedGPUStorage.commit_scalar_aggregates)
    assert src.count("acquire_lock") == 1, "exactly one lock cycle per horizon"
    assert "increment_shard_contributions" in src, "must bump the per-shard counter"
    assert src.index("increment_shard_contributions") < src.index("release_lock"), \
        "the count bump must be inside the lock, alongside the adds"


def test_reset_zeros_count_under_lock():
    """reset_scalar_aggregates must reset THIS shard's count under the lock
    (atomic with zeroing the tensors), not a shared global counter."""
    src = inspect.getsource(SharedGPUStorage.reset_scalar_aggregates)
    assert "with self.slot_manager.metadata:" in src
    body = inspect.getsource(SharedGPUStorage.reset_scalar_aggregates_locked)
    assert "reset_shard_contributions(self.shard_index)" in body
    assert "metadata[8]" not in src + body, "the single shared counter must be gone"


def test_learner_divisor_is_per_shard_and_read_inside_acquire():
    """The Info/* divisor is THIS shard's count, read inside the acquire that
    holds the slots and before the same acquire resets the aggregates — so a
    reclaiming rollout can neither add to a counted batch nor be zeroed
    half-counted."""
    from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
    src = inspect.getsource(SharedSlotBuffer.acquire_horizons)
    assert "self.storage.scalar_contributions()" in src, "the backing reads its own shard's count"
    assert src.index("scalar_contributions()") < src.index("reset_scalar_aggregates"), \
        "the count is read before the aggregates reset, in the same acquire"
