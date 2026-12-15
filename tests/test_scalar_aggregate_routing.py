"""Regression: scalar-aggregate writes route to ONE shard per writer
(the writer's ``preferred_shard`` when colocated, else the shard the
slot allocator placed the writer's data in) instead of broadcasting
to all shards.

The bug
=======
Pre-fix, ``commit_scalar_aggregates`` looped over every shard:

    for shard_idx in range(num_shards):
        tensor = _get_shard_extra_tensor(shard_idx, name)
        tensor.add_(values.to(tensor.device, non_blocking=True))

For multi-shard configs each writer issued ``9 info_tensors ×
num_shards`` cross-device async PCIe copies per horizon. Under
multi-rank dex_scale (4 rollouts × 4 shards) this was 144 simultaneous
cross-device copies per horizon. Tail latency on these stalled
writers past the 60 s heartbeat timeout → cascading worker restarts.

The fix
=======
Each writer picks ONE destination shard via the same
``preferred_shard`` mechanism the grid-aligned slot allocator uses:

  * **Colocated** (writer device matches some shard owner): route to
    that shard — intra-device add, zero cross-PCIe traffic.
  * **Disjoint** (no colocated shard, e.g. multi-pod): route to the
    shard the slot allocator put this writer's per-step data in
    (``writer_slot_start // slots_per_shard``). Keeps aggregates and
    per-step data on the same shard regardless of fall-through.

Derivation is dynamic — no cached ``_aggregate_shard_idx`` field. The
home shard is recomputed on every aggregate write from current state
(``shard_devices``, ``writer_slot_start``).

Learner reassembles via ``dist.all_reduce(SUM)`` on its local shard's
aggregate and its matching per-shard contribution counter; both are summed
across the learner ranks.

What this test pins
===================
1. ``_aggregate_shard_for_writer`` returns the colocated shard when
   the writer's device matches a shard owner's device.
2. Falls back to ``writer_slot_start // slots_per_shard`` (the actual
   data shard) when no colocated shard exists.
3. Returns 0 only as a pre-claim bounded fallback (unreachable in
   steady state).
4. ``commit_scalar_aggregates`` writes to ONE shard, not all —
   asserted via the source-code shape.
5. No stale ``_aggregate_shard_idx`` field remains on the buffer —
   the derivation is fully dynamic.
"""

from __future__ import annotations

import inspect
import textwrap
from unittest.mock import MagicMock

import pytest

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


def _make_writer_mock(
    *,
    device: str,
    shard_devices: list,
    num_shards: int,
    slots_per_shard: int,
    writer_slot_start=None,
):
    """Build a MagicMock SharedGPUStorage with just the fields the
    aggregate router reads, so the test exercises the actual unbound
    method against a controlled state."""
    buf = MagicMock(spec=SharedGPUStorage)
    buf.role = "writer"
    buf.config = MagicMock()
    buf.config.device = device
    buf.shard_devices = shard_devices
    buf.num_shards = num_shards
    buf.slots_per_shard = slots_per_shard
    buf.writer_slot_start = writer_slot_start
    # Bind the unbound helper so the routing logic uses our mock state.
    buf._compute_preferred_shard = lambda: SharedGPUStorage._compute_preferred_shard(buf)
    return buf


# ---------------------------------------------------------------------------
# ``_aggregate_shard_for_writer`` — derives shard dynamically
# ---------------------------------------------------------------------------

def test_aggregate_routes_to_colocated_shard():
    """Colocated case: writer's CUDA device matches some shard owner's
    device → aggregate goes to that shard. Intra-device add, free."""
    buf = _make_writer_mock(
        device="cuda:2",
        shard_devices=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
        num_shards=4,
        slots_per_shard=4096,
        writer_slot_start=8192,  # in shard 2 — irrelevant when colocated
    )
    assert SharedGPUStorage._aggregate_shard_for_writer(buf) == 2


def test_aggregate_disjoint_falls_through_to_slot_start_shard():
    """Disjoint case: writer on cuda:5 (no shard owner there) → aggregate
    routes to whichever shard the slot allocator placed the writer's
    per-step data in. Per-step writes and aggregates land in the same
    shard regardless of cross-device fall-through."""
    buf = _make_writer_mock(
        device="cuda:5",
        shard_devices=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
        num_shards=4,
        slots_per_shard=4096,
        writer_slot_start=12288,  # in shard 3
    )
    assert SharedGPUStorage._aggregate_shard_for_writer(buf) == 3


def test_aggregate_disjoint_distributes_via_grid_allocator():
    """Different writers in disjoint layouts land on different grid
    positions via the allocator → aggregates naturally distribute
    across shards, no fan-in pile-up on shard 0."""
    shard_devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    # 4 writers, each placed in a different shard's grid position.
    for shard_idx in range(4):
        buf = _make_writer_mock(
            device="cuda:5",
            shard_devices=shard_devices,
            num_shards=4,
            slots_per_shard=4096,
            writer_slot_start=shard_idx * 4096,
        )
        assert SharedGPUStorage._aggregate_shard_for_writer(buf) == shard_idx


def test_aggregate_pre_claim_returns_zero_bounded_fallback():
    """Before ``claim_slots`` runs, ``writer_slot_start`` is None and
    (in disjoint layouts) there's no colocated shard either. Returns
    0 as a bounded fallback. Unreachable in steady state because the
    rollout claims slots before any aggregate write."""
    buf = _make_writer_mock(
        device="cuda:5",
        shard_devices=["cuda:0", "cuda:1"],
        num_shards=2,
        slots_per_shard=4096,
        writer_slot_start=None,
    )
    assert SharedGPUStorage._aggregate_shard_for_writer(buf) == 0


def test_aggregate_skips_none_in_shard_devices():
    """``shard_devices`` may contain ``None`` entries for shards whose
    IPC handles haven't been published yet. Lookup must skip them and
    continue searching for a colocated match."""
    buf = _make_writer_mock(
        device="cuda:2",
        shard_devices=[None, None, "cuda:2", "cuda:3"],
        num_shards=4,
        slots_per_shard=4096,
        writer_slot_start=0,
    )
    assert SharedGPUStorage._aggregate_shard_for_writer(buf) == 2


def test_aggregate_single_shard_back_compat():
    """``num_shards == 1`` → only shard 0 exists, writer is colocated
    by definition (single buffer, single shard, single device)."""
    buf = _make_writer_mock(
        device="cuda:0",
        shard_devices=["cuda:0"],
        num_shards=1,
        slots_per_shard=16384,
        writer_slot_start=0,
    )
    assert SharedGPUStorage._aggregate_shard_for_writer(buf) == 0


# ---------------------------------------------------------------------------
# Cache-elimination invariants
# ---------------------------------------------------------------------------

def test_no_aggregate_shard_idx_cache_field():
    """The ``_aggregate_shard_idx`` cache from earlier iterations was
    replaced with dynamic derivation from ``writer_slot_start``. The
    field must NOT be initialized on the buffer — its presence would
    suggest someone re-introduced a cached decision.
    """
    src = inspect.getsource(SharedGPUStorage.__init__)
    assert "_aggregate_shard_idx" not in src, (
        "BUG: ``_aggregate_shard_idx`` field reappeared in __init__. "
        "The aggregate router now derives the home shard dynamically "
        "from ``writer_slot_start`` and the colocated-device lookup — "
        "no cached decision should be stored."
    )


def test_segment_with_src_has_no_aggregate_side_effect():
    """``_segment_with_src`` was briefly populating
    ``_aggregate_shard_idx`` as a side effect; that path is gone now
    that aggregates derive the shard from ``writer_slot_start``. The
    helper must be a pure generator with no aggregate-routing state.
    """
    src = inspect.getsource(SharedGPUStorage._segment_with_src)
    assert "_aggregate_shard_idx" not in src, (
        "BUG: ``_segment_with_src`` is mutating ``_aggregate_shard_idx`` "
        "again. The aggregate home shard is now derived from "
        "``writer_slot_start`` (set once in ``claim_slots``), so this "
        "helper should have no aggregate-routing side effect."
    )


# ---------------------------------------------------------------------------
# Code-shape: ``commit_scalar_aggregates`` writes to ONE shard
# ---------------------------------------------------------------------------

def test_commit_scalar_aggregates_writes_only_one_shard():
    """``commit_scalar_aggregates`` must NOT iterate all shards. It
    picks one shard via ``_aggregate_shard_for_writer`` and writes
    only there. Catches the regression where someone reintroduces the
    broadcast loop."""
    src = textwrap.dedent(inspect.getsource(SharedGPUStorage.commit_scalar_aggregates))

    # Strip the docstring so we only search the code body.
    open_q = src.find('"""')
    if open_q != -1:
        close_q = src.find('"""', open_q + 3)
        if close_q != -1:
            src = src[:open_q] + src[close_q + 3:]

    assert "_aggregate_shard_for_writer" in src, (
        "commit_scalar_aggregates must route via _aggregate_shard_for_writer"
    )
    assert "for shard_idx in range" not in src, (
        "BUG: commit_scalar_aggregates is broadcasting to all shards again. "
        "This generated N×9 cross-device PCIe copies per writer per horizon "
        "under multi-shard dex_scale, occasionally stalling writers past the "
        "60 s heartbeat timeout."
    )
