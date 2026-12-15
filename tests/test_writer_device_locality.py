"""Regression: writers must use their OWN device for the buffer
config, not the owner-published device.

The bug
=======
``SharedGPUStorage.load_config(buffer_name)`` reads the buffer config
the OWNER published, which has ``device = <owner rank-0 device>`` (e.g.
``"cuda:0"``). Pre-fix, ``base_rollout._attach_storage`` constructed
``SharedGPUStorage(buffer_config, role="writer")`` without overriding
``device`` — so every writer's ``self.config.device`` was the owner's
device, regardless of which GPU the writer actually ran on.

Effect on the grid-aligned slot allocator:
``_compute_preferred_shard`` matches ``self.config.device`` against
``self.shard_devices``. With all writers reporting ``"cuda:0"``, all
writers' preferred shard was 0. First writer claimed pure-local
position 0 (in shard 0); the next three found 0 taken, fell through
to the foreign tier, and grabbed positions 4096 / 8192 / 12288 in
arrival order.

Each writer then wrote fully cross-device for its lifetime, spawning
a separate P2P process per (writer, destination-shard) pair — up to
``num_writers × num_shards`` P2P processes instead of the expected
``num_writers`` (one per writer's colocated shard).

The fix
=======
``_attach_storage`` overrides ``buffer_config.device`` with the
writer's actual device (``self.device``) after loading the published
config and before constructing the buffer. ``_compute_preferred_shard``
then correctly identifies the colocated shard for each writer; the
picker picks pure-local positions; each writer touches only its own
shard.

What this test pins
===================
1. ``_attach_storage`` writes ``self.device`` into
   ``buffer_config.device`` before constructing the buffer (code-shape).
2. End-to-end via mocks: 4 writers on cuda:0..3 against 4 shards on
   cuda:0..3, each writer's ``_compute_preferred_shard`` returns its
   own shard index.
3. The grid picker, given correct ``preferred_shard`` from each
   writer, places each writer into its pure-local position — no
   cross-shard scatter, no shard 0 pile-up.
"""

from __future__ import annotations

import inspect
import textwrap
import uuid
from unittest.mock import MagicMock

import pytest

from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

pytestmark = [pytest.mark.replay_buffer]

# ---------------------------------------------------------------------------
# Code-shape: ``_attach_storage`` overrides device
# ---------------------------------------------------------------------------

def test_attach_storage_overrides_device_with_writer_device():
    """``_attach_storage`` must override ``buffer_config.device`` with
    ``self.device`` after loading the published config, before
    constructing the buffer. Without this, every writer sees the
    owner's device and the locality picker can't distinguish them."""
    from dex_scale.rollouts.base import Rollout

    src = textwrap.dedent(inspect.getsource(Rollout._attach_storage))

    assert "buffer_config.device" in src, (
        "_attach_storage must override buffer_config.device — otherwise "
        "every writer sees the owner's device and the grid picker routes "
        "all writers to shard 0's pure-local position, fragmenting the rest "
        "into foreign-tier placements with N²-scaling P2P processes."
    )
    assert "self.device" in src
    # Find the assignment, ensure self.device is the source
    lines = [
        line.strip() for line in src.splitlines()
        if "buffer_config.device" in line and "=" in line
    ]
    assert any("self.device" in line for line in lines), (
        f"buffer_config.device assignment should use self.device — got: {lines}"
    )


# ---------------------------------------------------------------------------
# End-to-end via mocks: each writer's preferred_shard resolves correctly
# ---------------------------------------------------------------------------

def _make_writer_buffer(*, writer_device: str, shard_devices: list):
    """Build a minimal SharedGPUStorage-like mock that exercises
    ``_compute_preferred_shard`` against a controlled state — simulating
    a writer that has loaded the buffer config and (after the fix)
    overridden config.device with its own device."""
    buf = MagicMock(spec=SharedGPUStorage)
    buf.role = "writer"
    buf.config = MagicMock()
    buf.config.device = writer_device
    buf.shard_devices = shard_devices
    return buf


def test_each_writer_resolves_to_its_own_shard():
    """The headline behavior: 4 writers on cuda:0..3 each resolve to
    their own pure-local shard via ``_compute_preferred_shard``."""
    shard_devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    for gpu_idx in range(4):
        buf = _make_writer_buffer(
            writer_device=f"cuda:{gpu_idx}",
            shard_devices=shard_devices,
        )
        result = SharedGPUStorage._compute_preferred_shard(buf)
        assert result == gpu_idx, (
            f"writer on cuda:{gpu_idx} should resolve to shard {gpu_idx}, "
            f"got {result}. The bug pre-fix had all writers reporting the "
            f"owner's device → all resolved to shard 0."
        )


def test_bug_scenario_pre_fix_resolves_all_to_shard_zero():
    """Reproduce the pre-fix behavior: every writer's ``config.device``
    is the owner's device ("cuda:0"), so they all resolve to shard 0.
    This test is the negative-example baseline — pins what the fix
    avoids."""
    shard_devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    # Pre-fix: all writers used the OWNER's device, not their own.
    for _gpu_idx in range(4):
        buf = _make_writer_buffer(
            writer_device="cuda:0",  # the bug: owner's device, not writer's
            shard_devices=shard_devices,
        )
        result = SharedGPUStorage._compute_preferred_shard(buf)
        assert result == 0, (
            "pre-fix baseline: every writer with config.device=cuda:0 "
            "resolves to shard 0, regardless of where it actually runs. "
            "Documents the fragmentation the override fixes."
        )


# ---------------------------------------------------------------------------
# Grid picker pinning: writers with correct preferred_shard get pure-local
# ---------------------------------------------------------------------------

def test_grid_picker_places_each_writer_in_own_shard_after_fix():
    """End-to-end: with the device-override fix, 4 writers each pass
    their own ``preferred_shard`` and the grid picker places them in
    distinct pure-local positions. No fall-through to foreign tier,
    no cross-shard P2P spawning."""
    metadata = SharedMetadata(f"loc_{uuid.uuid4().hex[:8]}", max_num_slots=16384, create=True)
    try:
        sm = SlotManager(metadata=metadata, num_shards=4, slots_per_shard=4096)
        _claim_each_in_own_shard(sm)
    finally:
        metadata.close()
        metadata.unlink()


def _claim_each_in_own_shard(sm: SlotManager) -> None:
    claimed = []
    # 4 writers arrive in arbitrary order — say cuda:2, cuda:0, cuda:3, cuda:1.
    # Each passes its own preferred_shard and must land pure-local regardless
    # of arrival order.
    arrival_order = [2, 0, 3, 1]
    expected_positions = {0: 0, 1: 4096, 2: 8192, 3: 12288}

    for shard_idx in arrival_order:
        pos, count = sm.claim_slots(worker_id=shard_idx, num_slots=4096, block=False,
                                    preferred_shard=shard_idx)
        assert count == 4096 and pos == expected_positions[shard_idx], (
            f"writer with preferred_shard={shard_idx} got grid pos {pos}, "
            f"expected {expected_positions[shard_idx]} (pure-local). "
            f"Arrival order: {arrival_order}"
        )
        claimed.append((shard_idx, pos))

    # Sanity: each writer landed in its own shard.
    for shard_idx, pos in claimed:
        assert pos // 4096 == shard_idx, (
            f"writer for shard {shard_idx} ended up at position {pos} "
            f"(shard {pos // 4096}) — locality broke"
        )
