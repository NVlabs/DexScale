"""``claim_locality`` — where a writer colocated with a learner shard claims while
its own shard is full. ``require`` (default) keeps a claim that fits one shard on
the pure-local tier and waits; ``prefer`` falls through to the first free grid
position. Spanning claims and writers with no colocated shard keep the full order
under both. CPU shared memory only, as the slot-manager tests do.
"""
from __future__ import annotations

import json
import threading
import time
import uuid

import numpy as np
import pytest

from dex_scale.cluster.config import NodeConfig
from dex_scale.replay_buffers.config import BufferConfig, SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer]

SHARD = 4096
LOCAL, REMOTE = 0, 1          # a colocated writer of shard 0; shard 1 is the remote one


@pytest.fixture
def md():
    md = SharedMetadata(f"locality_{uuid.uuid4().hex[:8]}", max_num_slots=4 * SHARD, create=True)
    try:
        yield md
    finally:
        md.close()
        md.unlink()


def _manager(md: SharedMetadata, claim_locality: str, *, num_shards: int = 2) -> SlotManager:
    return SlotManager(md, num_shards=num_shards, slots_per_shard=md.max_num_slots // num_shards, timesteps=1,
                       replay_buffer=BufferConfig(claim_locality=claim_locality))


def _fill_and_lease(sm: SlotManager, start: int, count: int) -> np.ndarray:
    """A completed range under a learner's lease — the shard is full and being read."""
    got, n, _, _ = sm.claim_range(worker_id=1, num_slots=count, block=False, preferred_shard=start // sm.slots_per_shard)
    assert (got, n) == (start, count)
    assert sm.mark_complete(start, count, worker_id=1)
    slots = np.arange(start, start + count)
    with sm.metadata:
        sm.table.acquire(slots)
    return slots


def _claim(sm: SlotManager, worker_id: int, num_slots: int, preferred_shard: int | None, **kw) -> int | None:
    start, count, _, _ = sm.claim_range(worker_id, num_slots, preferred_shard=preferred_shard, **kw)
    return start if count else None


# (a) require + colocated + fits: only the local shard counts ---------------------------------------

def test_require_waits_for_the_local_shard_instead_of_falling_through(md):
    sm = _manager(md, "require")
    held = _fill_and_lease(sm, LOCAL * sm.slots_per_shard, sm.slots_per_shard)
    assert _claim(sm, 2, sm.slots_per_shard, LOCAL, block=False) is None, "the remote shard is free but foreign"

    freed_at = []

    def free_later() -> None:
        time.sleep(0.3)
        sm.consume_batch(held)          # the learner's read ends; FreeAfterUse returns the range
        freed_at.append(time.perf_counter())

    threading.Thread(target=free_later, daemon=True).start()
    t0 = time.perf_counter()
    start = _claim(sm, 2, sm.slots_per_shard, LOCAL, block=True, timeout=5.0)
    assert start == LOCAL * sm.slots_per_shard
    assert freed_at and time.perf_counter() >= freed_at[0] - 1e-3 and time.perf_counter() - t0 >= 0.3


# (b) prefer in the same situation falls through at once -------------------------------------------

def test_prefer_falls_through_to_the_remote_shard(md):
    sm = _manager(md, "prefer")
    _fill_and_lease(sm, LOCAL * sm.slots_per_shard, sm.slots_per_shard)
    assert _claim(sm, 2, sm.slots_per_shard, LOCAL, block=False) == REMOTE * sm.slots_per_shard


# (c) require keeps the full order for spanning claims and unplaced writers ------------------------

def test_require_spanning_claim_falls_through_like_prefer(md):
    sm = _manager(md, "require", num_shards=4)       # 4 × 4096; an 8192-slot claim spans two shards
    span = 2 * sm.slots_per_shard
    _fill_and_lease(sm, 0, span)                     # position 0 (shards 0-1) is taken
    assert _claim(sm, 2, span, preferred_shard=0, block=False) == span        # shards 2-3, foreign tier


def test_require_without_a_colocated_shard_falls_through_like_prefer(md):
    sm = _manager(md, "require")
    _fill_and_lease(sm, LOCAL * sm.slots_per_shard, sm.slots_per_shard)
    assert _claim(sm, 2, sm.slots_per_shard, preferred_shard=None, block=False) == REMOTE * sm.slots_per_shard


# (d) NodeConfig validation and default ---------------------------------------------------------------

def _node(**replay_buffer):
    return NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"], envs_per_rollout=64,
                   replay_buffer={"capacity_slots": 128, **replay_buffer})


def test_per_node_defaults_to_require_and_rejects_unknown_values():
    assert BufferConfig.from_dict(_node().buffer_args).claim_locality == "require"
    assert BufferConfig().claim_locality == "require"
    assert _node(claim_locality="prefer").buffer_args["claim_locality"] == "prefer"
    with pytest.raises(ValueError, match="claim_locality"):
        _node(claim_locality="sometimes")


# (e) the knob reaches a writer's SlotManager through the published storage config ----------------

def test_claim_locality_reaches_the_writer_through_the_published_config(md):
    published = SharedStorageConfig(timesteps=1, max_num_slots=md.max_num_slots, num_shards=2,
                                    replay_buffer=BufferConfig(claim_locality="prefer")).to_dict()
    attached = SharedStorageConfig.from_dict(json.loads(json.dumps(published)))   # the writer's load_config path
    assert attached.replay_buffer.claim_locality == "prefer"
    sm = SlotManager(md, num_shards=attached.num_shards, slots_per_shard=md.max_num_slots // attached.num_shards,
                     timesteps=1, replay_buffer=attached.replay_buffer)
    _fill_and_lease(sm, LOCAL * sm.slots_per_shard, sm.slots_per_shard)
    assert _claim(sm, 2, sm.slots_per_shard, LOCAL, block=False) == REMOTE * sm.slots_per_shard
