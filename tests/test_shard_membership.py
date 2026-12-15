"""Elastic learners are shards of one node allocation, on the fixed cohort's claim path.

The grid is sized for ``SharedMetadata._MAX_SHARDS``; a shard exists only while
its owner holds its present bit. ``SlotManager`` never hands out a position in an
unregistered or draining shard, and rebuilds its locality order when the
membership epoch changes. CPU shared memory only, like the slot-manager tests.
"""
from __future__ import annotations

import uuid

import pytest

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer]

GRID, SHARD, CLAIM = 4, 64, 16


@pytest.fixture
def md():
    md = SharedMetadata(f"members_{uuid.uuid4().hex[:8]}", max_num_slots=GRID * SHARD, create=True)
    try:
        yield md
    finally:
        md.close()
        md.unlink()


def _manager(md: SharedMetadata, locality: str = "require") -> SlotManager:
    return SlotManager(md, num_shards=GRID, slots_per_shard=SHARD, timesteps=1,
                       replay_buffer=BufferConfig(claim_locality=locality))


def _register(md: SharedMetadata, *shards: int) -> None:
    with md:
        for s in shards:
            md.register_shard(s, device_ordinal=s)


def _claim(sm: SlotManager, worker: int, preferred: int | None) -> int | None:
    start, count, _, _ = sm.claim_range(worker, CLAIM, block=False, preferred_shard=preferred)
    return start // SHARD if count else None


def test_membership_words_start_empty_and_track_every_change(md):
    assert md.shard_present_mask() == 0 and md.active_shards() == [] and md.shard_epoch() == 0
    assert md.shard_device(3) == -1
    with md:
        assert md.register_shard(2, device_ordinal=5) == 1
        assert md.shard_device(2) == 5 and md.present_shards() == [2]
        with pytest.raises(ValueError, match="already registered"):
            md.register_shard(2, device_ordinal=5)
        assert md.set_shard_draining(2) == 2
        assert md.present_shards() == [2] and md.active_shards() == []
        md.change_shard_attachments(2, +1)
        assert md.shard_attachments(2) == 1
        assert md.deregister_shard(2) == 0 and md.shard_epoch() == 3
        assert md.shard_device(2) == -1
        with pytest.raises(ValueError, match="out of range"):
            md.register_shard(SharedMetadata._MAX_SHARDS, device_ordinal=0)


def test_unregistered_grid_positions_are_never_claimed(md):
    sm = _manager(md, "prefer")
    _register(md, 0)
    seen = set()
    for worker in range(SHARD // CLAIM + 2):          # more claims than shard 0 holds
        shard = _claim(sm, worker, preferred=None)
        if shard is not None:
            seen.add(shard)
    assert seen == {0}, "only the registered shard took claims; the free grid stayed untouched"


def test_a_joiner_becomes_claimable_without_rebuilding_the_manager(md):
    sm = _manager(md, "prefer")
    _register(md, 0)
    for worker in range(SHARD // CLAIM):
        assert _claim(sm, worker, preferred=None) == 0
    assert _claim(sm, 99, preferred=None) is None, "shard 0 is full"
    _register(md, 3)                                   # the joiner's owner registers its shard
    assert _claim(sm, 99, preferred=None) == 3


def test_colocated_writer_claims_only_its_own_shard_under_require(md):
    sm = _manager(md, "require")
    _register(md, 0, 1, 2)
    for worker in range(SHARD // CLAIM):
        assert _claim(sm, worker, preferred=1) == 1
    # The other shards are free but foreign: the writer waits instead of spilling.
    assert _claim(sm, 50, preferred=1) is None
    with md:
        assert int((md.slot_status[0:SHARD] != 0).sum()) == 0
        assert int((md.slot_status[2 * SHARD:3 * SHARD] != 0).sum()) == 0


def test_draining_shard_takes_no_new_claims_but_keeps_its_data(md):
    sm = _manager(md, "prefer")
    _register(md, 0, 1)
    assert _claim(sm, 1, preferred=1) == 1
    assert sm.mark_complete(SHARD, CLAIM, worker_id=1)
    with md:
        md.set_shard_draining(1)
    for worker in range(2, 2 + SHARD // CLAIM):
        assert _claim(sm, worker, preferred=1) == 0, "a preferred-but-draining shard yields to the others"
    assert _claim(sm, 77, preferred=None) is None
    with md:
        assert sm.table.count(__import__("dex_rl.buffers.slot_table", fromlist=["Status"]).Status.COMPLETE,
                              within=slice(SHARD, 2 * SHARD)) == CLAIM


def test_blocked_claim_follows_membership_through_its_wait_hook(md):
    """A writer parked in claim_range still sees a join (and may re-aim at it)."""
    sm = _manager(md, "prefer")
    _register(md, 0)
    for worker in range(SHARD // CLAIM):
        assert _claim(sm, worker, preferred=None) == 0
    calls = []

    def on_wait():
        calls.append(1)
        if len(calls) == 3:
            _register(md, 2)   # a learner joins while the writer waits
        return 2 if len(calls) >= 3 else None

    start, count, _, _ = sm.claim_range(9, CLAIM, block=True, timeout=5.0, preferred_shard=None, on_wait=on_wait)
    assert count == CLAIM and start // SHARD == 2 and len(calls) >= 3


def test_fixed_cohort_registers_every_shard_and_keeps_its_locality_order(md):
    """The fixed path is the same path: all shards present, pure-local first."""
    sm = _manager(md, "prefer")
    _register(md, 0, 1, 2, 3)
    order = sm._locality_order(CLAIM, preferred_shard=2)
    positions_per_shard = SHARD // CLAIM
    assert order[:positions_per_shard].tolist() == list(range(2 * positions_per_shard, 3 * positions_per_shard))
    assert sorted(order.tolist()) == list(range(GRID * positions_per_shard))


def _gpu_config(name: str, shard: int, create: bool):
    from dex_scale.replay_buffers.config import SharedStorageConfig

    return SharedStorageConfig(
        buffer_name=name, device="cuda:0", timesteps=2, max_num_slots=GRID * 8,
        input_shape=(3,), output_shape=(2,), shard_index=shard, num_shards=GRID,
        creates_allocation=create, replay_buffer=BufferConfig(claim_locality="require"))


def _writer_process(name: str, commands, replies) -> None:
    """CUDA IPC handles import only from another process: the writer lives here."""
    import torch

    from dex_scale.replay_buffers import SharedGPUStorage

    writer = SharedGPUStorage(_gpu_config(name, 0, False), role="writer", verbose=False)
    try:
        while True:
            command = commands.get()
            if command == "mapped":
                replies.put([i for i, t in enumerate(writer.shard_tensors) if t is not None])
            elif command == "write":
                start, count = writer.claim_slots(worker_id=1, num_slots=4)
                writer.write_timestep(start, count, 0, observations=torch.zeros(4, 3, device="cuda:0"),
                                      actions=torch.zeros(4, 2, device="cuda:0"),
                                      rewards=torch.zeros(4, device="cuda:0"),
                                      dones=torch.zeros(4, dtype=torch.bool, device="cuda:0"))
                writer.abandon_slots(start, count)
                replies.put((start // 8, sorted(writer.p2p_processes)))
            elif command == "refresh":
                replies.put(writer.refresh_membership())
            elif command == "close":
                writer.close()
                replies.put("closed")
                return
    except BaseException as error:  # pragma: no cover - surfaced by the parent
        replies.put(f"writer failed: {error!r}")
        raise


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA storage")
def test_colocated_writer_maps_its_shard_only_and_follows_joins_and_leaves():
    import multiprocessing as mp

    from dex_scale.replay_buffers import SharedGPUStorage

    name = f"members_gpu_{uuid.uuid4().hex[:8]}"
    owner0 = SharedGPUStorage(_gpu_config(name, 0, True), role="owner", verbose=False)
    context = mp.get_context("spawn")
    commands, replies = context.Queue(), context.Queue()
    writer = context.Process(target=_writer_process, args=(name, commands, replies), daemon=True)
    writer.start()

    def ask(command):
        commands.put(command)
        reply = replies.get(timeout=120)
        assert not (isinstance(reply, str) and reply.startswith("writer failed")), reply
        return reply

    try:
        assert ask("mapped") == [0], "only the registered shard is mapped; the free grid is not"
        assert ask("write") == (0, []), "a colocated write takes the direct path: no P2P copy process"

        owner1 = SharedGPUStorage(_gpu_config(name, 1, False), role="owner", verbose=False)
        try:
            assert ask("refresh") == ([1], [])
            assert owner1.metadata.shard_attachments(1) == 1
            assert owner1.retire_shard(timeout=3.0) is False, "the writer has not refreshed yet"
            assert ask("refresh") == ([], [1])
            assert owner1.metadata.shard_attachments(1) == 0
            assert ask("mapped") == [0]
        finally:
            owner1.close()
            owner1.unlink()
        assert owner0.metadata.present_shards() == [0], "retiring a shard leaves the allocation in place"
        assert ask("close") == "closed"
    finally:
        writer.join(timeout=30)
        if writer.is_alive():
            writer.kill()
        owner0.request_shutdown()
        owner0.close()
        owner0.unlink()


def test_blocked_require_claim_clears_preference_when_colocated_shard_leaves(md):
    sm = _manager(md, "require")
    _register(md, 0, 1)
    for worker in range(SHARD // CLAIM):
        assert _claim(sm, worker, preferred=0) == 0

    def on_wait():
        with md:
            md.set_shard_draining(0)
        return None

    start, count, _, _ = sm.claim_range(99, CLAIM, timeout=0.03, preferred_shard=0, on_wait=on_wait)
    assert count == CLAIM and start // SHARD == 1


def test_attach_rejects_metadata_without_membership_layout(md):
    md.metadata[md._WINDOW_MODE_SLOT] = 5
    with pytest.raises(ValueError, match="layout differs"):
        SharedMetadata(md.buffer_name, max_num_slots=GRID * SHARD, create=False)


def test_policy_detach_callback_covers_membership_changes_during_reattachment(md):
    from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

    _register(md, 0, 1, 2)
    writer = SharedGPUStorage.__new__(SharedGPUStorage)
    writer.role, writer.metadata = "writer", md
    writer.shard_tensors = [{}, {}, {}]
    writer._shard_epoch = md.shard_epoch()
    with md:
        md.deregister_shard(0)
    seen = []

    def before_detach(left):
        seen.append(left)
        if left == [0]:
            with md:
                md.deregister_shard(1)

    writer._refresh_shards_locked = lambda: ([], [0, 1])
    assert writer.refresh_membership(before_detach) == ([], [0, 1])
    assert seen == [[0], [0, 1]]
