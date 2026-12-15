"""Fresh reads lease nominal rows and respect the payload device's stream."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from tests._raw_gather import gather_windows

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.fixture(params=["default", "trailing", "logical"])
def replay(request: pytest.FixtureRequest) -> Iterator[SharedGPUStorage]:
    previous = torch.cuda.current_device()
    device = min(1, torch.cuda.device_count() - 1)
    torch.cuda.set_device(device)
    mode = request.param
    config = SharedStorageConfig(
        buffer_name=f"recent_rows_{uuid4().hex}",
        device=f"cuda:{device}",
        timesteps=2,
        max_num_slots=32,
        input_shape=(1,),
        output_shape=(1,),
        use_separate_process=False,
        logical_block_slots=2 if mode == "logical" else None,
        trailing_steps={"observations": 3} if mode == "trailing" else {},
        replay_buffer=BufferConfig(
            window_mode=mode, retention="RecycleOldest", learner_read="copy_out", round_slots=4
        ),
    )
    gpu = SharedGPUStorage(config, role="owner", verbose=False)
    try:
        payload = gpu.tensor_store.get_core_tensor("observations")
        payload.fill_(10000)
        # Fourteen complete slots deliberately do not tile the normalizer's
        # four-slot reporting unit; writers independently claim 1/2/4 blocks.
        for worker, width in enumerate((4, 2, 8)):
            start, count = gpu.claim_slots(worker, width, block=False)
            assert count == width
            for row in range(2):
                payload[row, start : start + count, 0] = (
                    torch.arange(start, start + count, device=gpu.device) * 10 + row
                )
            assert gpu.mark_complete(start, count)
        torch.cuda.synchronize(gpu.device)
        yield gpu
    finally:
        gpu.close()
        gpu.unlink()
        torch.cuda.set_device(previous)


def test_recent_selects_exact_count_across_worker_widths_and_excludes_tails(replay: SharedGPUStorage) -> None:
    reader = SharedSlotBuffer(replay, slots=4)
    table = replay.slot_manager.table
    complete = np.flatnonzero(table.status == Status.COMPLETE)
    expected = complete[np.argsort(table.claim_seq[complete], kind="stable")][-8:]
    before = (table.counters.trained, table.times_trained.copy(), table.transitions_drawn.copy())
    with reader.recent_rows(3) as (rows, anchors):
        np.testing.assert_array_equal(anchors, expected)
        assert rows.shape == (8, 2)
        assert rows.device == replay.device
        assert (table.lease[anchors] == 1).all()
        batch = gather_windows(replay, anchors, rows, ["observations"])["observations"]
        wanted = torch.as_tensor(expected, device=replay.device)[:, None] * 10
        wanted = wanted + torch.arange(2, device=replay.device)[None, :]
        torch.testing.assert_close(batch[..., 0], wanted.float())
        with pytest.raises(RuntimeError, match="leased"):
            table.claim(anchors, policy_version=2)
    assert not table.lease.any()
    assert table.counters.trained == before[0]
    np.testing.assert_array_equal(table.times_trained, before[1])
    np.testing.assert_array_equal(table.transitions_drawn, before[2])
    if replay.slot_manager.logical is not None:
        assert int(replay.metadata.logical_storage.control[2]) == 0


@pytest.mark.parametrize("fail", [False, True])
def test_recent_releases_after_payload_copy_on_success_and_error(replay: SharedGPUStorage, fail: bool) -> None:
    reader = SharedSlotBuffer(replay, slots=4)
    stream = torch.cuda.Stream(device=replay.device)
    copied = torch.cuda.Event()
    try:
        with torch.cuda.stream(stream):
            try:
                with reader.recent_rows(2) as (rows, anchors):
                    torch.cuda._sleep(20_000_000)
                    gather_windows(replay, anchors, rows, ["observations"])
                    copied.record(stream)
                    torch.cuda.set_device(0)
                    if fail:
                        raise ValueError("consumer failed after gathering")
            except ValueError as error:
                assert fail and str(error) == "consumer failed after gathering"
            assert copied.query(), "source lease ended before its payload-device copy completed"
        assert not replay.slot_manager.table.lease.any()
    finally:
        stream.synchronize()
        torch.cuda.set_device(replay.device)


def test_recent_rejects_insufficient_or_invalid_requests_without_leaking_leases(replay: SharedGPUStorage) -> None:
    reader = SharedSlotBuffer(replay, slots=4)
    for count in (0, -1, 1.5, True, 100):
        with pytest.raises(ValueError):
            with reader.recent_rows(count):
                pytest.fail("invalid fresh-row request yielded storage")
        assert not replay.slot_manager.table.lease.any()


def test_concurrent_writer_waits_for_fresh_read_without_holding_allocator_lock(replay: SharedGPUStorage) -> None:
    reader = SharedSlotBuffer(replay, slots=4)
    host = replay.slot_manager
    while host.table.count(Status.COMPLETE) < 32:
        start, count = host.claim_slots(99, 2, block=False)
        assert count == 2
        assert host.mark_complete(start, count, worker_id=99)
    with ThreadPoolExecutor(max_workers=1) as writer:
        with reader.recent_rows(16) as (rows, anchors):
            future = writer.submit(host.claim_slots, 99, 2, False)
            assert future.result(timeout=5) == (0, 0)
            gather_windows(replay, anchors, rows, ["observations"])
        _, count = writer.submit(host.claim_slots, 99, 2, False).result(timeout=5)
        assert count == 2, "the writer must progress after the fresh copy releases its leases"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires second GPU")
def test_whole_horizon_copy_out_waits_on_payload_device() -> None:
    previous = torch.cuda.current_device()
    torch.cuda.set_device(1)
    gpu = SharedGPUStorage(
        SharedStorageConfig(
            buffer_name=f"copy_out_stream_{uuid4().hex}",
            device="cuda:1",
            timesteps=2,
            max_num_slots=8,
            input_shape=(1,),
            output_shape=(1,),
            use_separate_process=False,
            replay_buffer=BufferConfig(learner_read="copy_out", round_slots=4),
        ),
        verbose=False,
    )
    reader = SharedSlotBuffer(gpu, slots=4)
    stream = torch.cuda.Stream(device=gpu.device)
    copied = torch.cuda.Event()
    try:
        start, count = gpu.claim_slots(7, 4)
        assert gpu.mark_complete(start, count)
        with torch.cuda.stream(stream):
            torch.cuda._sleep(20_000_000)
            gpu.tensor_store.get_core_tensor("observations")[:, start : start + count].fill_(1)
            copied.record(stream)
            torch.cuda.set_device(0)
            with reader.acquire_horizons(timeout=5) as result:
                assert copied.query(), "copy-out consumed source slots before the payload stream completed"
                assert not gpu.slot_manager.table.lease.any()
                torch.testing.assert_close(result["observations"], torch.ones_like(result["observations"]))
        assert not gpu.slot_manager.table.lease.any()
    finally:
        stream.synchronize()
        reader.close()
        gpu.close()
        gpu.unlink()
        torch.cuda.set_device(previous)
