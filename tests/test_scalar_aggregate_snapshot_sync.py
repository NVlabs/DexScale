"""Regression coverage for CUDA aggregate publication/reset ordering.

Transactions must preserve throughput:
draining unrelated GPU work while holding the allocator lock stalls writers.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace, TracebackType
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedSlotBuffer, SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

T = 24
INFO_SPECS = {"adr_num_increments": {"is_scalar_aggregate": True}}
INFO_KEY = "info_adr_num_increments"


@pytest.fixture
def pool(read_path: str) -> Iterator[tuple[SharedGPUStorage, SharedSlotBuffer, SimpleNamespace]]:
    # On multi-GPU machines the ambient device differs from the payload device.
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    config = SharedStorageConfig(
        buffer_name=f"aggregate_sync_{uuid4().hex}",
        device=str(device),
        timesteps=T,
        max_num_slots=8,
        input_shape=(1,),
        output_shape=(1,),
        use_separate_process=False,
        extra_tensors=[StorageTensorSpec(INFO_KEY, (), per_timestep=True, is_scalar_aggregate=True)],
        replay_buffer=BufferConfig(
            retention="RecycleOldest",
            learner_read="copy_out" if read_path == "copy_out" else "zero_copy",
            round_slots=2,
        ),
    )
    owner = SharedGPUStorage(config, role="owner", verbose=False)
    reader = SharedSlotBuffer(owner, slots=2, block=2, info_specs=INFO_SPECS)
    writer = SimpleNamespace(
        role="writer",
        verbose=False,
        slot_manager=owner.slot_manager,
        _aggregate_shard_for_writer=lambda: 0,
        _get_shard_extra_tensor=lambda shard, name: owner.tensor_store.extra_tensors[name],
    )
    start, count = owner.slot_manager.claim_slots(worker_id=1, num_slots=2, block=False)
    assert count == 2
    owner.slot_manager.mark_complete(start, count, policy_version=1, worker_id=1)
    torch.cuda.synchronize(device)
    try:
        yield owner, reader, writer
    finally:
        torch.cuda.synchronize(device)
        reader.close()
        owner.close()
        owner.unlink()


@contextmanager
def _snapshot(reader: SharedSlotBuffer, read_path: str) -> Iterator[tuple[torch.Tensor, int]]:
    if read_path == "draw_report":
        report = reader.draw_report()
        yield report.info[INFO_KEY], report.contributions
    elif read_path in ("zero_copy", "copy_out"):
        with reader.acquire_horizons(timeout=1) as batch:
            yield batch[INFO_KEY], batch["num_scalar_contributions"]
    else:
        raise AssertionError(read_path)


def _delay() -> torch.cuda.Event:
    torch.cuda._sleep(200_000_000)
    pending = torch.cuda.Event()
    pending.record()
    assert not pending.query(), "the delay must still be pending to exercise cross-stream ordering"
    return pending


@pytest.mark.parametrize("read_path", ["draw_report", "zero_copy", "copy_out"])
def test_writer_add_finishes_before_its_contribution_is_visible(
    pool: tuple[SharedGPUStorage, SharedSlotBuffer, SimpleNamespace], read_path: str
) -> None:
    owner, reader, writer = pool
    writer_stream = torch.cuda.Stream(device=owner.device)
    reader_stream = torch.cuda.Stream(device=owner.device)
    values = torch.full((T,), 50.0, device=owner.device)
    torch.cuda.synchronize(owner.device)

    # Eight horizons have landed; the ninth add waits behind unrelated work.
    with torch.cuda.stream(writer_stream):
        for _ in range(8):
            SharedGPUStorage.commit_scalar_aggregates(writer, {INFO_KEY: values})
    writer_stream.synchronize()
    with torch.cuda.stream(writer_stream):
        _delay()
        with torch.cuda.device(0):
            SharedGPUStorage.commit_scalar_aggregates(writer, {INFO_KEY: values})

    with torch.cuda.stream(reader_stream):
        with _snapshot(reader, read_path) as (total, count):
            first = (float(total.mean().item()), count)

    writer_stream.synchronize()
    with torch.cuda.stream(writer_stream):
        for _ in range(7):
            SharedGPUStorage.commit_scalar_aggregates(writer, {INFO_KEY: values})
    writer_stream.synchronize()
    with torch.cuda.stream(reader_stream):
        with _snapshot(reader, read_path) as (total, count):
            second = (float(total.mean().item()), count)

    assert (first[1], second[1]) == (9, 7)
    observed = (first[0] / first[1], second[0] / second[1])
    assert observed == (50.0, 50.0), f"mismatched windows produce adjacent ADR values {observed}"


@pytest.mark.parametrize("read_path", ["draw_report", "zero_copy", "copy_out"])
def test_snapshot_finishes_before_unlocking_for_the_next_writer(
    pool: tuple[SharedGPUStorage, SharedSlotBuffer, SimpleNamespace],
    read_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, reader, writer = pool
    writer_stream = torch.cuda.Stream(device=owner.device)
    reader_stream = torch.cuda.Stream(device=owner.device)
    values = torch.full((T,), 50.0, device=owner.device)
    torch.cuda.synchronize(owner.device)
    with torch.cuda.stream(writer_stream):
        SharedGPUStorage.commit_scalar_aggregates(writer, {INFO_KEY: values})
    writer_stream.synchronize()

    # Give the next writer the lock immediately after the snapshot releases it.
    # Doing this at unlock also covers copy_out, whose later copy fence is too late.
    metadata = owner.slot_manager.metadata
    reset = metadata.reset_shard_contributions
    release = metadata.release_lock
    exit_metadata = SharedMetadata.__exit__
    reset_pending = False
    next_writer_committed = False

    def observe_reset(shard: int) -> None:
        nonlocal reset_pending
        reset(shard)
        reset_pending = not next_writer_committed

    def commit_after_release() -> None:
        nonlocal reset_pending, next_writer_committed
        if reset_pending:
            reset_pending = False
            next_writer_committed = True
            with torch.cuda.stream(writer_stream):
                SharedGPUStorage.commit_scalar_aggregates(writer, {INFO_KEY: values})
            writer_stream.synchronize()

    def release_then_commit() -> None:
        release()
        commit_after_release()

    def exit_then_commit(
        self: SharedMetadata,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        result = exit_metadata(self, exc_type, exc_value, traceback)
        if self is metadata:
            commit_after_release()
        return result

    monkeypatch.setattr(metadata, "reset_shard_contributions", observe_reset)
    monkeypatch.setattr(metadata, "release_lock", release_then_commit)
    monkeypatch.setattr(SharedMetadata, "__exit__", exit_then_commit)
    with torch.cuda.stream(reader_stream):
        _delay()
        with torch.cuda.device(0):
            with _snapshot(reader, read_path) as (total, count):
                first = (float(total.mean().item()), count)
        with _snapshot(reader, read_path) as (total, count):
            second = (float(total.mean().item()), count)

    assert next_writer_committed
    assert (first, second) == ((50.0, 1), (50.0, 1))
