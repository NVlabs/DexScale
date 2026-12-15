"""Concurrent IPC writers preserve separate task totals on multiple logical shards."""
import gc
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import torch.multiprocessing as mp

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.gpu, pytest.mark.replay_buffer,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
_SPEC = {f"task_{task}/{field}": {"is_scalar_aggregate": True}
         for task in range(2) for field in ("sum", "count")}


def _writer(rank: int, name: str, targets: list[dict[str, torch.Tensor]], rounds: int) -> None:
    torch.set_num_threads(1)
    md = SharedMetadata(name, max_num_slots=8, create=False)
    shard = (rank // 2) % len(targets)
    task = rank % 2
    writer = SimpleNamespace(
        role="writer", verbose=False, slot_manager=SimpleNamespace(metadata=md),
        _aggregate_shard_for_writer=lambda: shard,
        _get_shard_extra_tensor=lambda index, key: targets[index][key],
    )
    device = targets[shard][f"info_task_{task}/sum"].device
    values = {f"info_task_{task}/sum": torch.full((24,), 4.0 if task == 0 else 80.0, device=device),
              f"info_task_{task}/count": torch.ones(24, device=device)}
    try:
        for _ in range(rounds):
            SharedGPUStorage.commit_scalar_aggregates(writer, values)
    finally:
        # Release imported IPC tensors before the spawned process exits.
        values.clear()
        targets.clear()
        gc.collect()
        md.close()


@pytest.mark.parametrize("shards,writers", [(1, 2), (2, 4)])
def test_concurrent_writers_and_snapshots(shards: int, writers: int) -> None:
    # Logical shards share the isolated test GPU; this verifies IPC concurrency,
    # not cross-device PCIe transport or multi-host CUDA IPC (which is unsupported).
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    name = f"aggregate_process_{uuid4().hex}"
    md = SharedMetadata(name, max_num_slots=8)
    slot_manager = SlotManager(md, timesteps=24)
    targets = [{f"info_{key}": torch.zeros(24, device=device) for key in _SPEC} for _ in range(shards)]
    readers = []
    for shard in range(shards):
        reader = SharedGPUStorage.__new__(SharedGPUStorage)
        reader.role, reader.device, reader.shard_index = "owner", device, shard
        reader.slot_manager = slot_manager
        reader.tensor_store = SimpleNamespace(extra_tensors=targets[shard])
        readers.append(reader)
    torch.cuda.synchronize(device)
    rounds = 100
    context = mp.spawn(_writer, args=(name, targets, rounds), nprocs=writers, join=False)
    total = 0
    task_totals = [0, 0]

    def snapshot() -> None:
        nonlocal total
        for reader in readers:
            report = reader.take_draw_snapshot(_SPEC)
            counts = [int(report["info"][f"info_task_{task}/count"][0].item()) for task in range(2)]
            assert sum(counts) == report["contributions"]
            for task, value in enumerate((4, 80)):
                assert torch.all(report["info"][f"info_task_{task}/sum"] == value * counts[task]).item()
                task_totals[task] += counts[task]
            total += report["contributions"]

    try:
        deadline = time.monotonic() + 60
        while not context.join(timeout=0):
            assert time.monotonic() < deadline, "aggregate writers stalled"
            snapshot()
            time.sleep(0.001)
        snapshot()
        assert total == writers * rounds
        assert task_totals == [writers // 2 * rounds] * 2
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        md.close()
        md.unlink()
