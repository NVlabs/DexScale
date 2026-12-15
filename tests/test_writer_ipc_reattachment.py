"""A persistent rollout process can replace its IPC client while storage lives."""

import multiprocessing as mp
from multiprocessing.connection import Connection
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from tests._raw_gather import gather_windows

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _replace_writer_clients(name: str, pipe: Connection) -> None:
    torch.cuda.set_device(0)
    try:
        for width in (2, 4, 8):
            writer = SharedGPUStorage(SharedGPUStorage.load_config(name), role="writer", verbose=False)
            try:
                start, count = writer.claim_slots(7, width)
                for row in range(2):
                    writer.write_timestep(
                        start, count, row, observations=torch.full((count, 1), float(width + row), device="cuda:0")
                    )
                assert writer.mark_complete(start, count)
                slots = torch.arange(start, start + count)
                incarnation, _ = writer.slot_manager.logical.stream_identity(slots)
                pending, pending_count = writer.claim_slots(7, width)
                with writer.metadata:
                    claim = (
                        int(writer.metadata.slot_claim_seq[pending]),
                        int(writer.metadata.slot_claim_generation[pending]),
                    )
                pipe.send((start, count, int(incarnation[0]), pending, pending_count))
                assert pipe.recv() == "detach"
                writer.flush_pending_copies()
                writer.synchronize_writes(pending, pending_count)
                assert writer.abandon_slots(pending, pending_count, expected_claim=claim) == pending_count
            finally:
                writer.close()
            pipe.send("detached")
            assert pipe.recv() == "reattach"
    finally:
        pipe.close()


def test_fresh_writer_clients_preserve_owner_storage_and_break_trajectory_links() -> None:
    previous = torch.cuda.current_device()
    torch.cuda.set_device(0)
    gpu = SharedGPUStorage(
        SharedStorageConfig(
            buffer_name=f"writer_reattach_{uuid4().hex}",
            device="cuda:0",
            timesteps=2,
            max_num_slots=64,
            input_shape=(1,),
            output_shape=(1,),
            logical_block_slots=2,
            use_separate_process=False,
            replay_buffer=BufferConfig(
                window_mode="logical", retention="RecycleOldest", learner_read="copy_out", round_slots=2
            ),
        ),
        verbose=False,
    )
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_replace_writer_clients, args=(gpu.config.buffer_name, child))
    process.start()
    reader = SharedSlotBuffer(gpu, slots=2)
    child.close()
    incarnations: set[int] = set()
    published: list[tuple[int, int, int]] = []
    try:
        for width in (2, 4, 8):
            assert parent.poll(30), "writer did not attach and publish"
            start, count, incarnation, pending, pending_count = parent.recv()
            assert count == width and incarnation not in incarnations
            incarnations.add(incarnation)
            published.append((start, count, width))
            assert gpu.metadata.get_active_writer_connections() == 1
            # Hold a learner lease while that writer detaches. Neither its
            # published payload nor another reader's lease belongs to close().
            with reader.recent_rows(2) as (rows, anchors):
                parent.send("detach")
                assert parent.poll(30), "writer did not detach"
                assert parent.recv() == "detached"
                assert gpu.metadata.get_active_writer_connections() == 0
                assert (gpu.metadata.slot_status[pending : pending + pending_count] == Status.EMPTY).all()
                assert (gpu.metadata.slot_lease_count[anchors] == 1).all()
                copied = gather_windows(gpu, anchors, rows, ["observations"])["observations"]
                expected = torch.tensor([width, width + 1], device=gpu.device).float()[None, :, None].expand_as(copied)
                torch.testing.assert_close(copied, expected)
            for retained_start, retained_count, value in published:
                assert (
                    gpu.metadata.slot_status[retained_start : retained_start + retained_count] == Status.COMPLETE
                ).all()
                payload = gpu.tensor_store.get_core_tensor("observations")[
                    :, retained_start : retained_start + retained_count
                ]
                expected = torch.tensor([value, value + 1], device=gpu.device).float()[:, None, None].expand_as(payload)
                torch.testing.assert_close(payload, expected)
            # Each attachment has only one published fragment. The adjacent
            # physical storage of another incarnation cannot supply its future.
            assert gpu.slot_manager.draw_logical_windows(8, 3, 1, None, np.random.default_rng(0)) is None
            assert not gpu.metadata.slot_lease_count.any()
            parent.send("reattach")
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)
        parent.close()
        reader.close()
        gpu.close()
        gpu.unlink()
        torch.cuda.set_device(previous)
