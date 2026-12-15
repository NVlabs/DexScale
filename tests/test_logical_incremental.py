"""A learner's incremental cache follows other processes' metadata mutations."""

import multiprocessing as mp
from multiprocessing.connection import Connection
from uuid import uuid4

import numpy as np
import pytest
import torch

from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.config import BufferConfig

_CHILD_WAIT_S = 60  # pods spawn children 3-5x slower than a dev box (cold torch import, CUDA init); 15 s flaked CI

pytestmark = pytest.mark.replay_buffer


def test_logical_metadata_rejects_the_previous_layout() -> None:
    metadata = SharedMetadata(f"logical_schema_{uuid4().hex}", 32, window_mode="logical", logical_block_slots=2)
    try:
        metadata.metadata[metadata._WINDOW_MODE_SLOT] = 3
        with pytest.raises(ValueError, match="metadata layout differs"):
            SharedMetadata(metadata.buffer_name, 32, create=False, window_mode="logical")
    finally:
        metadata.close()
        metadata.unlink()


def test_attached_readers_follow_publication_leases_and_clear() -> None:
    name = f"logical_incremental_{uuid4().hex}"
    owner = SharedMetadata(name, 64, window_mode="logical", logical_block_slots=2)
    attached = SharedMetadata(name, 64, create=False, window_mode="logical")
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    learner = SlotManager(owner, replay_buffer=config, timesteps=1)
    writer = SlotManager(attached, replay_buffer=config, timesteps=1)
    rng = np.random.default_rng(3)
    try:
        for _ in range(3):
            start, count = writer.claim_slots(7, 2, block=False)
            assert writer.mark_complete(start, count, worker_id=7)
        assert not learner.logical.ready(4)
        start, count = writer.claim_slots(7, 2, block=False)
        assert writer.mark_complete(start, count, worker_id=7)
        assert learner.logical.ready(4)

        plan = learner.draw_logical_windows(1024, 4, 1, None, rng)
        assert plan is not None
        assert writer.draw_logical_windows(16, 4, 1, None, rng) is None
        learner.account_logical_draw(plan)
        learner.release_logical_draw(plan)
        other = writer.draw_logical_windows(16, 4, 1, None, rng)
        assert other is not None
        writer.account_logical_draw(other)
        writer.release_logical_draw(other)

        learner.clear()
        assert not writer.logical.ready(4)
        for _ in range(4):
            start, count = writer.claim_slots(7, 2, block=False)
            assert writer.mark_complete(start, count, worker_id=7)
        assert learner.logical.ready(4)
        plan = learner.draw_logical_windows(16, 4, 1, None, rng)
        assert plan is not None
        generations = torch.from_numpy(owner.slot_claim_generation)
        assert torch.all(generations[torch.from_numpy(plan.columns)] == owner.get_generation())
        learner.account_logical_draw(plan)
        learner.release_logical_draw(plan)
    finally:
        attached.close()
        owner.close()
        owner.unlink()


def test_reader_catches_up_after_the_bounded_log_wraps() -> None:
    metadata = SharedMetadata(f"logical_wrap_{uuid4().hex}", 32, window_mode="logical", logical_block_slots=2)
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    reader = SlotManager(metadata, replay_buffer=config, timesteps=1)
    writer = SlotManager(metadata, replay_buffer=config, timesteps=1)
    try:
        assert not reader.logical.ready(2)
        for _ in range(2200):
            start, count = writer.claim_slots(7, 2, block=False)
            assert count == 2
            assert writer.mark_complete(start, count, worker_id=7)
        assert reader.logical.ready(4)
        plan = reader.draw_logical_windows(256, 4, 1, None, np.random.default_rng(5))
        assert plan is not None
        steps = reader.logical.stream_steps(torch.from_numpy(plan.columns))
        assert torch.all(steps.diff(dim=1) == 1)
        reader.account_logical_draw(plan)
        reader.release_logical_draw(plan)
    finally:
        metadata.close()
        metadata.unlink()


def _publish_in_process(name: str, connection: Connection, worker_id: int = 7, blocks: int = 1) -> None:
    metadata = SharedMetadata(name, 32, create=False, window_mode="logical")
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    writer = SlotManager(metadata, replay_buffer=config, timesteps=1)
    try:
        while rounds := connection.recv():
            for _ in range(rounds):
                start, count = writer.claim_slots(worker_id, blocks * 2, timeout=5)
                assert count == blocks * 2
                assert writer.mark_complete(start, count, worker_id=worker_id)
            connection.send(True)
    finally:
        connection.close()
        metadata.close()


def test_spawned_writer_updates_an_existing_reader_cache() -> None:
    metadata = SharedMetadata(f"logical_process_{uuid4().hex}", 32, window_mode="logical", logical_block_slots=2)
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    reader = SlotManager(metadata, replay_buffer=config, timesteps=1)
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    writer = context.Process(target=_publish_in_process, args=(metadata.buffer_name, child))
    writer.start()
    child.close()
    try:
        assert not reader.logical.ready(4)
        for round_index in range(5):
            parent.send(4)
            assert parent.poll(_CHILD_WAIT_S), "writer failed to publish"
            assert parent.recv()
            assert reader.logical.ready(4)
            plan = reader.draw_logical_windows(2048, 4, 1, None, np.random.default_rng(round_index))
            assert plan is not None
            steps = reader.logical.stream_steps(torch.from_numpy(plan.columns))
            assert torch.all(steps.diff(dim=1) == 1)
            end = (round_index + 1) * 4
            expected = torch.arange(max(0, end - 16), end - 3)
            torch.testing.assert_close(steps[:, 0].unique(), expected)
            reader.account_logical_draw(plan)
            reader.release_logical_draw(plan)
        parent.send(0)
        writer.join(15)
        assert writer.exitcode == 0
    finally:
        if writer.is_alive():
            writer.terminate()
            writer.join(5)
        parent.close()
        metadata.close()
        metadata.unlink()


def test_attached_processes_publish_different_numbers_of_blocks() -> None:
    metadata = SharedMetadata(f"logical_sizes_{uuid4().hex}", 32,
                              window_mode="logical", logical_block_slots=2)
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    reader = SlotManager(metadata, replay_buffer=config, timesteps=1)
    context = mp.get_context("spawn")
    processes, connections = [], []
    try:
        for worker, blocks in ((7, 1), (8, 2), (9, 4)):
            parent, child = context.Pipe()
            process = context.Process(target=_publish_in_process,
                                      args=(metadata.buffer_name, child, worker, blocks))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        # Read after each mixed-width publication round, including physical wrap.
        for _ in range(8):
            for connection in connections:
                connection.send(1)
            for connection in connections:
                assert connection.poll(_CHILD_WAIT_S)
                assert connection.recv()
            plan = reader.draw_logical_windows(256, 2, 1, None, np.random.default_rng(4))
            if plan is None:
                continue
            columns = torch.from_numpy(plan.columns)
            workers = torch.from_numpy(metadata.slot_worker_ids)[columns]
            assert torch.all(workers == workers[:, :1])
            assert torch.all(reader.logical.stream_steps(columns).diff(dim=1) == 1)
            # Within every allocation block, environment offsets survive across time.
            assert torch.all(columns % 2 == columns[:, :1] % 2)
            reader.account_logical_draw(plan)
            reader.release_logical_draw(plan)
        assert plan is not None
        for connection in connections:
            connection.send(0)
        for process in processes:
            process.join(15)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
        for connection in connections:
            connection.close()
        metadata.close()
        metadata.unlink()
