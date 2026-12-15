"""Real process joins, death and reattachment over the production logical metadata."""

import multiprocessing as mp
from multiprocessing.connection import Connection
from uuid import uuid4

import pytest
import torch
from dex_rl.buffers.slot_table import Status
from numpy.random import default_rng

from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.config import BufferConfig

_CHILD_WAIT_S = 60  # pods spawn children 3-5x slower than a dev box (cold torch import, CUDA init); 15 s flaked CI

pytestmark = pytest.mark.replay_buffer
CAPACITY = 256
BLOCK = 2


def _writer(name: str, worker: int, blocks: int, pipe: Connection) -> None:
    torch.set_num_threads(1)
    metadata = SharedMetadata(name, CAPACITY, create=False, window_mode="logical")
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    host = SlotManager(metadata, replay_buffer=config, timesteps=1)
    try:
        while True:
            action, rounds = pipe.recv()
            if action == "stop":
                return
            assert action in {"publish", "reserve"}
            for _ in range(rounds):
                start, count = host.claim_slots(worker, blocks * BLOCK, timeout=5)
                assert count == blocks * BLOCK
                if action == "publish":
                    assert host.mark_complete(start, count, worker_id=worker)
            incarnation, _ = host.logical.stream_identity(torch.arange(start, start + count))
            pipe.send((start, count, int(incarnation[0])))
    finally:
        pipe.close()
        metadata.close()


@pytest.mark.parametrize("restart_blocks", [1, 2, 4])
def test_join_crash_and_restart_preserve_surviving_streams(restart_blocks: int) -> None:
    metadata = SharedMetadata(
        f"logical_churn_{uuid4().hex}", CAPACITY, window_mode="logical", logical_block_slots=BLOCK
    )
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    learner = SlotManager(metadata, replay_buffer=config, timesteps=1)
    context = mp.get_context("spawn")
    processes: list[mp.Process] = []
    connections: list[Connection] = []

    def join(worker: int, blocks: int) -> tuple[mp.Process, Connection]:
        parent, child = context.Pipe()
        process = context.Process(target=_writer, args=(metadata.buffer_name, worker, blocks, child))
        process.start()
        child.close()
        processes.append(process)
        connections.append(parent)
        return process, parent

    def command(pipe: Connection, action: str, rounds: int = 1) -> tuple[int, int, int]:
        pipe.send((action, rounds))
        assert pipe.poll(_CHILD_WAIT_S), "writer failed to answer"
        return pipe.recv()

    def draw() -> set[int]:
        plan = learner.draw_logical_windows(2048, 4, 1, None, default_rng(42))
        assert plan is not None, "surviving workers should keep replay drawable"
        columns = torch.from_numpy(plan.columns)
        incarnations, environments = learner.logical.stream_identity(columns)
        assert torch.all(incarnations == incarnations[:, :1])
        assert torch.all(environments == environments[:, :1])
        assert torch.all(learner.logical.stream_steps(columns).diff(dim=1) == 1)
        assert torch.all(torch.from_numpy(metadata.slot_status)[columns] == Status.COMPLETE)
        identities = set(incarnations[:, 0].tolist())
        learner.account_logical_draw(plan)
        learner.release_logical_draw(plan)
        assert not metadata.slot_lease_count.any()
        return identities

    try:
        old, first = join(7, 1)
        _, survivor = join(8, 2)
        _, _, original_id = command(first, "publish", 4)
        _, _, survivor_id = command(survivor, "publish", 4)
        assert draw() == {original_id, survivor_id}

        _, newcomer = join(9, 4)
        _, _, joined_id = command(newcomer, "publish")
        assert joined_id not in draw(), "a join cannot borrow another worker's context"
        command(newcomer, "publish", 3)
        assert draw() == {original_id, survivor_id, joined_id}

        start, count, _ = command(first, "reserve")
        held = learner.draw_logical_windows(2048, 4, 1, None, default_rng(7))
        assert held is not None
        old.kill()
        old.join(10)
        assert old.exitcode is not None and old.exitcode != 0
        metadata.slot_last_updated[start : start + count] = 0
        learner.detect_and_clear_stale()
        assert (metadata.slot_status[start : start + count] == Status.EMPTY).all()
        assert (metadata.slot_lease_count[held.leased_slots] > 0).all()
        learner.account_logical_draw(held)
        learner.release_logical_draw(held)
        command(survivor, "publish", 4)
        assert survivor_id in draw()

        _, restarted = join(7, restart_blocks)
        _, _, restarted_id = command(restarted, "publish")
        assert restarted_id != original_id
        assert restarted_id not in draw(), "restart must collect its own future context"
        command(restarted, "publish", 3)
        assert restarted_id in draw()
        # Recycle physical addresses repeatedly while the existing learner cache stays attached.
        for _ in range(20):
            command(restarted, "publish")
            command(survivor, "publish")
            command(newcomer, "publish")
            assert {restarted_id, survivor_id, joined_id}.issubset(draw())
        assert original_id not in draw(), "evicted fragments must leave the logical index"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(10)
        for pipe in connections:
            pipe.close()
        metadata.close()
        metadata.unlink()
