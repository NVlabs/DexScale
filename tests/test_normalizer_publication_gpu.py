"""Tiny CUDA IPC publication reads; no simulator, optimizer or training job."""

import multiprocessing as mp
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing.connection import Connection
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from tests.test_normalizer_publication import _Probe

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _writer(name: str, pipe: Connection) -> None:
    storage = None
    try:
        config = SharedGPUStorage.load_config(name)
        torch.cuda.set_device(config.device)
        storage = SharedGPUStorage(config, role="writer", verbose=False)
        pipe.send(("attached", len(storage.shard_tensors)))
        while True:
            command, value, width = pipe.recv()
            if command == "exit":
                break
            if command == "claim":
                start, count = storage.claim_slots(7, width, block=False)
                assert count == width
                for row in range(config.timesteps + config.trailing_steps.get("observations", 0)):
                    observation = value + row if row < config.timesteps else -999
                    storage.write_timestep(
                        start,
                        count,
                        row,
                        observations=torch.full((count, 1), float(observation), device=storage.device),
                    )
                pipe.send((start, count))
            elif command == "publish":
                pipe.send(storage.mark_complete(start, count))
            else:
                raise AssertionError(f"unexpected command {command}")
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
        raise
    finally:
        if storage is not None:
            storage.flush_pending_copies()
            storage.close()
        pipe.close()


def _receive(pipe: Connection):
    assert pipe.poll(30), "test writer did not reply"
    response = pipe.recv()
    assert not isinstance(response, dict), response
    return response


@contextmanager
def _shared_replay(mode: str, shards: int) -> Iterator[tuple[list[SharedGPUStorage], Connection]]:
    previous = torch.cuda.current_device()
    primary = min(1, torch.cuda.device_count() - 1)
    config = SharedStorageConfig(
        buffer_name=f"normalizer_ipc_{uuid4().hex}",
        device=f"cuda:{primary}",
        timesteps=2,
        max_num_slots=8 * shards,
        num_shards=shards,
        input_shape=(1,),
        output_shape=(1,),
        use_separate_process=False,
        logical_block_slots=2 if mode == "logical" else None,
        trailing_steps={"observations": 3} if mode == "trailing" else {},
        replay_buffer=BufferConfig(
            window_mode=mode,
            retention="RecycleOldest",
            learner_read="copy_out",
            round_slots=4,
            min_complete_slots=1,
        ),
    )
    owners = []
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_writer, args=(config.buffer_name, child))
    try:
        for shard in range(shards):
            device = primary if shard == 0 else 0
            torch.cuda.set_device(device)
            owner = SharedGPUStorage(replace(config, shard_index=shard, device=f"cuda:{device}"), verbose=False)
            owners.append(owner)
        process.start()
        child.close()
        assert _receive(parent) == ("attached", shards)
        assert owners[0].metadata.get_active_writer_connections() == 1
        yield owners, parent
    finally:
        exitcode = None
        if process.pid is not None:
            if process.is_alive():
                try:
                    parent.send(("exit", 0, 0))
                except (BrokenPipeError, EOFError):
                    pass
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join(5)
            exitcode = process.exitcode
        parent.close()
        child.close()
        for owner in reversed(owners):
            owner.close()
            owner.unlink()
        torch.cuda.set_device(previous)
        if process.pid is not None:
            assert exitcode == 0, f"test IPC writer exited with {exitcode}"


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_ipc_publications_wait_for_payload_copy_and_retry_failed_gathers(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _shared_replay(mode, 1) as (owners, pipe):
        owner = owners[0]
        torch.cuda.set_device(owner.device)
        reader = SharedSlotBuffer(owner, slots=4)
        probe = _Probe(reader)
        pipe.send(("claim", 11, 2))
        assert _receive(pipe)[1] == 2
        probe.advance()
        assert probe.actor_values == []
        pipe.send(("publish", 0, 0))
        assert _receive(pipe) is True
        probe.advance()
        assert probe.actor_values == [11, 12] * 2

        pipe.send(("claim", 22, 2))
        assert _receive(pipe)[1] == 2
        probe.advance()
        assert probe.actor_values == [11, 12] * 2
        pipe.send(("publish", 0, 0))
        assert _receive(pipe) is True
        cursor = probe._normalizer_cursor
        copied = torch.cuda.Event()
        stream = torch.cuda.Stream(device=owner.device)
        gather = reader._gather_fields

        def fail_after_copy(rows, columns, keys):
            assert owner.slot_manager.table.lease.any()
            torch.cuda._sleep(20_000_000)
            gather(rows, columns, keys)
            copied.record(stream)
            # The fence must follow the payload stream, regardless of the
            # process's current device by the time exception cleanup starts.
            torch.cuda.set_device(0)
            raise RuntimeError("injected publication gather failure")

        try:
            with monkeypatch.context() as patch, torch.cuda.stream(stream):
                patch.setattr(reader, "_gather_fields", fail_after_copy)
                with pytest.raises(RuntimeError, match="injected publication gather failure"):
                    probe.advance()
                assert copied.query(), "the source lease ended before the payload-device copy finished"
            assert probe._normalizer_cursor == cursor
            assert not owner.slot_manager.table.lease.any()
            assert owner.slot_manager.table.counters.trained == 0
            torch.cuda.set_device(owner.device)
            probe.advance()
            expected = [11, 12] * 2 + [22, 23] * 2
            assert probe.actor_values == expected
            assert probe.critic_values == expected
            probe.advance()
            assert probe.actor_values == expected
        finally:
            stream.synchronize()
            torch.cuda.set_device(owner.device)
            reader.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs required")
@pytest.mark.parametrize("mode", ["default", "trailing"])
def test_ipc_writer_mapped_to_both_shards_advances_only_local_normalizer_data(mode: str) -> None:
    with _shared_replay(mode, 2) as (owners, pipe):
        readers = [SharedSlotBuffer(owner, slots=4) for owner in owners]
        probes = [_Probe(reader) for reader in readers]
        try:
            for shard, value in enumerate((11, 22)):
                pipe.send(("claim", value, 8))
                assert _receive(pipe) == (shard * 8, 8)
                for probe in probes:
                    probe.advance()
                assert probes[shard].actor_values == []
                pipe.send(("publish", 0, 0))
                assert _receive(pipe) is True
                for probe in probes:
                    probe.advance()
                assert probes[shard].actor_values == [value, value + 1] * 8
            assert probes[0].actor_values == [11, 12] * 8
            assert probes[1].actor_values == [22, 23] * 8
            assert probes[0].critic_values == probes[0].actor_values
            assert probes[1].critic_values == probes[1].actor_values
            assert not owners[0].slot_manager.table.lease.any()
            assert owners[0].slot_manager.table.counters.trained == 0
        finally:
            for reader in readers:
                reader.close()
