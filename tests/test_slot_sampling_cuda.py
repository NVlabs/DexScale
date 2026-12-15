"""Replay indices and payloads stay on the learner GPU without upload waits."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
import torch
from dex_rl.buffers.sampling import UniformWindows
from torch.profiler import ProfilerActivity, profile, record_function

from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage, StorageTensorSpec
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires second GPU"),
]


@pytest.fixture(params=["default", "trailing", "logical"])
def replay(request: pytest.FixtureRequest) -> Iterator[tuple[SharedGPUStorage, SharedSlotBuffer]]:
    previous_device = torch.cuda.current_device()
    torch.cuda.set_device(1)
    mode = request.param
    cfg = SharedStorageConfig(
        buffer_name=f"sampling_cuda_{uuid4().hex}",
        device="cuda:1",
        timesteps=4,
        max_num_slots=32,
        input_shape=(2,),
        output_shape=(1,),
        use_separate_process=False,
        logical_block_slots=4 if mode == "logical" else None,
        extra_tensors=[StorageTensorSpec("terminated", (), dtype="bool"), StorageTensorSpec("truncated", (), dtype="bool")],
        trailing_steps={"observations": 3, "rewards": 2, "terminated": 2, "truncated": 2} if mode == "trailing" else {},
        replay_buffer=BufferConfig(
            window_mode=mode, retention="RecycleOldest", learner_read="copy_out", min_complete_slots=4, round_slots=4
        ),
    )
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=4, block=4, info_specs={})
    assert backing.batch_slots == 4  # the Buffer contract a slot-granular consumer reads at the bind
    backing.check_composition(UniformWindows(), "window", min_draw_span=4)
    try:
        for key in ("observations", "actions", "rewards"):
            gpu.tensor_store.get_core_tensor(key).fill_(1)
        for _ in range(8):
            start, count = gpu.slot_manager.claim_slots(7, 4, block=False)
            assert count == 4
            assert gpu.slot_manager.mark_complete(start, count, worker_id=7)
        torch.cuda.synchronize(1)
        yield gpu, backing
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()
        torch.cuda.set_device(previous_device)


def assert_no_cuda_wait(trace: profile, scope: str) -> None:
    waits = []
    for event in trace.events():
        if "Synchronize" not in event.name and "DtoH" not in event.name:
            continue
        parent = event.cpu_parent
        while parent is not None:
            if parent.name == scope:
                waits.append(event.name)
                break
            parent = parent.cpu_parent
    assert not waits, waits


def test_backing_draw_and_gather_do_not_wait_for_upload(
    replay: tuple[SharedGPUStorage, SharedSlotBuffer],
) -> None:
    gpu, backing = replay
    offsets = torch.arange(3, device=gpu.device)
    for traced in (False, True):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            with record_function("draw_and_gather"):
                starts, slots = backing.draw_anchors(UniformWindows(), 128, span=4)
                batch = backing.gather(starts[:, None] + offsets, slots, ["obs", "reward"])
                batch.update(backing.gather(starts, slots, ["action"]))
        # Shared leases may only end after CUDA completes the payload copies.
        backing.end_draw()
        backing.reap_logical_draws(wait=True)
        if traced:
            assert_no_cuda_wait(trace, "draw_and_gather")
    assert starts.device == slots.device == torch.device(gpu.device)
    assert all(value.device == slots.device for value in batch.values())
    for value in batch.values():
        torch.testing.assert_close(value, torch.ones_like(value))


def test_leases_end_only_after_the_payload_stream_finishes(
    replay: tuple[SharedGPUStorage, SharedSlotBuffer],
) -> None:
    gpu, backing = replay
    if gpu.config.replay_buffer.window_mode == "logical":
        pytest.skip("logical completion retains leases until its event is reaped")
    stream = torch.cuda.Stream(device=gpu.device)
    copied = torch.cuda.Event()
    try:
        with torch.cuda.stream(stream):
            starts, slots = backing.draw_anchors(UniformWindows(), 128, span=4)
            torch.cuda._sleep(20_000_000)
            backing.gather(starts, slots, ["obs"])
            copied.record(stream)
            # The process's current device need not own the buffer's payload.
            torch.cuda.set_device(0)
            backing.end_draw()
            assert copied.query(), "source lease ended before its GPU gather completed"
    finally:
        stream.synchronize()
        torch.cuda.set_device(1)
