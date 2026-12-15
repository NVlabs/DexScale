"""Rollout-provided trailing fields use ordinary slot storage and publication."""

import multiprocessing as mp
import uuid

import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.replay_buffers.config import BufferConfig, SharedStorageConfig
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec
from tests._raw_gather import gather_windows

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("horizon,tail", [(1, 1), (1, 3), (4, 3)])
@pytest.mark.parametrize("p2p", [False, True])
def test_delayed_publication_and_selective_tail_payload(horizon, tail, p2p):
    torch.cuda.set_device(0)
    steps = {"observations": tail, "critic_obs": tail}
    if tail > 1:
        steps.update(rewards=tail - 1, terminated=tail - 1)
    cfg = SharedStorageConfig(
        buffer_name=f"tail_{uuid.uuid4().hex[:8]}",
        device="cuda:0",
        timesteps=horizon,
        max_num_slots=32,
        input_shape=(2,),
        output_shape=(1,),
        extra_tensors=[StorageTensorSpec("critic_obs", (3,)), StorageTensorSpec("terminated", (), dtype="bool")],
        trailing_steps=steps,
        use_separate_process=p2p,
        replay_buffer=BufferConfig(
            window_mode="trailing", retention="RecycleOldest", round_slots=2, min_complete_slots=2
        ),
    )
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    reader = SharedSlotBuffer(gpu, slots=2)
    ctx = mp.get_context("spawn")
    queue, stop = ctx.Queue(), ctx.Event()
    process = ctx.Process(target=_collect, args=(cfg, horizon, tail, p2p, queue, stop))
    process.start()
    try:
        result = queue.get(timeout=90)
        if "error" in result:
            pytest.fail(result["error"])
        first = result["first"]
        assert gpu.tensor_store.core_tensors["observations"].shape[0] == horizon + tail
        assert gpu.tensor_store.core_tensors["actions"].shape[0] == horizon
        assert gpu.tensor_store.extra_tensors["critic_obs"].shape[0] == horizon + tail
        assert (gpu.metadata.slot_status[first : first + 2] == Status.COMPLETE).all()
        for step in range(horizon + tail):
            assert (gpu.tensor_store.core_tensors["observations"][step, first : first + 2] == step).all()
            assert (gpu.tensor_store.extra_tensors["critic_obs"][step, first : first + 2] == step + 100).all()
        anchors, starts = reader.draw_window_anchors(1024, tail + 1)
        assert set(starts.tolist()) == set(range(horizon))
        data = gather_windows(
            gpu, anchors, starts[:, None] + torch.arange(tail + 1, device=gpu.device), ["observations"]
        )
        observations = data["observations"]
        torch.testing.assert_close(observations[:, -1] - observations[:, 0], torch.full_like(observations[:, 0], tail))
        reader.finish_window_draw(anchors, tail + 1)
        stop.set()
        process.join(timeout=45)
        assert process.exitcode == 0
        for start, count in result["pending"]:
            assert (gpu.metadata.slot_status[start : start + count] == Status.EMPTY).all()
    finally:
        stop.set()
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        queue.close()
        reader.close()
        gpu.close()
        gpu.unlink()


def _collect(cfg, horizon, tail, p2p, queue, stop):
    import traceback

    torch.cuda.set_device(0)
    published = SharedGPUStorage.load_config(cfg.buffer_name)
    assert published.trailing_steps == cfg.trailing_steps
    writer = SharedGPUStorage(published, role="writer", verbose=False)
    if p2p:
        writer._route_via_p2p = lambda *_: True
    first = None
    try:
        rollout = object.__new__(DexRLRollout)
        rollout.storage = writer
        rollout._pending_rollouts = []
        for r in range(6):
            start, count = writer.claim_slots(9, 2)
            if first is None:
                first = start
            for t in range(horizon):
                step = r * horizon + t
                obs = torch.full((2, 2), float(step), device="cuda:0")
                critic = torch.full((2, 3), float(step + 100), device="cuda:0")
                reward = torch.full((2,), float(step), device="cuda:0")
                done = torch.zeros(2, dtype=torch.bool, device="cuda:0")
                writer.add_pre_step(start, count, t, observations=obs, dones=done)
                writer.add_post_step(
                    start, count, t, actions=obs[:, :1], rewards=reward, critic_obs=critic, terminated=done
                )
                rollout._write_trailing_rows(
                    count, {"observations": obs, "rewards": reward, "critic_obs": critic, "terminated": done}
                )
                if step < horizon + tail - 1:
                    assert (writer.metadata.slot_status[first : first + 2] == Status.FILLING).all()
            assert rollout.complete_rollout(start, count, policy_version=7)
        queue.put({"first": first, "pending": [item[:2] for item in rollout._pending_rollouts]})
        assert stop.wait(timeout=60)
    except BaseException:
        queue.put({"error": traceback.format_exc()})
        raise
    finally:
        rollout._discard_pending_rollouts()
        writer.close()


def test_trailing_config_requires_declarations_but_accepts_multiple_shards():
    with pytest.raises(ValueError, match="algorithm's trailing TensorSpecs"):
        SharedStorageConfig(timesteps=4, max_num_slots=32,
                            replay_buffer=BufferConfig(window_mode="trailing", retention="RecycleOldest"))
    config = SharedStorageConfig(
        timesteps=4,
        max_num_slots=32,
        num_shards=2,
        trailing_steps={"observations": 3},
        replay_buffer=BufferConfig(window_mode="trailing", retention="RecycleOldest"),
    )
    assert config.num_shards == 2
