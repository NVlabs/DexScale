"""Opt-in trajectory replay over the production shared-memory slot manager."""

import uuid

import numpy as np
import pytest
import torch

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def logical_host():
    metadata = SharedMetadata(f"logical_{uuid.uuid4().hex}", 32, create=True, window_mode="logical", logical_block_slots=2)
    config = BufferConfig(window_mode="logical", retention="RecycleOldest", learner_read="copy_out")
    host = SlotManager(metadata, num_shards=1, replay_buffer=config, timesteps=1)
    yield host
    metadata.close()
    metadata.unlink()


def publish(host: SlotManager, worker: int, count: int = 2) -> np.ndarray:
    start, size = host.claim_slots(worker, count, block=False)
    assert size == count
    assert host.mark_complete(start, size, policy_version=worker, worker_id=worker)
    return np.arange(start, start + size)


def test_logical_windows_is_explicit_opt_in() -> None:
    assert BufferConfig().window_mode == "default"
    assert BufferConfig.from_dict({"window_mode": "logical", "retention": "RecycleOldest"}).window_mode == "logical"
    with pytest.raises(ValueError, match="window_mode"):
        BufferConfig(window_mode="true")


def test_metadata_attachment_requires_the_same_layout(logical_host: SlotManager) -> None:
    md = logical_host.metadata
    with pytest.raises(ValueError, match="differs"):
        SharedMetadata(md.buffer_name, md.max_num_slots, create=False, window_mode="default")
    attached = SharedMetadata(md.buffer_name, md.max_num_slots, create=False, window_mode="logical")
    try:
        publish(logical_host, 7)
        torch.testing.assert_close(attached.logical_storage.records, md.logical_storage.records)
    finally:
        attached.close()


def test_opt_in_is_serialized_and_rejects_multiple_shards(logical_host: SlotManager) -> None:
    cfg = logical_host.replay_buffer
    assert BufferConfig.from_dict(cfg.to_dict()).window_mode == "logical"
    with pytest.raises(ValueError, match="one learner shard"):
        SlotManager(logical_host.metadata, replay_buffer=cfg, num_shards=2)


def test_horizon_one_supports_three_step_targets(logical_host: SlotManager) -> None:
    host = logical_host
    first = publish(host, 7)
    assert host.draw_logical_windows(16, 4, 1, None, np.random.default_rng(3)) is None
    fragments = [first] + [publish(host, 7) for _ in range(3)]
    plan = host.draw_logical_windows(128, 4, 1, None, np.random.default_rng(3))
    assert plan is not None
    assert set(plan.anchor_slots) == set(first)
    for cols in plan.columns:
        env = int(np.where(first == cols[0])[0][0])
        assert cols.tolist() == [int(fragment[env]) for fragment in fragments]
    assert (host.metadata.slot_lease_count[plan.leased_slots] == 1).all()
    host.account_logical_draw(plan)
    host.release_logical_draw(plan)
    assert not host.metadata.slot_lease_count.any()
    assert host.table.counters.trained == 128 * 4


def test_interleaved_workers_never_form_a_trajectory(logical_host: SlotManager) -> None:
    host = logical_host
    streams = {7: [], 8: []}
    for _ in range(4):
        for worker in streams:
            streams[worker].append(publish(host, worker))
    plan = host.draw_logical_windows(128, 4, 1, None, np.random.default_rng(2))
    assert plan is not None
    for cols in plan.columns:
        owners = host.metadata.slot_worker_ids[cols]
        assert (owners == owners[0]).all()
        torch.testing.assert_close(host.logical.stream_steps(torch.from_numpy(cols)), torch.arange(4))
    host.account_logical_draw(plan)
    host.release_logical_draw(plan)


def test_abandoned_fragment_breaks_continuity(logical_host: SlotManager) -> None:
    host = logical_host
    publish(host, 7)
    start, count = host.claim_slots(7, 2, block=False)
    host.abandon_slots(start, count)
    publish(host, 7)
    assert host.draw_logical_windows(8, 2, 1, None, np.random.default_rng(0)) is None


def test_new_writer_attachment_breaks_same_worker_id_continuity(logical_host: SlotManager) -> None:
    host = logical_host
    publish(host, 7)
    restarted = SlotManager(host.metadata, num_shards=1, replay_buffer=host.replay_buffer, timesteps=1)
    publish(restarted, 7)
    assert host.draw_logical_windows(8, 2, 1, None, np.random.default_rng(0)) is None


def test_host_and_standalone_choose_identical_windows(logical_host: SlotManager) -> None:
    from dex_rl.buffers import SlotBuffer
    from dex_rl.buffers.sampling import UniformWindows

    host = logical_host
    local = SlotBuffer(1, 2, capacity_slots=32, min_complete_slots=1, replay_rules=host.replay_rules, window_mode="logical")
    local.create_tensor("obs", (), dtype=torch.float32)
    for step in range(12):
        publish(host, 0)
        handle = local.begin_rollout(0)
        local.add_timestep(handle, obs=torch.full((2,), float(step)))
        local.end_rollout(handle)
    for seed in range(10):
        local._rng = np.random.default_rng(seed)
        plan = host.draw_logical_windows(16, 5, 2, UniformWindows(), np.random.default_rng(seed))
        starts, cols = local.draw_anchors(UniformWindows(), 16, span=5, stride=2)
        np.testing.assert_array_equal(plan.rows, local._logical_draw.rows)
        np.testing.assert_array_equal(plan.columns, local._logical_draw.columns)
        host.account_logical_draw(plan)
        host.release_logical_draw(plan)
        local.end_draw()
        for key in ("lease", "times_trained", "transitions_drawn"):
            np.testing.assert_array_equal(getattr(host.table, key), getattr(local.table, key))


def test_generation_swap_breaks_links(logical_host: SlotManager) -> None:
    host = logical_host
    publish(host, 7)
    host.clear()
    publish(host, 7)
    assert host.draw_logical_windows(8, 2, 1, None, np.random.default_rng(0)) is None


@pytest.mark.parametrize("clear", [False, True])
def test_reclaimed_or_preswap_fill_cannot_publish_a_logical_fragment(logical_host: SlotManager, clear: bool) -> None:
    host = logical_host
    publish(host, 7)
    start, count = host.claim_slots(7, 2, block=False)
    if clear:
        host.clear()
    else:
        host.metadata.slot_last_updated[start:start + count] = 0
        host.detect_and_clear_stale()
    assert not host.mark_complete(start, count, worker_id=7)
    publish(host, 7)
    assert host.draw_logical_windows(8, 2, 1, None, np.random.default_rng(0)) is None


def test_logical_geometry_is_checked_before_claiming(logical_host: SlotManager) -> None:
    host = logical_host
    with pytest.raises(ValueError, match="whole allocation blocks"):
        host.claim_slots(7, 1, block=False)
    assert host.table.counters.inserted == 0
    with pytest.raises(ValueError, match="logical_block_slots differs"):
        SharedMetadata(host.metadata.buffer_name, 32, create=False, window_mode="logical", logical_block_slots=4)


def test_administrative_reads_update_logical_retention(logical_host: SlotManager) -> None:
    metadata = logical_host.metadata
    host = SlotManager(metadata, timesteps=1, replay_buffer=BufferConfig(
        window_mode="logical", retention="RecycleOldest", learner_read="zero_copy"))
    for _ in range(16):
        publish(host, 7)
    assert host.claim_slots(7, 2, block=False) == (0, 0)
    batch = host.select_batch(0, 32, 2, 2, None, np.random.default_rng(4))
    host.consume_batch(batch)
    assert host.claim_slots(7, 2, block=False) == (int(batch[0]), 2)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires second GPU")
def test_gpu_backing_reads_cross_slot_targets_and_defers_release():
    from dex_rl.algos.off_policy.replay import draw_nstep
    from dex_rl.buffers.sampling import UniformWindows
    from dex_rl.utils.returns import compute_n_step_rewards

    from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig, StorageTensorSpec
    from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

    cfg = SharedStorageConfig(
        logical_block_slots=2,
        buffer_name=f"logical_gpu_{uuid.uuid4().hex}",
        device="cuda:1",
        timesteps=1,
        max_num_slots=32,
        input_shape=(1,),
        output_shape=(1,),
        use_separate_process=False,
        extra_tensors=[StorageTensorSpec("terminated", (), dtype="bool"), StorageTensorSpec("truncated", (), dtype="bool")],
        replay_buffer=BufferConfig(
            window_mode="logical", retention="RecycleOldest", min_complete_slots=4, round_slots=2
        ),
    )
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=2, block=2, info_specs={})
    backing.check_composition(UniformWindows(), "window", min_draw_span=4)
    try:
        for step in range(8):
            start, count = gpu.slot_manager.claim_slots(7, 2, block=False)
            tm = gpu.tensor_store
            tm.get_core_tensor("observations")[:, start : start + count] = step
            tm.get_core_tensor("rewards")[:, start : start + count] = step
            tm.get_core_tensor("actions")[:, start : start + count] = 0
            tm.get_core_tensor("dones")[:, start : start + count] = False
            tm.get_extra_tensor("terminated")[:, start : start + count] = False
            tm.get_extra_tensor("truncated")[:, start : start + count] = False
            torch.cuda.synchronize(gpu.device)
            gpu.slot_manager.mark_complete(start, count, worker_id=7)
            assert backing.ready_to_draw() is (step >= 3)
        with torch.cuda.stream(torch.cuda.Stream(device=gpu.device)):
            batch = draw_nstep(backing, 64, strategy=UniformWindows(), n_step=3, next_keys=["obs"])
            torch.testing.assert_close(batch["next_obs"], batch["obs"] + 3)
            # The draw returns the (B, n_step) reward window and the boundary it found; the
            # algorithm's critic step reduces them.
            nstep_reward, _, _, _ = compute_n_step_rewards(
                batch["reward"], batch["window_steps"], batch["window_terminated"], 0.5)
            expected = batch["obs"].squeeze(-1)
            expected = expected + 0.5 * (expected + 1) + 0.25 * (expected + 2)
            torch.testing.assert_close(nstep_reward, expected)
        backing.reap_logical_draws(wait=True)
        assert not gpu.metadata.slot_lease_count.any()
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires second GPU")
def test_gpu_targets_keep_environment_offsets_for_different_worker_sizes():
    from dex_rl.algos.off_policy.replay import draw_nstep
    from dex_rl.buffers.sampling import UniformWindows

    from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig, StorageTensorSpec
    from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

    config = SharedStorageConfig(
        logical_block_slots=2, buffer_name=f"logical_sizes_gpu_{uuid.uuid4().hex}",
        device="cuda:1", timesteps=1, max_num_slots=128, input_shape=(3,), output_shape=(1,),
        use_separate_process=False,
        extra_tensors=[StorageTensorSpec("terminated", (), dtype="bool"), StorageTensorSpec("truncated", (), dtype="bool")],
        replay_buffer=BufferConfig(window_mode="logical", retention="RecycleOldest", round_slots=14,
                                        min_complete_slots=4),
    )
    gpu = SharedGPUStorage(config, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=2, block=2, info_specs={})
    backing.check_composition(UniformWindows(), "window", min_draw_span=4)
    try:
        for step in range(12):
            for worker, blocks in ((7, 1), (8, 2), (9, 4)):
                start, count = gpu.slot_manager.claim_slots(worker, blocks * 2, block=False)
                assert count == blocks * 2
                observation = gpu.tensor_store.get_core_tensor("observations")[:, start:start + count]
                observation[..., 0] = worker
                observation[..., 1] = torch.arange(count, device=gpu.device)
                observation[..., 2] = step
                gpu.tensor_store.get_core_tensor("rewards")[:, start:start + count] = step
                for key in ("terminated", "truncated"):
                    gpu.tensor_store.get_extra_tensor(key)[:, start:start + count] = False
                torch.cuda.synchronize(gpu.device)
                assert gpu.slot_manager.mark_complete(start, count, worker_id=worker)
            if step < 3:
                continue
            batch = draw_nstep(backing, 256, strategy=UniformWindows(), n_step=3, next_keys=["obs"])
            torch.testing.assert_close(batch["next_obs"][:, :2], batch["obs"][:, :2])
            torch.testing.assert_close(batch["next_obs"][:, 2], batch["obs"][:, 2] + 3)
            backing.reap_logical_draws(wait=True)
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()
