"""Read ownership is independent of the lifetime of shared storage."""
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedSlotBuffer, SharedStorageConfig
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec as StorageSpec

pytestmark = pytest.mark.replay_buffer


def test_schema_validation_checks_physical_storage_not_only_declarations():
    storage = SimpleNamespace(
        role="owner", is_dict_obs=False, shard_index=0, slots_per_shard=4,
        config=SimpleNamespace(extra_tensors=[], timesteps=2, replay_buffer=SimpleNamespace(window_mode="default", seed=0)),
        tensor_store=SimpleNamespace(get_all_tensors=lambda: {
            "observations": torch.zeros(2, 4, 3),
        }),
    )
    declared = [TensorSpec("obs", (5,))]
    reader = SharedSlotBuffer(storage, slots=4, specs=declared, info_specs={})
    with pytest.raises(ValueError, match="storage 'observations' has"):
        reader.create_from_specs(declared)


@pytest.fixture
def storage():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gpu = SharedGPUStorage(SharedStorageConfig(
        buffer_name=f"read_owner_{uuid4().hex}", timesteps=2, max_num_slots=8,
        input_shape=(3,), output_shape=(1,), use_separate_process=False,
    ), verbose=False)
    try:
        yield gpu
    finally:
        gpu.close()
        gpu.unlink()


@pytest.mark.parametrize("failure", ["assembly", "consumer"])
def test_horizon_read_errors_release_exact_selection(storage, monkeypatch, failure):
    reader = SharedSlotBuffer(storage, slots=4)
    start, count = storage.claim_slots(7, 4, block=False)
    assert storage.mark_complete(start, count)
    if failure == "assembly":
        def fail_assembly(indices):
            assert storage.slot_manager.table.lease[indices].min() == 1
            raise RuntimeError("failed while preparing payload")
        monkeypatch.setattr(reader, "_horizon_data", fail_assembly)
    with pytest.raises(RuntimeError, match="failed"):
        with reader.acquire_horizons(timeout=1):
            raise RuntimeError("failed during consumer update")
    assert not storage.slot_manager.table.lease.any()
    assert reader._held is None
    if failure == "assembly":
        assert storage.slot_manager.table.counters.trained == 0
        assert storage.slot_manager.table.count(2) == count
    reader.close()


@pytest.mark.parametrize("mode", ["logical", "trailing"])
def test_schema_less_reader_still_rejects_boundary_fields_when_bound(mode):
    storage = SimpleNamespace(
        role="owner", is_dict_obs=False, shard_index=0, slots_per_shard=4,
        config=SimpleNamespace(extra_tensors=[], timesteps=2, replay_buffer=BufferConfig(window_mode=mode, retention="RecycleOldest")),
        slot_manager=SimpleNamespace(replay_rules=ReplayRules(retention=RecycleOldest())),
        tensor_store=SimpleNamespace(get_all_tensors=lambda: {"last_obs": torch.zeros(4, 3)}),
    )
    reader = SharedSlotBuffer(storage, slots=4, info_specs={})
    with pytest.raises(ValueError, match="per-slot boundary"):
        reader.check_composition(None, "window", specs=[
            TensorSpec("terminal_obs", (3,), per_timestep=False)])
    assert reader.declared_batch_keys == set()


def test_closing_reader_keeps_storage_and_worker_claims_alive(storage):
    reader = SharedSlotBuffer(storage, slots=4)
    first, width = storage.claim_slots(7, 4, block=False)
    assert storage.mark_complete(first, width)
    pending, width = storage.claim_slots(8, 4, block=False)
    pointer = storage.tensor_store.get_core_tensor("observations").data_ptr()
    reader.close()
    assert storage.tensor_store.get_core_tensor("observations").data_ptr() == pointer
    assert storage.mark_complete(pending, width)
    another = SharedSlotBuffer(storage, slots=4)
    with another.acquire_horizons(timeout=1) as raw:
        np.testing.assert_array_equal(raw["slot_indices"], np.arange(first, first + width))
    another.close()


def test_trailing_gather_reads_only_requested_observation_fields():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gpu = SharedGPUStorage(SharedStorageConfig(
        buffer_name=f"selective_tail_{uuid4().hex}", timesteps=2, max_num_slots=16,
        input_shape=(8,), output_shape=(1,), use_separate_process=False,
        extra_tensors=[StorageSpec("obs_proprio", (3,)),
                       StorageSpec("last_obs_proprio", (3,), per_timestep=False)],
        trailing_steps={"obs_proprio": 3},
        replay_buffer=BufferConfig(window_mode="trailing", retention="RecycleOldest", round_slots=4),
    ), verbose=False)
    gpu.configure_obs_metadata({"is_dict": True, "first_key": "image",
                                "keys": {"image": {"shape": (8,)}, "proprio": {"shape": (3,)}}})
    reader = SharedSlotBuffer(gpu, slots=4)
    try:
        start, count = gpu.claim_slots(7, 4, block=False)
        gpu.tensor_store.get_extra_tensor("obs_proprio").fill_(11)
        assert gpu.mark_complete(start, count)
        rows, cols = reader.draw_anchors(None, 8, span=4)
        try:
            data = reader.gather(rows[:, None] + torch.arange(4, device=gpu.device), cols, ["proprio"])
            assert torch.equal(data["proprio"], torch.full((8, 4, 3), 11., device=gpu.device))
        finally:
            reader.end_draw()
    finally:
        reader.close()
        gpu.close()
        gpu.unlink()


def test_failed_row_index_allocation_releases_window_leases(storage, monkeypatch):
    # Configure retaining replay explicitly; no algorithm or simulator needed.
    from dex_rl.buffers.retention import RecycleOldest
    from dex_rl.buffers.slot_table import ReplayRules
    storage.config.replay_buffer = BufferConfig(retention="RecycleOldest", round_slots=4)
    storage.slot_manager.table.replay_rules = ReplayRules(retention=RecycleOldest())
    start, count = storage.claim_slots(1, 4, block=False)
    assert storage.mark_complete(start, count)
    reader = SharedSlotBuffer(storage, slots=4)

    def out_of_memory(*args, **kwargs):
        assert storage.slot_manager.table.lease.sum() > 0
        raise torch.OutOfMemoryError("index allocation failed")

    monkeypatch.setattr(torch, "randint", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        reader.draw_anchors(None, 8, span=2)
    assert not storage.slot_manager.table.lease.any()
    reader.close()
