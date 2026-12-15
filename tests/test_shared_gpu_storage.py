"""Shared storage requires discovered dimensions before allocating host or GPU state."""

from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers import (
    BufferConfig,
    SharedGPUStorage,
    SharedStorageConfig,
    StorageTensorSpec,
    TensorStore,
)

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("obs,action", [(None, (1,)), ((2,), None), (None, None)])
def test_owner_requires_dimensions_before_any_device_initialization(
    obs: tuple[int, ...] | None, action: tuple[int, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = SharedStorageConfig(timesteps=2, max_num_slots=8, input_shape=obs, output_shape=action)
    probe = Mock(side_effect=AssertionError("CUDA probed before validating dimensions"))
    monkeypatch.setattr(torch.cuda, "is_available", probe)
    with pytest.raises(ValueError, match="dimensions"):
        SharedGPUStorage(config, role="owner")
    probe.assert_not_called()


def test_published_config_preserves_writer_transport_and_tensor_layout() -> None:
    name = f"config_roundtrip_{uuid4().hex}"
    config = SharedStorageConfig(
        timesteps=4, max_num_slots=16, input_shape=(3,), output_shape=(2,),
        buffer_name=name, p2p_backpressure=False, p2p_backpressure_timeout=0.25,
        extra_tensors=[StorageTensorSpec("info_reward", (), is_scalar_aggregate=True),
                       StorageTensorSpec("state", (3,), per_timestep=False)],
        replay_buffer=BufferConfig(retention="RecycleOldest", learner_read="copy_out"),
    )
    storage = object.__new__(SharedGPUStorage)
    storage.config = config
    try:
        storage._save_config()
        assert SharedGPUStorage.load_config(name) == config
    finally:
        Path(f"/tmp/{name}_config.json").unlink(missing_ok=True)
        Path(f"/tmp/{name}_shard0_config.json").unlink(missing_ok=True)


@pytest.mark.parametrize("field", ["extra", "observation", "action"])
def test_tensor_store_rejects_unknown_dtype_before_allocating(field: str) -> None:
    store = TensorStore("invalid_dtype", timesteps=2, num_slots=4, device="cpu")
    with pytest.raises(ValueError, match="dtype"):
        if field == "extra":
            store.create_tensor("bad", (2,), dtype="flot32")
        else:
            store.create_core_tensors(
                (2,), (1,), obs_dtype="flot32" if field == "observation" else "float32",
                action_dtype="flot32" if field == "action" else "float32",
            )
    assert not store.core_tensors
