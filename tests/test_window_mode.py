"""One serialized window-mode setting controls both host and algorithm."""

from dataclasses import asdict
from itertools import product
from pathlib import Path
from uuid import uuid4

import pytest

from dex_scale.cluster.config import NodeConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.config import SharedStorageConfig
from dex_scale.replay_buffers.config import BufferConfig

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("base", ["ant_sac", "ant_td3", "shadow_hand_sac", "shadow_hand_td3"])
@pytest.mark.parametrize("mode", ["trailing"])
def test_shipped_variants_change_only_the_window_mode(base: str, mode: str) -> None:
    from dex_scale.cluster.helpers import load_config

    directory = Path(__file__).resolve().parents[1] / "experiments" / "configs"
    baseline = load_config(str(directory / f"{base}.py")).model_dump()
    variant = load_config(str(directory / f"{base}_{mode}.py")).model_dump()
    assert variant["name"] == f"{base}_{mode}"
    variant["name"] = baseline["name"]
    assert baseline["task_args"].get("buffer.window_mode", "default") == "default"
    assert variant["task_args"].pop("buffer.window_mode") == mode
    assert variant == baseline


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
def test_mode_round_trips_through_host_config(mode: str) -> None:
    replay = BufferConfig(window_mode=mode, retention="RecycleOldest")
    assert BufferConfig.from_dict(replay.to_dict()).window_mode == mode
    config = SharedStorageConfig(
        timesteps=4,
        max_num_slots=32,
        replay_buffer=replay,
        trailing_steps={"observations": 3} if mode == "trailing" else {},
    )
    assert SharedStorageConfig(**asdict(config)).replay_buffer.window_mode == mode


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
def test_per_node_mode_names_the_yaml_override(mode: str) -> None:
    with pytest.raises(ValueError, match=r"task_args.*buffer\.window_mode"):
        NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=2,
            replay_buffer={"capacity_slots": 32, "window_mode": mode},
        )


def test_default_stays_default() -> None:
    assert BufferConfig().window_mode == "default"
    assert BufferConfig().is_default


@pytest.mark.parametrize("owner_mode,reader_mode", list(product(("default", "logical", "trailing"), repeat=2)))
def test_shared_metadata_requires_matching_mode(owner_mode, reader_mode) -> None:
    owner = SharedMetadata(f"modes_{uuid4().hex}", 8, window_mode=owner_mode,
                           logical_block_slots=2 if owner_mode == "logical" else None)
    try:
        if owner_mode == reader_mode:
            reader = SharedMetadata(owner.buffer_name, 8, create=False, window_mode=reader_mode)
            reader.close()
        else:
            with pytest.raises(ValueError, match="window_mode differs"):
                SharedMetadata(owner.buffer_name, 8, create=False, window_mode=reader_mode)
    finally:
        owner.close()
        owner.unlink()


@pytest.mark.parametrize("mode", [None, True, False, 1, "", "trailing_windows", "Logical", []])
def test_invalid_modes_fail_before_gpu_allocation(mode) -> None:
    with pytest.raises(ValueError, match="window_mode"):
        BufferConfig(window_mode=mode)
