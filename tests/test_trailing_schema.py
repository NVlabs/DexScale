"""Host field mapping and config validation for TensorSpec tails (no simulator)."""

from dataclasses import asdict
from pathlib import Path

from dex_rl.config_data import config_root
import pytest
from dex_rl.core.types import TensorSpec
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.cluster.config import NodeConfig
from dex_scale.cluster.helpers import load_config
from dex_scale.replay_buffers.config import BufferConfig, SharedStorageConfig

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("shards", [1, 2, 3, 8])
def test_trailing_config_allows_arbitrary_learner_counts(shards):
    node = NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=[f"cuda:{i}" for i in range(shards)],
        envs_per_rollout=8,
        replay_buffer={"capacity_slots": 128 * shards},
    )
    config = SharedStorageConfig(
        timesteps=4,
        max_num_slots=node.capacity_slots,
        num_shards=len(node.learner_gpus),
        trailing_steps={"observations": 3},
        replay_buffer=BufferConfig(window_mode="trailing", retention="RecycleOldest"),
    )
    assert config.num_shards == shards
    assert config.replay_buffer.window_mode == "trailing"


def test_trailing_ddp_example_selects_eager_execution():
    repo = Path(__file__).resolve().parents[1]
    config = load_config(str(repo / "experiments/configs/shadow_hand_sac_trailing_ddp.py"))
    resolved = load_dex_rl_cfg(
        config_path=str(config_root() / "shadow_hand_ff/dex_rl_sac_cfg.yaml"),
        extra_args=config.build_task_args_list(),
    )
    assert resolved["algo_cfg"]["compile_mode"] is None
    assert config.per_node[0].learner_gpus == ["cuda:0", "cuda:1"]
    assert resolved["buffer"]["window_mode"] == "trailing"


def test_dict_observation_primary_uses_environment_metadata_not_key_order():
    learner = object.__new__(DexRLLearner)
    learner._obs_keys = ["proprio", "image"]
    learner._buffer_specs = [
        TensorSpec("proprio", (8,), trailing_steps=3),
        TensorSpec("image", (3, 64, 64), trailing_steps=3),
        TensorSpec("critic_obs", (12,), trailing_steps=3),
        TensorSpec("reward", (), trailing_steps=2),
        TensorSpec("action", (4,)),
    ]
    mapping = learner.get_trailing_buffer_steps({"obs_shape_metadata": {"is_dict": True, "first_key": "image"}})
    assert mapping == {"obs_proprio": 3, "observations": 3, "critic_obs": 3, "rewards": 2}


def test_config_serialization_and_default_allocations():
    default = SharedStorageConfig(timesteps=4, max_num_slots=32)
    assert default.trailing_steps == {}
    assert default.replay_buffer.window_mode == "default"
    config = SharedStorageConfig(
        timesteps=4,
        max_num_slots=32,
        trailing_steps={"observations": 3},
        replay_buffer=BufferConfig(window_mode="trailing", retention="RecycleOldest"),
    )
    assert SharedStorageConfig(**asdict(config)) == config
    with pytest.raises(ValueError, match="window_mode"):
        BufferConfig(window_mode="invalid")
    with pytest.raises(ValueError, match="positive"):
        SharedStorageConfig(timesteps=4, max_num_slots=32, trailing_steps={"observations": True})
