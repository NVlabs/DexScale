"""The resolved dex-rl YAML drives algorithm specs and both IPC host roles."""

import json
from types import SimpleNamespace

from dex_rl.config_data import config_root
import pytest

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.replay_buffers import SharedStorageConfig

pytestmark = pytest.mark.replay_buffer

CONFIGS = config_root() / "ant"
ENV_INFO = {
    "obs_shape": (36,),
    "action_shape": (8,),
    "obs_groups": {"obs": ["policy"], "states": []},
    "obs_space_shapes": {"policy": (36,)},
    "obs_shape_metadata": {"is_dict": False},
}


def _learner(algorithm: str, mode: str, override: str | None) -> DexRLLearner:
    # The shipped YAML's own mode is logical (dex-rl's off-policy default); only the
    # trailing variant is a separate file.
    suffix = "" if mode == "logical" else f"_{mode}"
    # Storage-schema tests use CPU and external collection, without collector stats.
    overrides = [
        "algo_cfg.replay.min_complete_slots=4",
        "algo_cfg.cuda_graph=false",
        "algo_cfg.compile_mode=null",
        "algo_cfg.normalization.reward.enabled=false",
    ]
    if override is not None:
        overrides.append(f"buffer.window_mode={override}")
    learner = DexRLLearner(
        {
            "task": "Isaac-Ant-Direct",
            "algorithm": algorithm,
            "config": str(CONFIGS / f"dex_rl_{algorithm}{suffix}_cfg.yaml"),
            "config_overrides": overrides,
            "policy_device": "cpu",
            "seed": 0,
            "envs_per_rollout": 4,
            "capacity_slots": 32,
            "replay_buffer": {"learner_read": "copy_out", "round_slots": 4},
        }
    )
    learner.algorithm_config = learner.load_algorithm_config()
    learner._apply_config_overrides()
    return learner


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
@pytest.mark.parametrize("mode", ["logical", "trailing"])
@pytest.mark.parametrize("override", [None, "default", "logical", "trailing"])
def test_yaml_and_overrides_configure_algorithm_owner_and_reader(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    mode: str,
    override: str | None,
) -> None:
    def capture(config: SharedStorageConfig, role: str = "owner") -> SimpleNamespace:
        return SimpleNamespace(
            config=config,
            role=role,
            tensor_store=SimpleNamespace(core_tensors={}, extra_tensors={}),
            configure_obs_metadata=lambda metadata: None,
        )

    monkeypatch.setattr("dex_scale.learners.base.SharedGPUStorage", capture)
    learner = _learner(algorithm, mode, override)
    learner.create_policy(ENV_INFO)
    expected = mode if override is None else override
    assert learner.algo.buffer is None
    assert learner._buffer_replay_config()["window_mode"] == expected
    assert learner._buffer_specs == learner.algo.tensor_specs(expected)
    assert any(spec.trailing_steps for spec in learner._buffer_specs) == (expected == "trailing")
    assert "window_mode" not in learner.config["replay_buffer"]
    storage = learner.create_storage(ENV_INFO)
    assert storage.role == "owner"
    published = SharedStorageConfig.from_dict(json.loads(json.dumps(storage.config.to_dict())))
    for config in (storage.config, published):
        assert config.replay_buffer.window_mode == expected
        assert config.max_num_slots == 32
        assert config.replay_buffer.learner_read == "copy_out"
        assert config.logical_block_slots == (4 if expected == "logical" else None)
        assert bool(config.trailing_steps) == (expected == "trailing")
        assert config.trailing_steps == learner.get_trailing_buffer_steps(ENV_INFO)
        if expected == "trailing":
            assert config.trailing_steps["observations"] == learner.algo.n_step


@pytest.mark.parametrize("omit_buffer", [False, True])
def test_yaml_without_a_mode_keeps_default(omit_buffer: bool) -> None:
    learner = _learner("sac", "logical", None)
    if omit_buffer:
        learner.algorithm_config.pop("buffer")
    else:
        learner.algorithm_config["buffer"].pop("window_mode")
    learner.create_policy(ENV_INFO)
    assert learner.algo.buffer is None
    assert learner._buffer_specs == learner.algo.tensor_specs("default")
    assert learner._buffer_replay_config()["window_mode"] == "default"


@pytest.mark.parametrize("override", ["tailed", "true", "null"])
def test_invalid_yaml_mode_is_refused_before_building_the_algorithm(override: str) -> None:
    learner = _learner("sac", "logical", override)
    with pytest.raises(ValueError, match="window_mode"):
        learner.create_policy(ENV_INFO)


def test_logical_yaml_is_refused_for_multiple_local_learner_shards() -> None:
    learner = _learner("sac", "logical", None)
    learner.local_world_size = 2
    with pytest.raises(ValueError, match="one learner.*shard"):
        learner.create_policy(ENV_INFO)


def test_direct_learner_config_cannot_silently_override_the_yaml_mode() -> None:
    learner = _learner("sac", "logical", None)
    learner.config["replay_buffer"]["window_mode"] = "trailing"
    with pytest.raises(ValueError, match=r"task_args.*buffer\.window_mode"):
        learner.load_algorithm_config()
