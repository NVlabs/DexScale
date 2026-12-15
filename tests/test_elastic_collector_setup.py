"""CPU setup contracts for the collector used by the elastic GPU integration test."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from dex_scale.utils.env_info_sharing import EnvInfoSharing
from tests.test_elastic_job import SyntheticCollector
from tests.test_elastic_nccl import _off_policy_config, _policy_config


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
@pytest.mark.parametrize("storage_horizon", [2, 3])
def test_synthetic_collector_prepares_real_policy_and_validates_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, algorithm: str, storage_horizon: int,
) -> None:
    if algorithm == "ppo":
        experiment = {
            "algorithm": "ppo", "rollout_horizon": 2, "policy": _policy_config(),
            "algo_cfg": {"normalization": {"obs": {"enabled": True, "clip": 5.0}}},
        }
    else:
        policy, config, q_critic = _off_policy_config("sac")
        config.update(n_step=3)
        experiment = {
            "algorithm": "sac", "rollout_horizon": 2, "policy": policy,
            "algo_cfg": config, "q_critic": q_critic, "buffer": {"window_mode": "trailing"},
        }
    path = tmp_path / "collector.yaml"
    path.write_text(yaml.safe_dump(experiment, sort_keys=False))
    collector = SyntheticCollector({
        "task": "elastic-test", "device": "cpu", "envs_per_rollout": 4,
        "config": str(path), "buffer_name": "synthetic-setup",
    })
    published = []
    monkeypatch.setattr(EnvInfoSharing, "save_env_info", lambda **kwargs: published.append(kwargs))

    collector._share_env_info()
    policy = collector.create_policy_wrapper()

    assert collector.env is None
    assert collector._exp.rollout_horizon == 2
    assert collector.rollout_policy.decision_horizon == 2
    assert collector.rollout_policy.policy is policy
    assert collector.create_policy_wrapper() is policy
    assert collector.get_networks_for_sharing() == {}
    assert published[0]["obs_shape"] == (4,)
    assert published[0]["action_shape"] == (2,)
    assert published[0]["info_tensor_specs"] == {}
    storage = SimpleNamespace(config=SimpleNamespace(
        timesteps=storage_horizon, input_shape=(4,), output_shape=(2,),
        trailing_steps={"observations": 3} if algorithm == "sac" else {}, extra_tensors=[],
    ))
    if storage_horizon != 2:
        with pytest.raises(ValueError, match="decision horizon.*decision_horizon=2"):
            collector._check_storage_schema(storage)
        return
    collector._check_storage_schema(storage)
    collector._check_storage_schema(storage)
    storage.config.output_shape = (3,)
    with pytest.raises(ValueError, match="replacement buffer schema"):
        collector._check_storage_schema(storage)
