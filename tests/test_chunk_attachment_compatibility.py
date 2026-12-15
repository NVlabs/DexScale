"""Storage and reporting setup stay compatible with recorder and joining workers."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.rollouts.episode import counted_info_tensor_specs, episode_info_tensor_specs
from dex_scale.rollouts.recorder import DexRLRecorder
from dex_scale.utils.env_info_sharing import EnvInfoSharing


def test_recorder_reconnect_resets_policy_without_attaching_storage() -> None:
    recorder = DexRLRecorder({"task": "stub", "device": "cpu", "recorder_video_source": "sensor:cam"})
    endpoint = SimpleNamespace(generation="generation-one")
    recorder._session = SimpleNamespace(attach=lambda **kwargs: nullcontext(endpoint))
    manager = SimpleNamespace(current_version=7, load_policy=lambda **kwargs: None)
    recorder._connect_to_policy = lambda: manager
    resets = []
    recorder.rollout_policy = SimpleNamespace(reset=lambda dones: resets.append(dones.clone()))

    recorder.connect_learner()
    assert recorder.storage is None
    assert recorder._connection_generation == "generation-one"
    assert resets == []

    recorder.current_obs = {"obs": torch.ones(3, 2)}
    recorder.dones = torch.tensor([True, False, False])
    recorder._rnn_history = {"state": torch.ones(3, 1)}
    endpoint.generation = "generation-two"
    recorder.connect_learner()
    assert recorder.storage is None
    assert recorder._connection_generation == "generation-two"
    assert recorder._rnn_history == {}
    assert len(resets) == 1
    torch.testing.assert_close(resets[0], torch.ones(3, dtype=torch.bool))


@pytest.mark.parametrize("authoritative", [False, True])
def test_metric_accumulators_use_adopted_schema(monkeypatch: pytest.MonkeyPatch, authoritative: bool) -> None:
    scalar = {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}
    published = counted_info_tensor_specs(
        {
            "common": dict(scalar),
            "intermittent": dict(scalar),
            **episode_info_tensor_specs(),
        }
    )
    config = {"task": "stub", "device": "cpu", "envs_per_rollout": 3, "buffer_name": "unused", "config": "/unused.yaml"}
    if authoritative:
        config["published_info_specs"] = published
    rollout = DexRLRollout(config)
    rollout.env = SimpleNamespace(get_env_info=lambda: {"action_space": None})
    rollout._discover_info_tensor_specs = lambda *args: {"common": dict(scalar)}

    def create_policy() -> None:
        rollout.rollout_policy = SimpleNamespace(action_chunk_size=1, decision_horizon=2)

    def publish(**kwargs) -> None:
        if not authoritative:
            kwargs["adopted"].update(published)

    rollout.create_policy_wrapper = create_policy
    rollout.get_env_info = lambda: {
        "obs_shape": (3,),
        "action_shape": (2,),
        "info_tensor_specs": rollout.info_tensor_specs,
    }
    monkeypatch.setattr(EnvInfoSharing, "save_env_info", publish)
    rollout._share_env_info()
    assert set(rollout.local_scalar_aggregates) == set(published)
    extra = rollout.process_info_tensors_for_buffer({"intermittent": torch.tensor(7.0)}, 0, {})
    assert extra == {}
    rollout.stage_scalar_counts()
    assert rollout.local_scalar_aggregates["intermittent"][0] == 7.0
    assert rollout.local_scalar_aggregates["intermittent/contributed_rows"][0] == 1.0
