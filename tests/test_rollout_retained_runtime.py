"""Rollout cleanup must leave borrowed simulation tensor storage intact."""

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_scale.rollouts.base import Rollout
from dex_scale.rollouts.dex_rl import DexRLRollout


@pytest.mark.parametrize("persistent", [False, True])
def test_initial_rollout_enables_native_snapshots_only_for_persistent_worker(monkeypatch, persistent):
    from types import SimpleNamespace

    from dex_rl.utils import dex_rl_cfg, launch, seed

    from dex_scale.rollouts import dex_rl as rollout_module

    authored = ["env.scene.num_envs=4"]
    rollout = DexRLRollout({"task": "stub", "device": "cpu", "envs_per_rollout": 4, "config_overrides": authored})
    rollout.preserve_simulation = persistent
    monkeypatch.setattr(launch, "register_task", lambda _: None)
    monkeypatch.setattr(seed, "set_seed", lambda value, **kwargs: value)
    monkeypatch.setattr(dex_rl_cfg, "resolve_dex_rl_entry_point", lambda *_: "stub.yaml")
    monkeypatch.setattr(dex_rl_cfg, "load_dex_rl_cfg", lambda **_: {})

    def build_environment(**kwargs):
        cfg = SimpleNamespace(sim=SimpleNamespace(enable_stage_reuse=False), scene=SimpleNamespace(num_envs=1))
        dex_rl_cfg.apply_overrides(cfg, kwargs["env_overrides"], "env")
        return cfg

    monkeypatch.setattr(rollout_module, "create_isaac_env", build_environment)
    env_cfg = rollout.create_environment()
    assert env_cfg.sim.enable_stage_reuse is persistent
    assert env_cfg.scene.num_envs == 4
    assert authored == ["env.scene.num_envs=4"]


def test_shutdown_drops_borrowed_observations_and_info_without_mutating_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    scene_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    scene_dones = torch.tensor([False, True])
    expected = scene_tensor.clone()
    rollout.current_obs = {"obs": scene_tensor}
    rollout._last_info = {"aux_info": {"camera": scene_tensor}}
    rollout.dones = scene_dones
    rollout._prev_dones = scene_dones
    rollout._ep_return = torch.ones(2)
    rollout._ep_steps = torch.ones(2)
    rollout._rnn_history = {"hidden": torch.ones(2, 4)}
    rollout._rnn_state_keys = {"hidden"}
    rollout.local_scalar_aggregates = {"reward": torch.ones(2)}
    rollout._chunk_executor = SimpleNamespace(
        scratch={"done": torch.zeros(2, dtype=torch.bool)},
        aux_targets={"aux_position": torch.ones(2, 4, 3)},
    )
    rollout._collection_info = {"metric": torch.ones(2)}
    owned_refs = [
        weakref.ref(rollout._ep_return),
        weakref.ref(rollout._ep_steps),
        weakref.ref(rollout._rnn_history["hidden"]),
        weakref.ref(rollout.local_scalar_aggregates["reward"]),
        weakref.ref(rollout._chunk_executor.scratch["done"]),
        weakref.ref(rollout._chunk_executor.aux_targets["aux_position"]),
        weakref.ref(rollout._collection_info["metric"]),
    ]
    base_shutdown = Mock()
    monkeypatch.setattr(Rollout, "on_shutdown", base_shutdown)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    rollout.on_shutdown()

    torch.testing.assert_close(scene_tensor, expected)
    torch.testing.assert_close(scene_dones, torch.tensor([False, True]))
    assert rollout.current_obs is None
    assert rollout._last_info is None
    assert rollout.dones is None
    assert rollout._prev_dones is None
    assert rollout._ep_return is None
    assert rollout._ep_steps is None
    assert rollout._rnn_history == {}
    assert rollout._rnn_state_keys == set()
    assert rollout.local_scalar_aggregates == {}
    assert rollout._chunk_executor is None
    assert rollout._collection_info == {}
    assert all(ref() is None for ref in owned_refs)
    base_shutdown.assert_called_once_with()
