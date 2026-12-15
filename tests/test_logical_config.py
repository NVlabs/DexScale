"""Learner construction resolves the logical allocation unit before IPC setup."""

from types import SimpleNamespace

import pytest

from dex_scale.learners.base import Learner
from dex_scale.replay_buffers import SharedStorageConfig

pytestmark = pytest.mark.replay_buffer


class _Learner(Learner):
    def load_algorithm_config(self):
        return {}

    def create_policy(self, env_info):
        pass

    def get_extra_buffer_tensors(self, env_info):
        return []

    def run(self):
        pass


@pytest.mark.parametrize("mode", [None, "default", "logical"])
def test_owner_resolves_geometry_from_the_learner_config(monkeypatch, mode):
    def capture(config: SharedStorageConfig, role: str = "owner") -> SimpleNamespace:
        return SimpleNamespace(config=config, role=role,
                               tensor_store=SimpleNamespace(core_tensors={}, extra_tensors={}))

    monkeypatch.setattr("dex_scale.learners.base.SharedGPUStorage", capture)
    learner = _Learner({
        "task": "test", "policy_device": "cpu", "envs_per_rollout": 4,
        "capacity_slots": 32, "horizon_length": 1,
        "replay_buffer": None if mode is None else {"window_mode": mode, "retention": "RecycleOldest"},
    })
    env_info = {"obs_shape": (3,), "action_shape": (1,)}
    buffer = learner.create_storage(env_info)
    assert buffer.role == "owner"
    assert buffer.config.replay_buffer.window_mode == (mode or "default")
    assert buffer.config.logical_block_slots == (4 if mode == "logical" else None)
