"""Multi-task dex-rl collectors keep the native five-result contract and carry the host task_id one-hot."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from dex_rl.utils.env import EnvInfo, TrainingEnv

from dex_scale.rollouts.dex_rl import DexRLRollout


class _Environment(gym.Env):
    device = "cpu"
    num_envs = 2
    single_observation_space = gym.spaces.Dict({
        "proprio": gym.spaces.Box(-np.inf, np.inf, (3,)),
        "critic": gym.spaces.Box(-np.inf, np.inf, (5,)),
    })
    observation_space = single_observation_space
    single_action_space = gym.spaces.Box(-1.0, 1.0, (1,))
    action_space = single_action_space

    def reset(self):
        return {"proprio": torch.ones(2, 3), "critic": torch.ones(2, 5)}, {}

    def step(self, actions):
        obs = {"proprio": torch.full((2, 3), 2.0), "critic": torch.full((2, 5), 3.0)}
        return obs, torch.ones(2), torch.tensor([False, True]), torch.tensor([True, False]), {}


@pytest.fixture(params=[0, 1])
def multitask_env(monkeypatch, request):
    from dex_rl.utils import dex_rl_cfg, launch, seed

    from dex_scale.rollouts import dex_rl as rollout_module

    obs_groups = {"obs": ["proprio"], "states": ["critic"]}
    env = TrainingEnv(_Environment(), obs_groups=obs_groups)
    monkeypatch.setattr(launch, "register_task", lambda _: None)
    monkeypatch.setattr(seed, "set_seed", lambda value, **kwargs: value)
    monkeypatch.setattr(dex_rl_cfg, "resolve_dex_rl_entry_point", lambda *_: "shared.yaml")
    monkeypatch.setattr(dex_rl_cfg, "load_dex_rl_cfg", lambda **_: {"obs_groups": obs_groups})
    monkeypatch.setattr(rollout_module, "create_isaac_env", lambda **_: env)
    rollout = DexRLRollout({
        "task": f"Task-{request.param}", "device": "cpu", "envs_per_rollout": 2,
        "max_num_tasks": 2, "task_index": request.param,
    })
    return rollout.create_environment()


def test_multitask_environment_keeps_reset_and_five_result_step(multitask_env):
    obs, info = multitask_env.reset()
    assert set(obs) == {"proprio", "task_id"}
    assert obs["proprio"].shape == (2, 3)
    assert info == {}

    obs, reward, terminated, truncated, info = multitask_env.step(torch.zeros(2, 1))
    assert set(obs) == {"proprio", "task_id"}
    torch.testing.assert_close(obs["proprio"], torch.full((2, 3), 2.0))
    torch.testing.assert_close(reward, torch.ones(2))
    assert terminated.tolist() == [False, True]
    assert truncated.tolist() == [True, False]
    torch.testing.assert_close(multitask_env.critic_obs, torch.full((2, 5), 3.0))


def test_multitask_environment_exposes_declared_schema_and_collection_hooks(multitask_env):
    assert multitask_env.obs_groups == {"obs": ["proprio"], "states": ["critic"]}
    info = EnvInfo.from_env(multitask_env, obs_groups=multitask_env.obs_groups)
    assert (info.obs_dim, info.action_dim, info.critic_obs_dim) == (3, 1, 5)
    assert info.obs_space_shapes["task_id"] == (2,)  # present like the rl_games path; undeclared, so not in obs_dim
    multitask_env.set_final_keys([])
    multitask_env.check_final_obs_reported()
