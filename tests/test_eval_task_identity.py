"""Checkpoint playback preserves the host's task identity, including spare slots."""

from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts import task_identity
from dex_scale.runners import eval_policy


def _config(width=8):
    return {
        "obs_groups": {"obs": ["proprio", "task_id"], "states": ["critic", "task_id"]},
        "policy": {"obs_specs": {"task_id": {"shape": [width]}}},
    }


def _checkpoint(tmp_path, slots):
    path = tmp_path / "policy.pth"
    torch.save({"extra_state": {"task_slots": slots}, "policy": {"weight": torch.ones(2, 3)}}, path)
    return str(path)


def test_evaluation_uses_saved_slot_and_policy_width_without_loading_gpu_tensors(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path, {"Reach": 2, "Lift": 5})
    load = torch.load
    locations = []

    def checked_load(*args, **kwargs):
        locations.append(kwargs)
        state = load(*args, **kwargs)
        assert state["policy"]["weight"].is_meta
        return state

    monkeypatch.setattr(torch, "load", checked_load)
    assert task_identity.evaluation_task_config(path, _config(), "Lift") == {
        "task_index": 5,
        "max_num_tasks": 8,
    }
    assert locations == [{"map_location": "meta", "mmap": True, "weights_only": False}]


def test_single_task_eval_does_not_read_checkpoint_metadata(monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("read single-task checkpoint twice"))
    assert task_identity.evaluation_task_config("unused", {"obs_groups": {"obs": ["proprio"]}}, "Lift") == {}


def test_critic_only_conditioning_does_not_require_actor_task_identity(monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("playback does not load the critic"))
    cfg = {"obs_groups": {"obs": ["proprio"], "states": ["critic", "task_id"]}}
    assert task_identity.evaluation_task_config("unused", cfg, "Lift") == {}


@pytest.mark.parametrize(
    "slots,task,match",
    [
        ({}, "Lift", "task_slots"),
        ({"Reach": 2}, "Lift", "Lift"),
        ({"Reach": 2, "Lift": 2}, "Lift", "one slot"),
        ({"Lift": 8}, "Lift", "highest declared slot"),
    ],
)
def test_evaluation_refuses_missing_or_inconsistent_identity(tmp_path, slots, task, match):
    with pytest.raises(ValueError, match=match):
        task_identity.evaluation_task_config(_checkpoint(tmp_path, slots), _config(), task)


@pytest.mark.parametrize("shape", [None, ["???"], [], [2, 8], [True], [0]])
def test_evaluation_refuses_unresolved_or_invalid_one_hot_width(tmp_path, shape):
    cfg = _config()
    cfg["policy"]["obs_specs"]["task_id"]["shape"] = shape
    with pytest.raises(ValueError, match="policy.obs_specs.task_id.shape"):
        task_identity.evaluation_task_config(_checkpoint(tmp_path, {"Lift": 5}), cfg, "Lift")


def test_eval_builder_strips_host_key_then_wraps_saved_identity(monkeypatch):
    from dex_rl.utils import env as env_utils

    cfg = _config()
    expected = {"task_index": 5, "max_num_tasks": 8}
    calls = []
    inner, wrapped = object(), object()

    def create(**kwargs):
        calls.append(kwargs)
        assert kwargs["obs_groups"] == {"obs": ["proprio"], "states": ["critic"]}
        return inner

    def wrap(env, groups, task_config, *, device, worker_id=None):
        assert env is inner and groups == cfg["obs_groups"] and task_config == expected and device == "cpu"
        assert worker_id == "eval"
        return wrapped

    monkeypatch.setattr(env_utils, "create_isaac_env", create)
    monkeypatch.setattr(task_identity, "wrap_task_id", wrap)
    args = SimpleNamespace(task="Lift", device="cpu", num_envs=2, seed=42)
    assert eval_policy._build_env(args, [], cfg, worker=None, task_config=expected) is wrapped
    assert len(calls) == 1
    assert cfg == _config()


def test_saved_identity_reaches_deterministic_evaluation_after_episode_resets(tmp_path, monkeypatch):
    from dex_rl.utils import env as env_utils
    from dex_rl.utils.evaluation import EvaluationRunner
    from dex_rl.utils.policy_runtime import PolicyRuntime

    class Environment:
        num_envs = 2

        def reset(self):
            return {"proprio": torch.zeros(2, 1)}, {}

        def step(self, actions):
            obs, _ = self.reset()
            return obs, actions[:, 0], torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}

    class Policy(torch.nn.Module):
        has_state = False
        is_recurrent = False
        deterministic_conditioning = True

        def set_deterministic_conditioning(self, deterministic):
            self.deterministic_conditioning = deterministic

        def predict(self, obs):
            assert not self.training and self.deterministic_conditioning
            assert obs["task_id"].shape == (2, 8)
            value = obs["task_id"] @ torch.arange(8.0).unsqueeze(1)
            return {"loc": value, "scale": torch.full_like(value, 1000.0)}

    monkeypatch.setattr(env_utils, "create_isaac_env", lambda **_kw: Environment())
    groups = _config()
    args = SimpleNamespace(task="Lift", device="cpu", num_envs=2, seed=42)
    cfg = task_identity.evaluation_task_config(_checkpoint(tmp_path, {"Reach": 2, "Lift": 5}), groups, "Lift")
    env = eval_policy._build_env(args, [], groups, worker=None, task_config=cfg)
    policy = Policy()
    runtime = PolicyRuntime(policy, device="cpu", num_envs=2, clip_observations=None, clip_actions=None)
    result = EvaluationRunner(runtime, env, num_envs=2, device="cpu").run(num_episodes=4)
    assert result.episode_returns == [5.0] * 4
    assert policy.training


def test_live_admitted_task_refusal_explains_checkpoint_limit(tmp_path):
    checkpoint = _checkpoint(tmp_path, {"Reach": 0})
    with pytest.raises(ValueError, match="admitted after launch"):
        task_identity.evaluation_task_config(checkpoint, _config(), "Lift")
