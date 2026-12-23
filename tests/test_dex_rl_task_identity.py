"""The host fills a declared ``task_id`` one-hot; undeclared schemas keep the env's native contract."""

from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from dex_rl.utils.env import EnvInfo, TrainingEnv

from dex_scale.rollouts.task_identity import TaskIDGymEnvWrapper, env_obs_groups, wrap_task_id


class _Environment(gym.Env):
    device = "cpu"
    num_envs = 2

    def __init__(self):
        # Per-env space (Isaac Lab's single_observation_space) and the batched observation_space it derives.
        self.single_observation_space = gym.spaces.Dict({
            "proprio": gym.spaces.Box(-np.inf, np.inf, (3,)),
            "critic": gym.spaces.Box(-np.inf, np.inf, (5,)),
        })
        self.observation_space = gym.spaces.Dict({
            "proprio": gym.spaces.Box(-np.inf, np.inf, (2, 3)),
            "critic": gym.spaces.Box(-np.inf, np.inf, (2, 5)),
        })
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (1,))
        self.action_space = self.single_action_space

    def reset(self, seed=None, options=None):
        return {"proprio": torch.ones(2, 3), "critic": torch.ones(2, 5)}, {}

    def step(self, actions):
        obs = {"proprio": torch.full((2, 3), 2.0), "critic": torch.full((2, 5), 3.0)}
        info = {"final_obs": {"proprio": torch.zeros(2, 3), "critic": torch.zeros(2, 5)}}
        return obs, torch.ones(2), torch.tensor([False, True]), torch.tensor([True, False]), info


DECLARED = {"obs": ["proprio", "task_id"], "states": ["critic"]}


def test_declared_task_id_is_added_to_observations_spaces_and_env_info():
    # The env is built from the groups without the host key, as the rollout does; the wrapper re-declares it.
    assert env_obs_groups(DECLARED) == {"obs": ["proprio"], "states": ["critic"]}
    env = wrap_task_id(TrainingEnv(_Environment(), obs_groups=env_obs_groups(DECLARED)), DECLARED,
                               {"max_num_tasks": 3, "task_index": 1}, device="cpu")
    assert isinstance(env, TaskIDGymEnvWrapper)
    assert env.obs_groups == DECLARED and env.env.obs_groups == {"obs": ["proprio"], "states": ["critic"]}
    expected = torch.tensor([[0.0, 1.0, 0.0]] * 2)
    obs, _ = env.reset()
    torch.testing.assert_close(obs["task_id"], expected)
    torch.testing.assert_close(obs["proprio"], torch.ones(2, 3))
    obs, reward, terminated, truncated, info = env.step(torch.zeros(2, 1))
    torch.testing.assert_close(obs["task_id"], expected)
    torch.testing.assert_close(reward, torch.ones(2))
    torch.testing.assert_close(env.critic_obs, torch.full((2, 5), 3.0))
    torch.testing.assert_close(info["final_obs"]["task_id"], expected)
    info_env = EnvInfo.from_env(env, obs_groups=env.obs_groups)
    assert info_env.obs_space_shapes["task_id"] == (3,)
    assert (info_env.obs_dim, info_env.action_dim, info_env.critic_obs_dim) == (6, 1, 5)
    assert env.unwrapped.observation_space["task_id"].shape == (2, 3)
    assert env.unwrapped.single_observation_space["task_id"].shape == (3,)


def test_undeclared_schema_still_gets_the_one_hot_but_dims_follow_the_declaration():
    # Same semantics as the rl_games TaskIDEnvWrapper: multi-task => the key is present; an undeclared policy ignores it.
    groups = {"obs": ["proprio"], "states": ["critic"]}
    assert env_obs_groups(groups) is groups
    env = wrap_task_id(TrainingEnv(_Environment(), obs_groups=groups), groups, {"max_num_tasks": 3, "task_index": 1},
                       device="cpu")
    obs, _ = env.reset()
    assert set(obs) == {"proprio", "task_id"}
    info = EnvInfo.from_env(env, obs_groups=env.obs_groups)
    assert (info.obs_dim, info.action_dim, info.critic_obs_dim) == (3, 1, 5)


def test_single_task_rollout_is_returned_unchanged():
    groups = {"obs": ["proprio"], "states": ["critic"]}
    inner = TrainingEnv(_Environment(), obs_groups=groups)
    assert wrap_task_id(inner, groups, {"max_num_tasks": 0}, device="cpu") is inner
    assert wrap_task_id(inner, groups, {"max_num_tasks": 3, "task_index": -1}, device="cpu") is inner
    with pytest.raises(ValueError, match="must be in"):
        TaskIDGymEnvWrapper(inner, 3, 3, device="cpu", obs_groups=groups)


def test_declared_critic_task_id_is_appended_last_to_critic_obs():
    groups = {"obs": ["proprio", "task_id"], "states": ["critic", "task_id"]}
    assert env_obs_groups(groups) == {"obs": ["proprio"], "states": ["critic"]}
    env = wrap_task_id(TrainingEnv(_Environment(), obs_groups=env_obs_groups(groups)), groups,
                       {"max_num_tasks": 3, "task_index": 2}, device="cpu")
    env.reset()
    env.step(torch.zeros(2, 1))
    critic = env.critic_obs
    assert critic.shape == (2, 8)
    torch.testing.assert_close(critic[:, :5], torch.full((2, 5), 3.0))
    torch.testing.assert_close(critic[:, 5:], torch.tensor([[0.0, 0.0, 1.0]] * 2))
    info = EnvInfo.from_env(env, obs_groups=env.obs_groups)
    assert (info.obs_dim, info.critic_obs_dim) == (6, 8)
    with pytest.raises(ValueError, match="last entry"):
        wrap_task_id(TrainingEnv(_Environment(), obs_groups={"obs": ["proprio"], "states": ["critic"]}),
                     {"obs": ["proprio"], "states": ["task_id", "critic"]}, {"max_num_tasks": 3, "task_index": 0},
                     device="cpu")


def test_wrapper_reads_num_envs_through_gymnasium_wrappers():
    # gym.make-style wrappers between the Isaac env and TrainingEnv do not forward num_envs (the 10:36 relaunch died on it).
    inner = gym.wrappers.OrderEnforcing(_Environment())
    env = wrap_task_id(TrainingEnv(inner, obs_groups={"obs": ["proprio"], "states": ["critic"]}),
                       {"obs": ["proprio", "task_id"], "states": ["critic"]}, {"max_num_tasks": 2, "task_index": 1}, device="cpu")
    obs, _ = env.reset()
    assert obs["task_id"].shape == (2, 2)


def test_private_critic_split_is_not_forwarded():
    # The rollout's terminal bootstrap once read env._critic_obs and got the bare 692-wide split (10:54 reach wave).
    env = wrap_task_id(TrainingEnv(_Environment(), obs_groups={"obs": ["proprio"], "states": ["critic"]}),
                       {"obs": ["proprio", "task_id"], "states": ["critic", "task_id"]}, {"max_num_tasks": 2, "task_index": 0}, device="cpu")
    env.reset()
    assert env.critic_obs.shape == (2, 7)
    with pytest.raises(AttributeError):
        env._critic_obs


class _CadenceEnvironment(_Environment):
    def __init__(self):
        super().__init__()
        self.controls = 0
        self.policy_requests = []
        self.key_requests = []
        self.camera_requests = []
        self.policy_required = False
        self.keys = ()
        self.single_observation_space["teacher"] = gym.spaces.Box(-np.inf, np.inf, (5,))
        self.observation_space["teacher"] = gym.spaces.Box(-np.inf, np.inf, (2, 5))
        self.obs = {"proprio": torch.zeros(2, 3), "critic": torch.zeros(2, 5), "teacher": torch.zeros(2, 5)}

    def request_policy_observation(self, required):
        self.policy_requests.append(required)
        self.policy_required = required

    def request_observation_keys(self, keys, *, camera):
        unknown = set(keys) - self.obs.keys()
        if unknown:
            raise ValueError(f"Undeclared selective observation keys: {sorted(unknown)}")
        self.key_requests.append((keys, camera))
        self.keys = keys

    def request_camera_observation(self, required):
        self.camera_requests.append(required)

    def reset(self, seed=None, options=None):
        return self.obs, {}

    def step(self, actions):
        self.controls += 1
        if self.policy_required:
            self.obs["proprio"].fill_(self.controls)
        self.obs["critic"].fill_(self.controls)
        if "teacher" in self.keys:
            self.obs["teacher"].fill_(self.controls)
        return self.obs, torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("task_id", [False, True])
def test_task_identity_preserves_executor_student_and_teacher_cadence(chunk_size, task_id):
    from dex_rl.collectors.action_chunks import ActionChunkExecutor

    from tests.test_dex_rl_regression import _RecordingRolloutPolicy

    raw = _CadenceEnvironment()
    groups = {"obs": ["proprio", "teacher", "task_id"], "states": ["critic"]}
    env = TrainingEnv(raw, obs_groups=env_obs_groups(groups))
    if task_id:
        env = TaskIDGymEnvWrapper(env, 1, 3, device="cpu", obs_groups=groups)

    class TeacherPolicy(_RecordingRolloutPolicy):
        discount = 0.9

        def observation_keys_after_step(self, completed_steps):
            return ("teacher", "task_id") if task_id else ("teacher",)

        def after_chunk_step(self, completed_steps, obs, critic, *args):
            # Teacher inputs stay current between student decisions.
            torch.testing.assert_close(obs["teacher"], torch.full((2, 5), float(completed_steps)))

    TeacherPolicy.action_chunk_size = chunk_size
    policy = TeacherPolicy(2)
    obs, _ = env.reset()
    record = policy.act(obs)
    if chunk_size > 1:
        record.action = torch.zeros(2, chunk_size, 2)
    executor = ActionChunkExecutor(env, policy, lambda obs: (obs, env.critic_obs), discount=0.9)
    reached = []
    executor.execute(record, lambda step: reached.append((step.obs["proprio"].clone(), step.obs["teacher"].clone())))
    assert raw.policy_requests == [False] * (chunk_size - 1) + [True]
    assert raw.key_requests == [(("teacher",), False)] * chunk_size
    for index, (student, teacher) in enumerate(reached, start=1):
        torch.testing.assert_close(teacher, torch.full((2, 5), float(index)))
        torch.testing.assert_close(student, torch.full((2, 3), float(chunk_size if index == chunk_size else 0)))


@pytest.mark.parametrize("policy", [False, True])
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("camera", [False, True])
def test_task_identity_preserves_only_supported_cadence_capabilities(policy, selective, camera):
    from dex_rl.core.vec_env import CameraObservationCadence, PolicyObservationCadence, SelectiveObservationCadence

    inner = SimpleNamespace(num_envs=2)
    capabilities = (
        (policy, PolicyObservationCadence, "request_policy_observation"),
        (selective, SelectiveObservationCadence, "request_observation_keys"),
        (camera, CameraObservationCadence, "request_camera_observation"),
    )
    for supported, _, name in capabilities:
        if supported:
            setattr(inner, name, lambda *args, **kwargs: None)
    env = TaskIDGymEnvWrapper(inner, 1, 3, device="cpu")
    for supported, protocol, _ in capabilities:
        assert isinstance(env, protocol) == supported


def test_task_identity_preserves_evaluation_camera_capability():
    from dex_rl.utils.evaluation import EvaluationRunner
    from dex_rl.utils.policy_runtime import PolicyRuntime, RuntimePolicy

    raw = _CadenceEnvironment()
    env = TaskIDGymEnvWrapper(TrainingEnv(raw, obs_groups=env_obs_groups(DECLARED)),
                             1, 3, device="cpu", obs_groups=DECLARED)
    # Construction alone validates the camera capability; the policy never runs.
    policy = mock.create_autospec(RuntimePolicy, instance=True)
    runtime = PolicyRuntime(policy, device="cpu", num_envs=2, clip_observations=None, clip_actions=None)
    EvaluationRunner(runtime, env, num_envs=2, device="cpu", camera_observation_steps=1)
    assert raw.camera_requests == [False]


@pytest.mark.parametrize("host_key", ["task_id", "task_identity"])
@pytest.mark.parametrize("camera", [False, True])
def test_selective_requests_consume_only_wrapper_owned_key(host_key, camera):
    calls = []
    inner = SimpleNamespace(num_envs=2, request_observation_keys=lambda keys, *, camera: calls.append((keys, camera)))
    env = TaskIDGymEnvWrapper(inner, 1, 3, device="cpu", key=host_key)
    native = ("camera_state", "teacher_state")
    env.request_observation_keys(native, camera=camera)
    assert calls[-1][0] is native
    env.request_observation_keys((host_key, "teacher_state"), camera=camera)
    assert calls[-1] == (("teacher_state",), camera)
    env.request_observation_keys((host_key,), camera=camera)
    assert calls[-1] == ((), camera)
