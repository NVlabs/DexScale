"""Diagnostic declaration, collection and physical-step profiling contracts."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts.episode import control_info_tensor_specs, counted_info_tensor_specs
from tests.test_dex_rl_regression import TestFillBufferKeepsResetInfo as _FillBufferFixture
from tests.test_dex_rl_regression import _RecordingRolloutPolicy, _ResetInfoEnv


def test_diagnostic_extraction_requires_environment_count() -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout

    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.config = {}
    rollout.device = "cpu"
    with pytest.raises(KeyError, match="envs_per_rollout"):
        rollout._extract_info_for_buffer({"metric": 1.0}, {"metric": {"is_scalar_aggregate": True}})


@pytest.mark.parametrize("reverse", [False, True])
def test_generated_control_counter_refuses_declared_metric_collision(reverse: bool) -> None:
    names = ["metric", "metric/contributed_controls"]
    if reverse:
        names.reverse()
    declared = {name: {"shape": (), "dtype": "float32", "is_scalar_aggregate": False} for name in names}
    with pytest.raises(ValueError, match="Metric count name collides.*metric/contributed_controls"):
        control_info_tensor_specs(declared)


@pytest.mark.parametrize("name", ["info_level", "sensor_info_value", "sensor/info_level"])
@pytest.mark.parametrize(("chunk_size", "scalar", "expected_count", "expected_mean"), [
    (1, False, None, None),
    (1, True, 1, 5.0),
    (4, False, 2, 4.0),
    (4, True, 1, 5.0),
])
def test_info_substrings_remain_part_of_metric_identity(
    name: str, chunk_size: int, scalar: bool, expected_count: int | None, expected_mean: float | None,
) -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout

    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.config = {"envs_per_rollout": 3}
    rollout.device = "cpu"
    rollout._task_metric_sources = ()
    declared = {name: {"shape": (), "dtype": "float32", "is_scalar_aggregate": scalar}}
    schema = counted_info_tensor_specs(declared) if chunk_size == 1 else control_info_tensor_specs(declared)
    rollout.info_tensor_specs = schema
    rollout.init_scalar_aggregates(schema, 1)
    value = torch.tensor(5.0) if scalar else torch.tensor([2.0, 4.0, 6.0])
    if "/" in name:
        parent, child = name.split("/", 1)
        infos = {parent: {child: value}}
    else:
        infos = {name: value}
    output = rollout.process_info_tensors_for_buffer(
        infos, 0, {}, accumulate_scalars=chunk_size > 1,
        valid=None if chunk_size == 1 else torch.tensor([True, False, True]),
    )
    if expected_count is None:
        assert output[f"info_{name}"] is value
        return
    # Aggregate fields must never enter a per-slot write: their storage has no env axis.
    assert output == {}
    rollout.stage_scalar_counts()
    denominator = schema[name]["report_as"]["divide_by"]
    total = rollout.local_scalar_aggregates[name][0]
    count = rollout.local_scalar_aggregates[denominator][0]
    assert count == expected_count
    assert total / count == expected_mean


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("debug_enabled", [False, True])
def test_debug_nvtx_encloses_each_physical_step_only(
    chunk_size: int, debug_enabled: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dex_scale.rollouts.dex_rl as rollout_module

    ranges = []
    physical_steps = []
    active = []

    @contextmanager
    def record_range(name: str, debug_only: bool = False):
        active.append(name)
        ranges.append(name)
        yield
        active.pop()

    monkeypatch.setattr(rollout_module, "is_debug_enabled", lambda: debug_enabled)
    monkeypatch.setattr(rollout_module, "nvtx_range", record_range)
    env = _ResetInfoEnv(2, {})
    original_step = env.step

    def step(action):
        assert active == (["env_step"] if debug_enabled else [])
        physical_steps.append(action)
        return original_step(action)

    env.step = step
    class ChunkPolicy(_RecordingRolloutPolicy):
        discount = 0.9

        def act(self, obs, critic_obs=None):
            record = super().act(obs, critic_obs)
            if chunk_size > 1:
                record.action = torch.zeros(2, chunk_size, 2)
            return record

        def after_chunk_step(self, *args):
            pass

    ChunkPolicy.action_chunk_size = chunk_size
    policy = ChunkPolicy(2)
    rollout = _FillBufferFixture()._make_rollout(env, policy)
    observe = rollout._observe_control_step

    def observe_outside_range(control):
        assert not active
        observe(control)

    rollout._observe_control_step = observe_outside_range
    rollout.fill_buffer(0, 2)
    assert len(physical_steps) == chunk_size
    assert ranges.count("env_step") == (chunk_size if debug_enabled else 0)
    assert env.observation_requests == [False] * (chunk_size - 1) + [True]
    if not debug_enabled:
        assert rollout._chunk_executor.env is env


@pytest.mark.parametrize("policy_cadence", [False, True])
@pytest.mark.parametrize("selective_cadence", [False, True])
def test_profile_adapter_preserves_optional_capabilities(policy_cadence: bool, selective_cadence: bool) -> None:
    from dex_rl.core.vec_env import PolicyObservationCadence, SelectiveObservationCadence

    from dex_scale.rollouts.dex_rl import _ProfiledControlEnv

    env = SimpleNamespace(reset=lambda: None, step=lambda actions: None)
    if policy_cadence:
        env.request_policy_observation = lambda required: None
    if selective_cadence:
        env.request_observation_keys = lambda keys, *, camera: None
    profiled = _ProfiledControlEnv(env)
    assert isinstance(profiled, PolicyObservationCadence) == policy_cadence
    assert isinstance(profiled, SelectiveObservationCadence) == selective_cadence
    if policy_cadence:
        assert profiled.request_policy_observation is env.request_policy_observation
    if selective_cadence:
        assert profiled.request_observation_keys is env.request_observation_keys


def test_reused_collection_dict_does_not_change_previous_writes_or_keep_absent_fields() -> None:
    env = _ResetInfoEnv(2, {})
    policy = _RecordingRolloutPolicy(2)
    policy.decision_horizon = 2
    rollout = _FillBufferFixture()._make_rollout(env, policy)
    rollout.info_tensor_specs = {"metric": {"is_scalar_aggregate": False}}
    rollout.init_scalar_aggregates({
        name: {"dtype": "float64", "is_scalar_aggregate": True}
        for name in ("ep_return_sum", "ep_length_sum", "ep_count")
    }, 2)
    collection = rollout._collection_info
    original_step = env.step
    infos = iter(({"metric": torch.tensor([3.0, 5.0])}, {}))

    def step(action):
        return (*original_step(action)[:-1], next(infos))

    env.step = step
    rollout.fill_buffer(0, 2)
    first, second = rollout.storage.add_post_step.call_args_list
    torch.testing.assert_close(first.kwargs["info_metric"], torch.tensor([3.0, 5.0]))
    assert "info_metric" not in second.kwargs
    assert rollout._collection_info is collection


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("critic_mode", ["asymmetric", "learner_only", "absent"])
def test_reached_critic_view_is_reused_for_decisions_and_bootstrap(
    chunk_size: int, critic_mode: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_scale.rollouts.episode import episode_info_tensor_specs
    from dex_scale.rollouts.task_identity import TaskIDGymEnvWrapper

    env = _ResetInfoEnv(2, {})
    env.num_envs = 2
    if critic_mode != "absent":
        env.critic_obs = torch.zeros(2, 1)
    physical_steps = 0
    control_views = []

    def step(action):
        nonlocal physical_steps
        physical_steps += 1
        assert action.shape == (2, 2)
        done = torch.tensor([physical_steps == 1, False])
        if env.critic_obs is not None:
            env.critic_obs.fill_(physical_steps)
            env.critic_obs[done] = -100  # The reached observation is already auto-reset.
            control_views.append(env.critic_obs.clone())
        return env._obs, torch.zeros(2), done, torch.zeros(2, dtype=torch.bool), {}

    env.step = step
    wrapped = TaskIDGymEnvWrapper(
        env, 1, 2, device="cpu", obs_groups={"obs": ["obs"], "states": ["state", "task_id"]},
    )
    accesses = 0
    critic_property = TaskIDGymEnvWrapper.critic_obs.fget

    def critic_view(instance):
        nonlocal accesses
        accesses += 1
        return critic_property(instance)

    monkeypatch.setattr(TaskIDGymEnvWrapper, "critic_obs", property(critic_view))
    decisions, bootstraps, stored = [], [], []

    class Policy(_RecordingRolloutPolicy):
        discount = 0.9
        decision_horizon = 3

        def act(self, obs, critic_obs=None):
            decisions.append(None if critic_obs is None else critic_obs.clone())
            record = super().act(obs, critic_obs)
            if chunk_size > 1:
                record.action = torch.zeros(2, chunk_size, 2)
            if critic_obs is not None:
                record.extras["critic_obs"] = critic_obs
            return record

        def after_chunk_step(self, *args):
            pass

        def estimate_value(self, obs, critic_obs):
            bootstraps.append(None if critic_obs is None else critic_obs.clone())
            return torch.zeros(2)

    Policy.action_chunk_size = chunk_size
    policy = Policy(2)
    policy.critic = object() if critic_mode == "asymmetric" else None
    rollout = _FillBufferFixture()._make_rollout(wrapped, policy)
    rollout.init_scalar_aggregates(episode_info_tensor_specs(), 3)
    rollout.storage.extra_tensor_names.return_value = ["critic_obs", "terminal_value"]

    def store_pre_step(**fields):
        critic = fields.get("critic_obs")
        stored.append(None if critic is None else critic.clone())

    rollout.storage.add_pre_step.side_effect = store_pre_step
    rollout.fill_buffer(0, 2)
    rollout.fill_buffer(0, 2)

    assert physical_steps == 6 * chunk_size
    # Bound packing work while allowing an implementation to reuse more views.
    assert accesses <= 2 + physical_steps  # At most one initial view per horizon, then one per control.
    for index, (decision, prewritten) in enumerate(zip(decisions, stored, strict=True)):
        if critic_mode == "absent":
            assert decision is None and prewritten is None
            continue
        expected_state = torch.zeros(2, 1) if index == 0 else control_views[index * chunk_size - 1]
        torch.testing.assert_close(decision[:, :1], expected_state)
        torch.testing.assert_close(decision[:, 1:], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
        torch.testing.assert_close(prewritten, decision)
    for horizon, bootstrap in enumerate(bootstraps, 1):
        if critic_mode == "asymmetric":
            torch.testing.assert_close(bootstrap[:, :1], control_views[horizon * 3 * chunk_size - 1])
        else:
            assert bootstrap is None
