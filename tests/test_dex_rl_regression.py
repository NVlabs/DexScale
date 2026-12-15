"""Regression tests for bugs hit during the dex_rl integration cleanup.

Each test name references the symptom that originally surfaced, so the
test purpose is greppable when the same kind of bug shows up again.
The tests are deliberately small and decoupled from Isaac Sim — they
exercise the dex_scale-side glue logic that wraps dex_rl.
"""
from __future__ import annotations

from collections import namedtuple
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
import torch

if TYPE_CHECKING:
    from dex_scale.rollouts.dex_rl import DexRLRollout


def test_attaching_storage_checks_declared_decision_horizon() -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout

    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    rollout.rollout_policy = SimpleNamespace(decision_horizon=4)
    rollout.storage = SimpleNamespace(config=SimpleNamespace(
        timesteps=8, input_shape=(3,), output_shape=(2,), trailing_steps={}, extra_tensors=[],
    ))
    with pytest.raises(ValueError, match="policy decision_horizon=4"):
        rollout._check_storage_schema(rollout.storage)


@pytest.mark.parametrize("policy_shape,storage_shape", [
    ((2,), (1, 2)), ((4, 2), (2, 4)), ((4, 2), (3, 2)),
])
def test_initial_storage_attachment_rejects_wrong_action_event(
    policy_shape: tuple[int, ...], storage_shape: tuple[int, ...],
) -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout

    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    rollout.rollout_policy = SimpleNamespace(
        decision_horizon=4,
        policy=SimpleNamespace(predict_bus_specs={"action": SimpleNamespace(shape=policy_shape)}),
    )
    storage = SimpleNamespace(config=SimpleNamespace(
        timesteps=4, input_shape=(3,), output_shape=storage_shape,
        trailing_steps={}, extra_tensors=[],
    ))
    with pytest.raises(ValueError, match="action shape.*policy action shape"):
        rollout._check_storage_schema(storage)


# ---------------------------------------------------------------------------
# _str_to_dtype — silent fallback caused the bool-mask IPC bug
# (RuntimeError: Trying to resize storage that is not resizable)
# ---------------------------------------------------------------------------


class TestStrToDtype:
    """``SharedPolicy._str_to_dtype`` must return the real dtype or raise.

    Original symptom: ``"torch.bool"`` fell through a hard-coded map,
    defaulted to ``torch.float32``, and the receiver allocated 4 bytes
    per element for a storage actually sized at 1 byte/element →
    ``Trying to resize storage that is not resizable`` on
    ``tensor.set_(storage, 0, shape)``.
    """

    def test_resolves_common_dtypes(self):
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        cases = {
            "torch.float32": torch.float32,
            "torch.float64": torch.float64,
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.int32":   torch.int32,
            "torch.int64":   torch.int64,
            "torch.uint8":   torch.uint8,
            "torch.bool":    torch.bool,
        }
        for s, expected in cases.items():
            assert SharedPolicy._str_to_dtype(s) is expected

    def test_raises_on_unknown_dtype(self):
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        with pytest.raises(ValueError, match="Unknown dtype"):
            SharedPolicy._str_to_dtype("torch.not_a_dtype")

    def test_raises_on_non_dtype_attribute(self):
        """``torch.nn`` exists as an attribute but isn't a dtype — must raise."""
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        with pytest.raises(ValueError, match="Unknown dtype"):
            SharedPolicy._str_to_dtype("torch.nn")


# ---------------------------------------------------------------------------
# DexRLRollout._build_obs_metadata — primary-key picking
# ---------------------------------------------------------------------------


# Lightweight EnvInfo stand-in: only the fields _build_obs_metadata reads.
# Avoids importing dex_rl (and through it, Isaac Sim).
_FakeEnvInfo = namedtuple(
    "_FakeEnvInfo", ["obs_dim", "obs_groups", "obs_space_shapes"],
)


class TestBuildObsMetadata:
    """``DexRLRollout._build_obs_metadata`` translates ``EnvInfo`` → dex_scale
    obs metadata. Filters the per-key shape map to ``obs_groups['obs']``
    so the buffer's primary key is one the rollout actually writes.

    Original symptoms:
      - ``KeyError: 'proprio'`` — primary picked from full
        ``obs_space_shapes`` was a key the runtime obs didn't contain.
      - dim mismatch 209 vs 365 — auto-detected obs_groups disagreed
        with the YAML's obs_groups used to build the policy.
    """

    def _builder(self):
        # Lazy import — avoids forcing Isaac Sim resolution at collection time.
        from dex_scale.rollouts.dex_rl import DexRLRollout
        return DexRLRollout._build_obs_metadata

    def test_filters_to_obs_groups_obs_keys(self):
        """``proprio`` exists in obs_space_shapes but NOT in
        obs_groups['obs'] → must not be selected as primary.
        """
        info = _FakeEnvInfo(
            obs_dim=209,
            obs_groups={
                "obs":     ["img_left", "proprio_noisy"],
                "states":  ["proprio", "object_state"],   # state-only keys
                "teacher": ["proprio_noisy"],
            },
            obs_space_shapes={
                "img_left":      (3, 120, 160),  # 57600 — big
                "proprio_noisy": (76,),
                "proprio":       (76,),           # teacher-only — NOT in obs
                "object_state":  (13,),           # states-only — NOT in obs
            },
        )
        obs_shape, meta = self._builder()(info)
        assert meta["is_dict"] is True
        # Primary key must be drawn from obs_groups['obs'] only.
        assert meta["first_key"] == "img_left"
        assert set(meta["keys"]) == {"img_left", "proprio_noisy"}
        assert "proprio" not in meta["keys"]
        assert "object_state" not in meta["keys"]
        assert obs_shape == (3, 120, 160)

    def test_picks_largest_among_actor_keys(self):
        """Multiple actor keys: pick the one with largest product."""
        info = _FakeEnvInfo(
            obs_dim=0,
            obs_groups={"obs": ["a", "b", "c"]},
            obs_space_shapes={
                "a": (10,),       # 10
                "b": (3, 120, 160),  # 57600 ← winner
                "c": (76,),       # 76
            },
        )
        _, meta = self._builder()(info)
        assert meta["first_key"] == "b"

    def test_single_actor_key_collapses_to_flat(self):
        """One actor key: obs_shape is that key's shape, is_dict=False."""
        info = _FakeEnvInfo(
            obs_dim=76,
            obs_groups={"obs": ["proprio"]},
            obs_space_shapes={"proprio": (76,)},
        )
        obs_shape, meta = self._builder()(info)
        assert meta["is_dict"] is False
        assert meta["keys"] == {}
        assert obs_shape == (76,)

    def test_no_obs_groups_uses_all_shapes(self):
        """When obs_groups is missing, fall back to all probed shapes."""
        info = _FakeEnvInfo(
            obs_dim=0,
            obs_groups=None,
            obs_space_shapes={"a": (10,), "b": (50,)},
        )
        _, meta = self._builder()(info)
        # Both keys eligible — picks the largest.
        assert meta["is_dict"] is True
        assert meta["first_key"] == "b"

    def test_empty_obs_space_shapes_falls_back_to_obs_dim(self):
        """Flat-obs env with no per-key shapes — use info.obs_dim."""
        info = _FakeEnvInfo(
            obs_dim=27,
            obs_groups={"obs": ["obs"]},
            obs_space_shapes={},
        )
        obs_shape, meta = self._builder()(info)
        assert meta["is_dict"] is False
        assert obs_shape == (27,)


# ---------------------------------------------------------------------------
# _lift_variant_keys — dispatch knobs must move from config_overrides
# onto self.config, leaving unrecognised tokens alone for the YAML
# override pipeline.
# ---------------------------------------------------------------------------


class TestLiftDispatchKeys:
    """Symptom: ``self.config.get('algorithm')`` returned None even when
    ``task_args = {"algorithm": "dagger"}`` — the token landed in
    ``config_overrides`` and the agent never read it.
    """

    def _make_class(self, variant_keys):
        from dex_scale.learners.base import Learner

        class _Probe(Learner):
            pass

        _Probe.variant_keys = frozenset(variant_keys)
        return _Probe

    def test_lifts_known_keys_onto_config(self):
        cls = self._make_class({"algorithm", "teacher_ckpt"})
        config = {
            "config_overrides": [
                "algorithm=dagger",
                "teacher_ckpt=/path/to.pth",
                "algo_cfg.optimizer.lr=1e-4",
                "env.start_at_max_adr=true",
            ],
        }
        cls._lift_variant_keys(config)
        assert config["algorithm"] == "dagger"
        assert config["teacher_ckpt"] == "/path/to.pth"
        assert config["config_overrides"] == [
            "algo_cfg.optimizer.lr=1e-4",
            "env.start_at_max_adr=true",
        ]

    def test_leaves_unknown_keys_in_overrides(self):
        cls = self._make_class({"algorithm"})
        config = {"config_overrides": ["bogus_key=42", "algo_cfg.optimizer.lr=1e-4"]}
        cls._lift_variant_keys(config)
        assert "bogus_key" not in config
        assert config["config_overrides"] == [
            "bogus_key=42", "algo_cfg.optimizer.lr=1e-4",
        ]

    def test_idempotent(self):
        cls = self._make_class({"algorithm"})
        config = {"config_overrides": ["algorithm=ppo", "env.x=1"]}
        cls._lift_variant_keys(config)
        cls._lift_variant_keys(config)  # second call: no-op
        assert config["algorithm"] == "ppo"
        assert config["config_overrides"] == ["env.x=1"]

    def test_empty_variant_keys_is_noop(self):
        cls = self._make_class(set())
        original = ["algorithm=ppo", "algo_cfg.optimizer.lr=1e-4"]
        config = {"config_overrides": list(original)}
        cls._lift_variant_keys(config)
        assert "algorithm" not in config
        assert config["config_overrides"] == original

    def test_handles_token_without_equals(self):
        """Bare tokens with no ``=`` shouldn't crash; stay in overrides."""
        cls = self._make_class({"algorithm"})
        config = {"config_overrides": ["--flag", "algorithm=dagger"]}
        cls._lift_variant_keys(config)
        assert config["algorithm"] == "dagger"
        assert config["config_overrides"] == ["--flag"]


# ---------------------------------------------------------------------------
# Memory helpers — used for the startup-size summary
# ---------------------------------------------------------------------------


class TestMemoryHelpers:
    def test_model_bytes_counts_params_and_buffers(self):
        from dex_scale.utils.memory import model_bytes

        m = torch.nn.Sequential(
            torch.nn.Linear(4, 8),   # 4*8 + 8 = 40 params (float32 = 160 bytes)
        )
        m.register_buffer("buf", torch.zeros(10, dtype=torch.float32))  # 40 bytes

        expected = 40 * 4 + 10 * 4  # 160 + 40 = 200
        assert model_bytes(m) == expected

    def test_model_bytes_respects_dtype(self):
        """A bool buffer is 1 byte/element, not 4."""
        from dex_scale.utils.memory import model_bytes

        m = torch.nn.Module()
        m.register_buffer("mask", torch.zeros(100, dtype=torch.bool))  # 100 bytes
        assert model_bytes(m) == 100

    def test_optimizer_bytes_zero_before_first_step(self):
        from dex_scale.utils.memory import optimizer_bytes
        p = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(p.parameters(), lr=1e-3)
        # State is empty until the first step() — fine; report 0.
        assert optimizer_bytes(opt) == 0

    def test_optimizer_bytes_none_safe(self):
        from dex_scale.utils.memory import optimizer_bytes
        assert optimizer_bytes(None) == 0

    def test_optimizer_bytes_after_step(self):
        from dex_scale.utils.memory import optimizer_bytes
        p = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(p.parameters(), lr=1e-3)
        # One fake step so Adam materialises exp_avg / exp_avg_sq.
        x = torch.randn(2, 4)
        loss = p(x).sum()
        loss.backward()
        opt.step()
        # Adam state ≈ 2x params: exp_avg + exp_avg_sq, plus step counter
        # which can be a 0-d tensor. We just need a positive value here.
        assert optimizer_bytes(opt) > 0

    def test_fmt_mb_basic(self):
        from dex_scale.utils.memory import fmt_mb
        assert fmt_mb(1024 * 1024) == "1.0 MB"
        assert fmt_mb(0) == "0.0 MB"


# ---------------------------------------------------------------------------
# DexRLRollout.fill_buffer — reset info must reach the first observe_step
# ---------------------------------------------------------------------------


class _ResetInfoEnv:
    """Env stand-in: ``reset()`` returns aux_info alongside obs, as
    ``DexProgramEnv`` does; ``step()`` returns an empty info so the two are
    distinguishable."""

    def __init__(self, num_envs: int, reset_info: dict[str, dict[str, torch.Tensor]]) -> None:
        self._num_envs = num_envs
        self._obs = {"obs": torch.zeros(num_envs, 4)}
        self.reset_info = reset_info
        self.critic_obs = None
        self.observation_requests: list[bool] = []

    def request_policy_observation(self, required: bool) -> None:
        self.observation_requests.append(required)

    def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
        return self._obs, self.reset_info

    def step(
        self, action: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        n = self._num_envs
        not_done = torch.zeros(n, dtype=torch.bool)
        return self._obs, torch.zeros(n), not_done, not_done, {}


class _RecordingRolloutPolicy:
    """``RolloutPolicy`` stand-in exposing only what ``fill_buffer`` calls;
    keeps every ``observe_step`` argument in order."""

    critic = None
    reward_statistics = None
    action_chunk_size = 1
    decision_horizon = 1
    decision_seq_length = 1
    decision_snapshot_stride = 1
    discount = None

    def __init__(self, num_envs: int) -> None:
        self._num_envs = num_envs
        action_shape = (2,) if self.action_chunk_size == 1 else (self.action_chunk_size, 2)
        self.aux_target_shapes = {}
        self.policy = SimpleNamespace(
            predict_bus_specs={
                "action": SimpleNamespace(shape=action_shape),
            },
            is_recurrent=False,
            action_head=SimpleNamespace(
                predict_outputs={},
                dist_param_specs=(),
                action_log_prob_from_params=self._action_log_prob,
            ),
        )
        self.observed: list[dict[str, dict[str, torch.Tensor]] | None] = []
        self.last_obs: dict[str, torch.Tensor] | None = None

    def _action_log_prob(
        self,
        params: dict[str, torch.Tensor],
        action: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        self.valid_mask = valid.clone()
        return torch.zeros(self._num_envs)

    def snapshot_rnn_state(self) -> None:
        pass

    def capture_rnn_state(self) -> dict[str, torch.Tensor]:
        return {}

    def observe_step(self, info: dict[str, dict[str, torch.Tensor]] | None) -> None:
        self.observed.append(info)

    def transform_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return obs

    def act(self, obs: dict[str, torch.Tensor], critic_obs: dict[str, torch.Tensor] | None = None) -> SimpleNamespace:
        self.last_obs = obs
        n = self._num_envs
        return SimpleNamespace(
            action=torch.zeros(n, 2),
            value=torch.zeros(n),
            log_prob=torch.zeros(n),
            extras={},
        )

    def is_observed_aux_key(self, key: str) -> bool:
        return True

    def needs_observation_after_step(self, completed_steps: int) -> bool:
        return completed_steps == self.action_chunk_size

    def observation_keys_after_step(self, completed_steps: int) -> tuple[str, ...]:
        return ()

    def needs_camera_after_step(self, completed_steps: int) -> bool:
        return False

    def reset(self, dones: torch.Tensor) -> None:
        pass

    def estimate_value(self, obs: dict[str, torch.Tensor], critic_obs: dict[str, torch.Tensor] | None) -> torch.Tensor:
        return torch.zeros(self._num_envs)


class TestFillBufferKeepsResetInfo:
    """``fill_buffer`` must hand the reset frame's info to the first
    ``observe_step``: the DAgger image-augmentation transform reads its
    depth masks from ``aux_info``, and ``_last_info`` is otherwise only
    assigned after ``env.step`` — so a worker's very first ``observe_step``
    saw ``None``.

    Original symptom: frame 0 of every worker silently skipped background
    replacement (and errors once the mask is required).
    """

    def _make_rollout(self, env: _ResetInfoEnv, policy: _RecordingRolloutPolicy) -> DexRLRollout:
        # Lazy import — avoids forcing Isaac Sim resolution at collection time.
        from dex_scale.replay_buffers import SharedGPUStorage
        from dex_scale.rollouts.dex_rl import DexRLRollout
        from dex_scale.rollouts.episode import episode_info_tensor_specs

        rollout = DexRLRollout({"task": "stub", "device": "cpu", "envs_per_rollout": env._num_envs})
        rollout.env = env
        rollout.rollout_policy = policy
        # Assembly normally supplies the policy's resolved collection geometry.
        rollout._exp = SimpleNamespace(policy={}, algo_cfg={}, rollout_horizon=1)
        rollout.storage = MagicMock(spec=SharedGPUStorage)
        rollout.storage.is_shutdown_requested.return_value = False
        rollout.storage.config = MagicMock()
        rollout.storage.config.timesteps = 1
        rollout.storage.config.trailing_steps = {}
        rollout.storage.is_dict_obs = False
        rollout.storage.extra_tensor_names.return_value = []
        rollout.init_scalar_aggregates(episode_info_tensor_specs(), horizon_length=1)
        return rollout

    def test_first_observe_step_receives_reset_info(self) -> None:
        num_envs = 3
        reset_info = {
            "aux_info": {"mask_left": torch.ones(num_envs, 1, 4, 4, dtype=torch.bool)},
        }
        policy = _RecordingRolloutPolicy(num_envs)
        rollout = self._make_rollout(_ResetInfoEnv(num_envs, reset_info), policy)

        rollout.fill_buffer(slot_start=0, slot_count=num_envs)

        # One call before the step's act, one for the horizon-end boundary frame.
        assert len(policy.observed) == 2
        assert policy.observed[0] is reset_info, (
            f"first observe_step got {policy.observed[0]!r}; expected the reset info"
        )
        assert rollout.env.observation_requests == [True]

    def test_single_action_storage_omits_chunk_axis_and_aux_labels_follow_step(self) -> None:
        n = 3
        reset_info = {"aux_info": {"position": torch.ones(n, 3)}}
        env = _ResetInfoEnv(n, reset_info)
        env_action_shapes = []
        step = env.step

        def step_with_new_label(action):
            env_action_shapes.append(tuple(action.shape))
            return (*step(action)[:-1], {"aux_info": {"position": torch.full((n, 3), 9.0)}})

        env.step = step_with_new_label
        policy = _RecordingRolloutPolicy(n)
        policy.aux_target_shapes = {"aux_position": (3,)}
        policy.is_observed_aux_key = lambda key: False
        rollout = self._make_rollout(env, policy)
        rollout.storage.extra_tensor_names.return_value = ["aux_position"]
        rollout.fill_buffer(slot_start=0, slot_count=n)

        assert env_action_shapes == [(n, 2)]
        kwargs = rollout.storage.add_post_step.call_args.kwargs
        assert kwargs["actions"].shape == (n, 2)
        torch.testing.assert_close(kwargs["aux_position"], torch.full((n, 3), 9.0))
        assert kwargs["aux_valid_mask"].shape == (n,)

    def test_pre_step_preserves_transformed_inputs_before_environment_mutation(self) -> None:
        n = 3
        env = _ResetInfoEnv(n, {})
        policy = _RecordingRolloutPolicy(n)
        original_act = policy.act
        transformed = torch.full_like(env._obs["obs"], 7.0)

        def act(obs, critic_obs=None):
            record = original_act(obs, critic_obs)
            policy.last_obs = {"obs": transformed}
            return record

        policy.act = act
        original_step = env.step

        def step(action):
            transformed.fill_(99)
            return original_step(action)

        env.step = step
        rollout = self._make_rollout(env, policy)
        stored = {}
        rollout.storage.add_pre_step.side_effect = lambda **kw: stored.update(obs=kw["observations"].clone())
        rollout.fill_buffer(slot_start=0, slot_count=n)
        torch.testing.assert_close(stored["obs"], torch.full_like(transformed, 7.0))

    @pytest.mark.parametrize("trailing", [False, True])
    def test_pre_step_owns_borrowed_critic_input(self, trailing: bool) -> None:
        n = 3
        env = _ResetInfoEnv(n, {})
        env.critic_obs = torch.full((n, 5), 7.0)
        policy = _RecordingRolloutPolicy(n)
        original_act, original_step = policy.act, env.step

        def act(obs: dict[str, torch.Tensor], critic_obs: torch.Tensor | None = None) -> SimpleNamespace:
            record = original_act(obs, critic_obs)
            record.extras["critic_obs"] = critic_obs
            return record

        def step(
            action: torch.Tensor,
        ) -> tuple[
            dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, dict[str, torch.Tensor]]
        ]:
            env.critic_obs.fill_(99)
            return original_step(action)

        policy.act, env.step = act, step
        rollout = self._make_rollout(env, policy)
        rollout.storage.extra_tensor_names.return_value = ["critic_obs"]
        stored = {}
        rollout.storage.add_pre_step.side_effect = lambda **kw: stored.update(
            {name: value.clone() for name, value in kw.items() if name == "critic_obs"}
        )
        context = {}
        if trailing:
            # Pending context belongs to a previously collected horizon.
            rollout.fill_buffer(slot_start=0, slot_count=n)
            env.critic_obs.fill_(7)
            stored.clear()
            rollout.storage.config.trailing_steps = {"critic_obs": 1}
            rollout._pending_rollouts = [(5, n, 0, 1, 1, 0, rollout.storage)]
            rollout.storage.write_timestep.side_effect = lambda *args, **fields: context.update(
                {name: value.clone() for name, value in fields.items()}
            )
        rollout.fill_buffer(slot_start=0, slot_count=n)
        torch.testing.assert_close(stored["critic_obs"], torch.full((n, 5), 7.0))
        assert "critic_obs" not in rollout.storage.add_post_step.call_args.kwargs
        if trailing:
            torch.testing.assert_close(context["critic_obs"], stored["critic_obs"])

    def test_control_metric_mean_uses_valid_control_contributions(self) -> None:
        from dex_scale.learners.dex_rl import DexRLLearner
        from dex_scale.rollouts.episode import control_info_tensor_specs

        policy = _RecordingRolloutPolicy(2)
        rollout = self._make_rollout(_ResetInfoEnv(2, {}), policy)
        rollout.config["envs_per_rollout"] = 2
        specs = control_info_tensor_specs(
            {
                "success": {"shape": (), "dtype": "float32", "is_scalar_aggregate": False},
            }
        )
        rollout.info_tensor_specs = specs
        rollout.init_scalar_aggregates(specs, 1)
        for values, valid in (([1.0, 3.0], [True, True]), ([100.0, 5.0], [False, True])):
            rollout.process_info_tensors_for_buffer(
                {"success": torch.tensor(values)},
                0,
                {},
                accumulate_scalars=True,
                valid=torch.tensor(valid),
            )
        learner = DexRLLearner({"task": "stub", "device": "cpu"})
        learner.device = "cpu"
        learner.distributed = False
        learner._last_derived = {}
        learner._last_info = {}
        metrics, _ = learner._reduce_episode_metrics(
            specs,
            {f"info_{k}": v for k, v in rollout.local_scalar_aggregates.items()},
            1,
            (0, 0),
        )
        assert metrics["Info/success"] == 3.0

    def test_action_storage_shape_follows_declared_policy_spec(self) -> None:
        from dex_scale.rollouts.dex_rl import DexRLRollout

        rollout = DexRLRollout({"task": "stub", "device": "cpu"})
        for shape in ((1, 2), (4, 2)):
            rollout.rollout_policy = SimpleNamespace(policy=SimpleNamespace(
                predict_bus_specs={"action": SimpleNamespace(shape=shape)}
            ))
            assert rollout._action_storage_shape() == shape

    @pytest.mark.parametrize("value,expected_shape", [
        (7, (2,)), (True, (2,)), (torch.tensor(7), (2,)),
        (torch.tensor(True), (2,)), (torch.tensor([7.0]), (1,)),
    ])
    @pytest.mark.parametrize("masked", [False, True])
    def test_discovered_scalar_metrics_accept_integer_bool_and_singleton_values(
        self,
        value: int | bool | torch.Tensor,
        expected_shape: tuple[int, ...],
        masked: bool,
    ) -> None:
        from dex_scale.rollouts.episode import control_info_tensor_specs

        class DiagnosticEnv(_ResetInfoEnv):
            def step(self, action):
                return (*super().step(action)[:-1], {"diagnostic": value})

        rollout = self._make_rollout(DiagnosticEnv(2, {}), _RecordingRolloutPolicy(2))
        rollout.config["envs_per_rollout"] = 2
        specs = control_info_tensor_specs(
            rollout._discover_info_tensor_specs(
                rollout.env,
                SimpleNamespace(shape=(2,)),
            )
        )
        rollout.info_tensor_specs = specs
        extracted = rollout._extract_info_for_buffer({"diagnostic": value}, specs)["info_diagnostic"]
        assert extracted.shape == expected_shape
        rollout.init_scalar_aggregates(specs, 1)
        rollout.process_info_tensors_for_buffer(
            {"diagnostic": value},
            0,
            {},
            accumulate_scalars=True,
            valid=torch.tensor([True, False]) if masked else None,
        )
        numerator = rollout.local_scalar_aggregates["diagnostic"].sum()
        denominator = rollout.local_scalar_aggregates["diagnostic/contributed_controls"].sum()
        assert float(numerator / denominator) == float(value)

    @pytest.mark.parametrize("info_key", ["diagnostic", "Custom/diagnostic"])
    def test_global_scalar_metrics_keep_controls_after_reset(self, info_key: str) -> None:
        from dex_scale.rollouts.episode import control_info_tensor_specs

        rollout = self._make_rollout(_ResetInfoEnv(2, {}), _RecordingRolloutPolicy(2))
        rollout.config["envs_per_rollout"] = 2
        specs = control_info_tensor_specs(
            {
                info_key: {"shape": (), "dtype": "float32", "is_scalar_aggregate": True},
            }
        )
        rollout.info_tensor_specs = specs
        rollout.init_scalar_aggregates(specs, 1)
        value = torch.tensor(0.0)
        for control in range(1, 5):
            value.fill_(control)
            rollout.process_info_tensors_for_buffer(
                {info_key: value},
                0,
                {},
                accumulate_scalars=True,
                valid=torch.tensor([control == 1, control == 1]),
            )
        numerator = rollout.local_scalar_aggregates[info_key].sum()
        denominator = rollout.local_scalar_aggregates[f"{info_key}/contributed_controls"].sum()
        assert float(numerator / denominator) == 2.5

    def test_collection_console_reports_physical_control_throughput(self, monkeypatch, capsys) -> None:
        from dex_scale.rollouts import base as base_rollout
        from dex_scale.rollouts.episode import episode_info_tensor_specs

        class ChunkPolicy(_RecordingRolloutPolicy):
            action_chunk_size = 4
            discount = 0.9

            def act(self, obs, critic_obs=None):
                record = super().act(obs, critic_obs)
                record.action = torch.zeros(2, 4, 2)
                return record

            def after_chunk_step(self, *args):
                pass

        rollout = self._make_rollout(_ResetInfoEnv(2, {}), ChunkPolicy(2))
        rollout._exp.rollout_horizon = 8
        rollout.storage.config.timesteps = 2
        rollout.rollout_policy.decision_horizon = 2
        rollout.init_scalar_aggregates(episode_info_tensor_specs(), 2)
        rollout.slot_start = 0
        rollout.slot_count = 2
        monkeypatch.setattr(rollout, "check_connection", lambda: None)
        monkeypatch.setattr(rollout, "sync_policy_if_updated", lambda: None)
        monkeypatch.setattr(rollout, "complete_rollout", lambda *args: None)
        monkeypatch.setattr(base_rollout.time, "perf_counter", iter([0.0, 0.001]).__next__)
        rollout.collect_rollout()
        assert "16k env-steps/s" in capsys.readouterr().out

    @pytest.mark.parametrize("num_envs", [1, 2])
    def test_discovery_preserves_scalar_rank_for_one_environment(self, num_envs: int) -> None:
        env = _ResetInfoEnv(num_envs, {})
        original_step = env.step
        diagnostics = {
            "scalar": torch.tensor(3.0),
            "python": 3.0,
            "vector": torch.ones(num_envs),
            "singleton": torch.ones(1),
        }
        env.step = lambda action: (*original_step(action)[:-1], diagnostics)
        rollout = self._make_rollout(env, _RecordingRolloutPolicy(num_envs))
        rollout.config["envs_per_rollout"] = num_envs
        specs = rollout._discover_info_tensor_specs(env, SimpleNamespace(shape=(2,)))
        assert {name: spec["is_scalar_aggregate"] for name, spec in specs.items()} == {
            "scalar": True,
            "python": True,
            "vector": False,
            "singleton": num_envs != 1,
        }

    @pytest.mark.parametrize("num_envs", [1, 2])
    def test_discovered_per_env_metrics_average_valid_controls_and_snapshot_values(self, num_envs: int) -> None:
        from dex_scale.learners.dex_rl import DexRLLearner
        from dex_scale.rollouts.episode import control_info_tensor_specs

        class DiagnosticEnv(_ResetInfoEnv):
            diagnostic = torch.zeros(num_envs)

            def step(self, action):
                return (*super().step(action)[:-1], {"diagnostic": self.diagnostic})

        rollout = self._make_rollout(DiagnosticEnv(num_envs, {}), _RecordingRolloutPolicy(num_envs))
        rollout.config["envs_per_rollout"] = num_envs
        specs = control_info_tensor_specs(
            rollout._discover_info_tensor_specs(
                rollout.env,
                SimpleNamespace(shape=(2,)),
            )
        )
        rollout.info_tensor_specs = specs
        rollout.init_scalar_aggregates(specs, 2)
        info = {}
        for step, values, valid in (
            (0, [1.0, 3.0], [True, True]),
            (0, [100.0, 5.0], [False, True]),
            (1, [7.0, 9.0], [True, True]),
            (1, [float("nan"), float("nan")], [False, False]),
        ):
            rollout.env.diagnostic.copy_(torch.tensor(values[:num_envs]))
            rollout.process_info_tensors_for_buffer(
                {"diagnostic": rollout.env.diagnostic},
                step,
                info,
                accumulate_scalars=True,
                valid=torch.tensor(valid[:num_envs]),
            )
        learner = DexRLLearner({"task": "stub", "device": "cpu"})
        learner.device = "cpu"
        learner.distributed = False
        learner._last_derived = {}
        learner._last_info = {}
        metrics, _ = learner._reduce_episode_metrics(
            specs,
            {**info, **{f"info_{k}": v for k, v in rollout.local_scalar_aggregates.items()}},
            1,
            (0, 0),
        )
        assert metrics["Info/diagnostic"] == (4.0 if num_envs == 1 else 5.0)

    @pytest.mark.parametrize("algorithm, gamma, expected_rewards", [
        ("ppo", 0.5, [1.5, 1.875]),
        ("ppo", None, [1.99, 3.940399]),
        ("dagger", None, [1.99, 3.940399]),
    ])
    def test_four_control_steps_write_one_masked_decision(
        self, algorithm: str, gamma: float | None, expected_rewards: list[float],
    ) -> None:
        n = 2

        class ChunkEnv(_ResetInfoEnv):
            def __init__(self) -> None:
                super().__init__(n, {})
                self.actions: list[torch.Tensor] = []
                self.label = torch.zeros(n, 1)

            def step(self, action: torch.Tensor):
                self.actions.append(action.clone())
                terminated = torch.tensor([len(self.actions) == 2, False])
                self.label.fill_(len(self.actions))
                return (
                    self._obs,
                    torch.ones(n),
                    terminated,
                    torch.zeros(n, dtype=torch.bool),
                    {"aux_info": {"position": self.label}},
                )

        class ChunkPolicy(_RecordingRolloutPolicy):
            action_chunk_size = 4

            def __init__(self) -> None:
                super().__init__(n)
                self.valid_mask: torch.Tensor | None = None
                self.aux_target_shapes = {"aux_position": (4, 1)}

            def act(self, obs, critic_obs=None):
                record = super().act(obs, critic_obs)
                record.action = torch.ones(n, 4, 2)
                record.value = torch.tensor([3.0, 7.0])
                return record

            def after_chunk_step(self, *args) -> None:
                valid = args[5]
                record = args[6]
                reward = record.extras.setdefault("hook_reward", torch.zeros(n))
                reward.add_(valid.float())

            def needs_observation_after_step(self, completed_steps: int) -> bool:
                return completed_steps in (2, 4)  # shorter vision teacher at step 2

        env = ChunkEnv()
        policy = ChunkPolicy()
        from dex_rl.algos.ppo.config import DAggerConfig, PPOConfig

        config_class = PPOConfig if algorithm == "ppo" else DAggerConfig
        policy.discount = gamma if gamma is not None else config_class().gamma
        rollout = self._make_rollout(env, policy)
        rollout._exp.rollout_horizon = 4
        rollout._exp.algorithm = algorithm
        rollout._exp.algo_cfg = {"seq_length": 1}
        if gamma is not None:
            rollout._exp.algo_cfg["gamma"] = gamma
        from dex_scale.rollouts.episode import episode_info_tensor_specs
        rollout.init_scalar_aggregates(episode_info_tensor_specs(), horizon_length=1)

        rollout.fill_buffer(slot_start=0, slot_count=n)

        assert len(env.actions) == 4
        assert env.observation_requests == [False, True, False, True]
        torch.testing.assert_close(env.actions[2][0], torch.zeros(2))
        torch.testing.assert_close(env.actions[3][0], torch.zeros(2))
        assert policy.valid_mask.tolist() == [[True, True, False, False], [True] * 4]
        post = rollout.storage.add_post_step.call_args.kwargs
        assert post["actions"].shape == (n, 4, 2)
        torch.testing.assert_close(post["value"], torch.tensor([3.0, 7.0]))
        torch.testing.assert_close(post["rewards"], torch.tensor(expected_rewards))
        torch.testing.assert_close(post["hook_reward"], torch.tensor([2.0, 4.0]))
        assert post["action_valid_mask"].tolist() == [[True, True, False, False], [True] * 4]
        assert post["aux_valid_mask"].tolist() == [[True, False, False, False], [True] * 4]
        torch.testing.assert_close(post["aux_position"], torch.arange(1, 5).view(1, 4, 1).expand(n, -1, -1).float())
        assert post["terminated"].tolist() == [True, False]
        assert rollout.storage.add_post_step.call_count == 1
        assert rollout.local_scalar_aggregates["ep_count"].shape == (1,)
        torch.testing.assert_close(
            rollout.local_scalar_aggregates["ep_count"], torch.ones(1, dtype=torch.float64),
        )

    @pytest.mark.parametrize("seq_length", [2, 4])
    def test_recurrent_snapshots_use_declared_decision_stride(self, seq_length: int) -> None:
        from dex_scale.rollouts.episode import episode_info_tensor_specs

        policy = _RecordingRolloutPolicy(2)
        rollout = self._make_rollout(_ResetInfoEnv(2, {}), policy)
        policy.policy.is_recurrent = True
        policy.decision_horizon = 4
        policy.decision_seq_length = seq_length
        policy.decision_snapshot_stride = 2
        policy.capture_rnn_state = lambda: {"_rnn_actor_0": rollout.env._obs["obs"][:, :1]}
        original_step = rollout.env.step

        def step(
            action: torch.Tensor,
        ) -> tuple[
            dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, dict[str, torch.Tensor]]
        ]:
            rollout.env._obs["obs"].add_(1)
            return original_step(action)

        rollout.env.step = step
        rollout.storage.config.timesteps = 4
        rollout.init_scalar_aggregates(episode_info_tensor_specs(), horizon_length=4)
        rollout.fill_buffer(slot_start=0, slot_count=2)
        stored = rollout.storage.set_batch_tensor.call_args.args
        assert stored[:3] == ("_rnn_actor_0", 0, 2)
        torch.testing.assert_close(stored[3], torch.tensor([[[0.0], [2.0]], [[0.0], [2.0]]]))
        assert rollout.storage.add_post_step.call_count == 4

    def test_env_info_builds_policy_before_reading_action_shape(self, monkeypatch) -> None:
        from dex_rl.utils.env import EnvInfo

        from dex_scale.rollouts.dex_rl import DexRLRollout

        rollout = DexRLRollout({"task": "stub", "device": "cpu"})
        rollout.env = SimpleNamespace(obs_groups=None)
        info = SimpleNamespace(
            action_dim=2, critic_obs_dim=0, obs_groups=None,
            obs_space_shapes={}, obs_dim=3, extras={},
        )
        policy = SimpleNamespace(predict_bus_specs={
            "action": SimpleNamespace(shape=(1, 2)),
        })
        build_calls = []

        def build_policy():
            build_calls.append(True)
            rollout.rollout_policy = SimpleNamespace(policy=policy, decision_horizon=16)
            return policy

        with monkeypatch.context() as patch:
            patch.setattr(EnvInfo, "from_env", lambda *args, **kwargs: info)
            patch.setattr(rollout, "_build_info_tensor_specs", lambda: {})
            patch.setattr(rollout, "create_policy_wrapper", build_policy)
            assert rollout.rollout_policy is None
            rollout.prepare_env_info()
            assert rollout.get_env_info()["action_shape"] == (1, 2)
            assert build_calls == [True]

        # The base setup calls create_policy_wrapper again after sharing.
        assert rollout.create_policy_wrapper() is policy

    def test_chunked_wire_shape_builds_matching_learner_policy_and_storage(self, monkeypatch) -> None:
        from dex_rl.config_data import config_root
        from dex_rl.utils.env import EnvInfo

        from dex_scale.learners.dex_rl import DexRLLearner
        from dex_scale.rollouts.dex_rl import DexRLRollout

        config_path = config_root() / "ant" / "dex_rl_ppo_cfg.yaml"
        learner = DexRLLearner({
            "task": "Isaac-Ant-Direct", "algorithm": "ppo", "config": str(config_path),
            "policy_device": "cpu", "seed": 0, "envs_per_rollout": 4, "capacity_slots": 32,
        })
        learner.algorithm_config = learner.load_algorithm_config()
        # This shipped YAML resolves action_head.action_dim from ${action_dim}.
        learner.algorithm_config["policy"]["graph"]["action_head"]["action_chunk_size"] = 4

        rollout = DexRLRollout({
            "task": "Isaac-Ant-Direct", "algorithm": "ppo", "device": "cpu",
            "seed": 0, "envs_per_rollout": 4,
        })
        rollout.env = SimpleNamespace(obs_groups=None)
        rollout._cfg = learner.algorithm_config
        rollout._resolved_seed = 0
        live_info = EnvInfo(obs_dim=3, action_dim=2, critic_obs_dim=0)
        with monkeypatch.context() as patch:
            patch.setattr(EnvInfo, "from_env", lambda *args, **kwargs: live_info)
            patch.setattr(rollout, "_build_info_tensor_specs", lambda: {})
            rollout.prepare_env_info()
            wire_info = rollout.get_env_info()

        assert wire_info["action_shape"] == (4, 2)
        assert tuple(rollout.rollout_policy.policy.predict_bus_specs["action"].shape) == (4, 2)
        assert "action_dim" not in wire_info  # The shared wire format remains (K, A).
        learner.create_policy(wire_info)

        assert learner._exp.env_info.action_dim == 2
        assert tuple(learner.algo.policy.predict_bus_specs["action"].shape) == (4, 2)
        assert learner.config["horizon_length"] == 4
        storage_config = learner.build_storage_config(wire_info)
        assert tuple(storage_config.output_shape) == (4, 2)
        assert storage_config.timesteps == 4

    def test_first_observe_step_after_reconnect_keeps_current_frame_info(self) -> None:
        num_envs = 3
        frame_info = {
            "aux_info": {"mask_left": torch.ones(num_envs, 1, 4, 4, dtype=torch.bool)},
        }
        env = _ResetInfoEnv(num_envs, {})
        step = env.step
        env.step = lambda action: (*step(action)[:-1], frame_info)
        policy = _RecordingRolloutPolicy(num_envs)
        policy.reset = MagicMock()
        rollout = self._make_rollout(env, policy)
        rollout.fill_buffer(slot_start=0, slot_count=num_envs)
        current_obs = rollout.current_obs

        rollout.on_learner_connected()

        assert rollout.current_obs is current_obs
        torch.testing.assert_close(
            policy.reset.call_args.args[0], torch.ones(num_envs, dtype=torch.bool)
        )
        rollout.fill_buffer(slot_start=0, slot_count=num_envs)
        # [0] reset frame, [1] first horizon's boundary, [2] second horizon's first act.
        assert policy.observed[2] is frame_info


def test_reward_tracking_continues_across_horizons_and_learner_reconnect(tmp_path):
    from uuid import uuid4

    from dex_rl.utils.reward_norm import RewardNormalizer

    from dex_scale.replay_buffers.reward_statistics import RewardStatisticsStore

    policy = _RecordingRolloutPolicy(3)
    policy.reward_statistics = RewardNormalizer(3, mode="return_std", gamma=.9)
    env = _ResetInfoEnv(3, {})
    env.step = lambda action: (env._obs, torch.ones(3), torch.zeros(3, dtype=torch.bool),
                               torch.zeros(3, dtype=torch.bool), {})
    rollout = TestFillBufferKeepsResetInfo()._make_rollout(env, policy)
    rollout._reward_statistics_store = RewardStatisticsStore(
        tmp_path, session_id="test", descriptor={"mode": "return_std", "gamma": .9})
    rollout._reward_statistics_collector = uuid4().hex
    rollout.fill_buffer(0, 3)
    rollout._publish_reward_statistics()
    rollout.on_learner_connected()
    rollout.fill_buffer(0, 3)
    rollout._publish_reward_statistics()
    torch.testing.assert_close(policy.reward_statistics.G, torch.full((3,), 1.9, dtype=torch.float64))
    snapshot = rollout._reward_statistics_store.read()
    assert snapshot[0] == 6
    torch.testing.assert_close(snapshot, policy.reward_statistics.moments())
