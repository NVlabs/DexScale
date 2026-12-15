"""The horizon-end boundary frame must go through the policy's input pipeline.

``fill_buffer`` stores each row's observation from ``rollout_policy.last_obs``
(post ``transform_obs``: image augmentation, uint8 parity, injected codes). The
boundary frame closes those rows, so the stored ``last_obs`` and the bootstrap
value must see the same transformed frame, built after ``observe_step`` hands the
policy the final step's info (its augmentation masks). Before this, the raw env
frame was stored and bootstrapped on, so a colour/blur vision PPO bootstrapped on
one frame while storing another, and a mask-requiring augmentation (DAgger
background replacement) had no masks at the boundary.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from dex_rl.core.rollout_policy import RolloutPolicy

N = 3
TRANSFORM_OFFSET = 100.0


class _Env:
    critic_obs = None

    def __init__(self) -> None:
        self.step_info = {"aux_info": {"mask_left": torch.ones(N, 1, 2, 2, dtype=torch.bool)}}

    def reset(self):
        return {"obs": torch.zeros(N, 2)}, {"aux_info": {"mask_left": torch.ones(N, 1, 2, 2, dtype=torch.bool)}}

    def step(self, action):
        done = torch.zeros(N, dtype=torch.bool)
        return {"obs": torch.ones(N, 2)}, torch.zeros(N), done, done.clone(), self.step_info


class _MaskedAugmentPolicy:
    """Mirrors dex-rl's vision / DAgger rollout policies: ``observe_step`` caches
    masks, ``transform_obs`` consumes them (and raises without them, like a
    mask-requiring augmentation) and shifts the frame so a raw frame is detectable."""

    critic = None
    reward_statistics = None
    action_chunk_size = 1
    decision_horizon = 2
    decision_snapshot_stride = 1
    discount = None
    aux_target_shapes = {}
    needs_observation_after_step = RolloutPolicy.needs_observation_after_step
    observation_keys_after_step = RolloutPolicy.observation_keys_after_step
    needs_camera_after_step = RolloutPolicy.needs_camera_after_step

    def __init__(self) -> None:
        self._masks = None
        self.last_obs = None
        self.observed: list = []
        self.estimated: list = []

    def snapshot_rnn_state(self) -> None:
        pass

    def capture_rnn_state(self) -> dict:
        return {}

    def observe_step(self, info) -> None:
        self.observed.append(info)
        self._masks = None if info is None else info.get("aux_info")

    def transform_obs(self, obs):
        if not self._masks:
            raise RuntimeError("augmentation needs this frame's masks")
        self._masks = None
        return {k: v + TRANSFORM_OFFSET for k, v in obs.items()}

    def act(self, obs, critic_obs=None):
        self.last_obs = self.transform_obs(obs)
        return SimpleNamespace(action=torch.zeros(N, 1), log_prob=torch.zeros(N),
                               value=torch.zeros(N), extras={})

    def is_observed_aux_key(self, key: str) -> bool:
        return "mask" in key

    def reset(self, dones) -> None:
        pass


class _EstimatePolicy(_MaskedAugmentPolicy):
    """dex-rl develop's contract: ``estimate_value`` takes the transformed frame and
    never transforms it (a second transform here would raise: the masks are consumed)."""

    def estimate_value(self, obs, critic_obs=None):
        self.estimated.append(obs)
        return obs["obs"][:, 0].clone()


def _make_rollout(policy, *, extra_tensor_names):
    from dex_scale.replay_buffers import SharedGPUStorage
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.rollouts.episode import episode_info_tensor_specs

    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    rollout.env = _Env()
    rollout.rollout_policy = policy
    rollout._exp = SimpleNamespace(policy={}, algo_cfg={})
    rollout.storage = MagicMock(spec=SharedGPUStorage)
    rollout.storage.is_shutdown_requested.return_value = False
    rollout.storage.config = MagicMock()
    rollout.storage.config.timesteps = 2
    rollout.storage.config.trailing_steps = {}
    rollout.storage.is_dict_obs = False
    rollout.storage.extra_tensor_names.return_value = extra_tensor_names
    rollout.init_scalar_aggregates(episode_info_tensor_specs(), horizon_length=2)
    return rollout


def _stored_last_obs(rollout) -> torch.Tensor:
    (_, _, obs), _ = rollout.storage.set_last_obs.call_args
    return obs


def _stored_terminal_value(rollout) -> torch.Tensor:
    calls = [c for c in rollout.storage.set_batch_tensor.call_args_list if c.args[0] == "terminal_value"]
    assert len(calls) == 1
    return calls[0].args[3]


def test_stored_boundary_and_bootstrap_share_the_transformed_frame() -> None:
    policy = _EstimatePolicy()
    rollout = _make_rollout(policy, extra_tensor_names=["terminal_value"])

    rollout.fill_buffer(slot_start=0, slot_count=N)

    expected = torch.ones(N, 2) + TRANSFORM_OFFSET
    torch.testing.assert_close(_stored_last_obs(rollout), expected)
    assert len(policy.estimated) == 1
    # Transformed exactly once, by the host; estimate_value gets the stored frame.
    torch.testing.assert_close(policy.estimated[0]["obs"], expected)
    torch.testing.assert_close(_stored_terminal_value(rollout), expected[:, 0])


def test_boundary_observes_the_final_step_info_and_keeps_it_for_the_next_horizon() -> None:
    policy = _EstimatePolicy()
    rollout = _make_rollout(policy, extra_tensor_names=["terminal_value"])

    rollout.fill_buffer(slot_start=0, slot_count=N)
    # reset frame, step 1's frame, then the boundary with the final step's info.
    assert len(policy.observed) == 3
    assert policy.observed[2] is rollout.env.step_info

    # The next horizon's first act is on the same frame and needs its masks again.
    rollout.fill_buffer(slot_start=0, slot_count=N)
    assert policy.observed[3] is rollout.env.step_info


def test_boundary_frame_is_transformed_without_a_bootstrap_slot() -> None:
    """An off-policy learner declares no terminal_value; the stored boundary is still
    the transformed frame and no value is estimated."""
    policy = _EstimatePolicy()
    rollout = _make_rollout(policy, extra_tensor_names=[])

    rollout.fill_buffer(slot_start=0, slot_count=N)

    torch.testing.assert_close(_stored_last_obs(rollout), torch.ones(N, 2) + TRANSFORM_OFFSET)
    assert policy.estimated == []


def test_sapg_estimate_value_on_a_transformed_frame_equals_a_single_transform() -> None:
    """dex-rl develop's ``SapgRolloutPolicy.estimate_value`` re-applies ``transform_obs`` to the
    frame the host already transformed. That is harmless only because the transform re-inserts
    the same coefficient key; pin it so a non-idempotent SAPG transform fails here, not in a lane."""
    from dex_rl.algos.sapg.algo import SapgRolloutPolicy

    policy = object.__new__(SapgRolloutPolicy)
    policy.coefficients = torch.arange(N, dtype=torch.float32).unsqueeze(-1)
    raw = {"obs": torch.randn(N, 2)}
    once = policy.transform_obs(raw)
    twice = policy.transform_obs(once)
    assert once.keys() == twice.keys()
    for key in once:
        torch.testing.assert_close(twice[key], once[key])


def test_recurrent_bootstrap_leaves_actor_and_critic_state_for_the_next_horizon() -> None:
    """The boundary bootstrap runs on the live recurrent state after the last act and must not
    advance it: the next horizon's first act (and its BPTT snapshot) continue from that state."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from _graph_fixtures import make_lstm_policy, make_lstm_priv_critic
    from dex_rl.core.rollout_policy import RolloutPolicy

    torch.manual_seed(0)
    obs_dim, critic_dim = 6, 5
    policy = make_lstm_policy(obs_dim, 3, num_envs=N, lstm_units=8).eval()
    critic = make_lstm_priv_critic(critic_dim, num_envs=N, lstm_units=8).eval()
    rp = RolloutPolicy(policy=policy, critic=critic)
    for _ in range(3):
        rp.act({"obs": torch.randn(N, obs_dim)}, critic_obs=torch.randn(N, critic_dim))

    def state():
        return [t.detach().clone() for t in (*policy.get_hidden_states(), *critic.get_hidden_states())]

    before = state()
    assert any(t.abs().max() > 0 for t in before), "acts never advanced the recurrent state"
    boundary = rp.transform_obs({"obs": torch.randn(N, obs_dim)})
    critic_obs = torch.randn(N, critic_dim)
    first = rp.estimate_value(boundary, critic_obs)
    for b, a in zip(before, state()):
        torch.testing.assert_close(a, b)
    # Same state in, same value out: the bootstrap did not consume a recurrent step.
    torch.testing.assert_close(rp.estimate_value(boundary, critic_obs), first)
