"""Regression test for the recurrent-priv_critic bootstrap bug.

Symptom (BROKEN run jkaudk13 vs WORKING run 5aruvt13 on dex
teacher PPO):

  - Same config, same env.
  - WORKING (before the bootstrap move): final reward ~1900, success
    rate 76 %, ADR increments 0 → 40.
  - BROKEN (after the bootstrap move): final reward ~470, success rate 0 %,
    ADR never increments. Agent learns to reach the object but never
    lifts it.
  - ``Train/explained_var`` is 0.97 in both runs → per-step values are
    correct; only the terminal bootstrap is wrong.

Root cause: dex_rl commits f4a4108 + 4bcd8e4 moved the terminal
bootstrap from rollout-time (``RolloutPolicy.estimate_value`` on the
rollout's priv_critic) to learner-time (``bootstrap_value(...)`` on the
LEARNER's priv_critic). The dex_scale rollout commit 40e39a0 then
dropped the rollout-side ``terminal_value`` buffer write that the
learner-side path relies on.

For a recurrent priv_critic (dex uses LSTM, 2048 units),
this is wrong: the LEARNER's priv_critic LSTM hidden state has been
mutated by minibatch updates and is uncorrelated with the rollout's
horizon-end state. The bootstrap value is computed from junk state,
propagates through GAE (lambda 0.95, 24-step horizon) into every
advantage, and biases the policy toward dense per-step rewards (reach)
over sparse-terminal rewards (lift, object-to-goal).

The fix:

1. dex_scale rollout writes ``terminal_value`` to the buffer again,
   computed via the rollout's priv_critic (correct horizon-end LSTM
   state) using ``RolloutPolicy.estimate_value``.
2. ``PPO._bootstrap_value`` prefers ``data['terminal_value']`` over
   per-key recomputation when present.

This test pins (2): the priority order in ``_bootstrap_value``. Without
(1) on the dex_scale side the rollout never writes ``terminal_value``,
so the priority swap alone wouldn't help — but the priority is what
makes the rollout-side write authoritative once it's there.

Fails while PPO recomputes via ``bootstrap_value`` even when
``terminal_value`` is in the buffer; passes after the priority swap.
"""
from __future__ import annotations

import pytest
import torch
from dex_rl.algos.ppo.algo import PPO as _PPO

# The paired dex-rl may predate _bootstrap_value; skip instead of failing on skew.
pytestmark = [pytest.mark.replay_buffer, pytest.mark.skipif(
    not hasattr(_PPO, "_bootstrap_value"),
    reason="PPO._bootstrap_value not available")]


# ---------------------------------------------------------------------------
# Stateful mock priv_critic — mirrors the LSTM hidden-state-dependence.
#
# Real LSTM priv_critic: ``estimate(critic_obs)`` advances the LSTM hidden
# state, and the value depends on the state at call time. Here we collapse
# the LSTM into a single scalar ``_state`` that ``estimate`` reads (and
# leaves unchanged — the save/restore dance in ``bootstrap_value`` already
# exercises ``get_hidden_states`` / ``set_hidden_states`` on the real
# LSTMBackbone).
# ---------------------------------------------------------------------------


class _StatefulCritic:
    """priv_critic stand-in whose estimate depends on internal state."""

    def __init__(self) -> None:
        self._state: float = 0.0
        self.obs_keys = ["critic_state"]

    def estimate(self, critic_obs: torch.Tensor, value_normalizer=None) -> torch.Tensor:
        # Value = state * 10 — state-dependent, so different LSTM hidden
        # states yield byte-different outputs. critic_obs is unused here
        # because we want to isolate the state-sensitivity (in the real
        # priv_critic, both critic_obs AND hidden state contribute).
        return torch.full((critic_obs.shape[0],), self._state * 10.0)

    def get_hidden_states(self):
        return (torch.tensor([self._state]),)

    def set_hidden_states(self, h: torch.Tensor) -> None:
        self._state = float(h.item())


class _MockPPO:
    """Just enough surface for ``PPO._bootstrap_value`` to read."""

    def __init__(self, critic):
        self._obs_buffer_keys = ["obs"]
        self.critic = critic
        self.policy = None       # bootstrap_value's priv_critic branch ignores it
        self.value_normalizer = None


# ---------------------------------------------------------------------------
# Regression test
# ---------------------------------------------------------------------------


class TestBootstrapPriority:
    """``PPO._bootstrap_value`` must prefer the rollout-side
    ``terminal_value`` over recomputing on the learner side.

    Pinning the priority guards against re-introducing the recurrent
    priv_critic bug: learner-side recompute uses a stale LSTM hidden
    state that has no correspondence to the rollout's horizon-end
    state.
    """

    def _bind(self):
        """Late import — keep collection light when dex_rl isn't installed."""
        from dex_rl.algos.ppo.algo import PPO
        return PPO._bootstrap_value

    def test_terminal_value_takes_precedence_over_per_key_recompute(self):
        bootstrap = self._bind()

        critic = _StatefulCritic()
        algo = _MockPPO(critic)

        # The rollout's priv_critic computed this at the end of the
        # horizon, when its LSTM state was the "correct" value 5.0
        # → 50.0. (In a real run this is whatever the LSTM produced
        # at step T after observing the whole rollout.)
        ROLLOUT_TERMINAL_VALUE = torch.full((4,), 50.0)

        # The learner's priv_critic LSTM has since been mutated by N
        # minibatch updates; its current state is "stale" (2.0). If
        # _bootstrap_value recomputes on this side, it gets 20.0 — the
        # wrong answer.
        critic._state = 2.0

        # Buffer state as SharedSlotBuffer._build_data would shape it:
        # per-key terminal_<obs> for the fallback path + terminal_value
        # pre-computed by the rollout.
        data = {
            "obs":                 torch.randn(24, 4, 5),
            "terminal_obs":        torch.randn(4, 5),
            "terminal_value":      ROLLOUT_TERMINAL_VALUE,
        }

        result = bootstrap(algo, data)

        assert torch.allclose(result, ROLLOUT_TERMINAL_VALUE), (
            f"PPO._bootstrap_value returned {result.tolist()} but the buffer "
            f"already had terminal_value={ROLLOUT_TERMINAL_VALUE.tolist()} "
            f"(pre-computed by the rollout at horizon-end). The learner-side "
            f"recompute path was taken instead — for a recurrent priv_critic "
            f"that path uses the learner's stale LSTM state and silently "
            f"biases advantages, see the run jkaudk13 vs 5aruvt13 wandb "
            f"comparison."
        )

    def test_raises_when_no_terminal_value(self):
        """The per-key recompute fallback was removed: ``_bootstrap_value``
        now RAISES when ``terminal_value`` is absent rather than recomputing
        on the learner's stale LSTM state. Pin the new contract."""
        bootstrap = self._bind()

        algo = _MockPPO(_StatefulCritic())

        data = {
            "obs":          torch.randn(24, 4, 5),
            "terminal_obs": torch.randn(4, 5),
            # NO terminal_value — the rollout failed to populate it.
        }

        with pytest.raises(RuntimeError, match="terminal_value"):
            bootstrap(algo, data)
