"""Rollout RNN hidden-state persistence across horizons.

Hypothesis under test: the rollout's LSTM hidden state must carry over
across consecutive horizons. Post-BlockGraph, dex_rl's contract is:

  1. The collector calls ``RolloutPolicy.snapshot_rnn_state()`` at each
     BPTT window boundary (``step % seq_length == 0``), BEFORE the
     policy forward. It copies the live recurrent state into stable
     env-major buffers under ``_rnn_{name}_{i}`` keys (LSTM: i=0 is h,
     i=1 is c), permuted from ``(layers, N, units)`` →
     ``(N, layers, units)``. ``capture_rnn_state()`` returns that dict.
  2. ``RolloutPolicy.act`` runs ``policy.predict``, which advances the
     LSTM by one step, updating the encoder's cached ``_state`` in place
     (grads off).
  3. At step 0 of horizon N+1, the snapshot MUST equal what the policy's
     encoder holds at the END of horizon N — that's what the learner's
     BPTT consumes as the initial state for the BPTT reconstruction of
     horizon N+1.

If anything between horizons silently resets the policy's cached hidden
state — e.g. an IPC reattach, a checkpoint round-trip, a policy
re-construction — the rollout's per-step log_prob and the learner's BPTT
log_prob still agree (both start from zero on step 0 of every horizon),
so the PPO clip ratio looks healthy. But the policy never builds
temporal context across horizons, and training plateaus.

Test sequence:
  - Horizon 0: T steps, capture ``policy.get_hidden_states()`` AFTER the
    last step → ``(h_end_0, c_end_0)``.
  - Horizon 1: at step 0, call ``snapshot_rnn_state()`` then ``act``.
    The captured ``_rnn_actor_{0,1}`` must equal
    ``h_end_0.permute(1, 0, 2)`` / ``c_end_0.permute(1, 0, 2)``.

We also assert the snapshot is NOT all zeros (which would indicate
something reset ``_state`` to None between horizons; the getter lazily
re-allocates zeros in that case).

This test is single-process — no IPC, no buffer. It pins down the
in-process contract.
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _graph_fixtures import make_lstm_policy  # noqa: E402


CUDA_AVAILABLE = torch.cuda.is_available()

T = 4         # horizon length
N = 8         # num envs
OBS_DIM = 6
ACT_DIM = 3
LSTM_UNITS = 16


def _build_rollout_policy(device: str = "cpu"):
    """Minimal LSTM-backed RolloutPolicy.

    Mirrors the dextrah teacher arch shape (single obs key, no
    priv_critic) but tiny: 6 obs dims, 16 LSTM units, 3 actions. Keeps
    the test deterministic and fast.
    """
    from dex_rl.core.rollout_policy import RolloutPolicy

    torch.manual_seed(0)
    policy = make_lstm_policy(
        OBS_DIM, ACT_DIM, num_envs=N, lstm_units=LSTM_UNITS,
        obs_key="obs", device=device,
    )
    policy.eval()  # rollout-time behavior

    rp = RolloutPolicy(policy=policy, critic=None)
    return rp, policy


def _make_obs(seed: int, device: str) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return {"obs": torch.randn((N, OBS_DIM), generator=g, device=device)}


@pytest.mark.parametrize("device", [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda:0", id="cuda",
                 marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA")),
])
def test_rollout_rnn_state_carries_across_horizons(device: str):
    """The rollout's LSTM hidden state at the END of horizon N must equal
    the ``_rnn_actor_{0,1}`` snapshot captured at step 0 of horizon N+1.
    """
    rp, policy = _build_rollout_policy(device=device)
    zero_dones = torch.zeros(N, dtype=torch.bool, device=device)

    # ── horizon 0: run T steps, no episode terminations ──────────────
    for t in range(T):
        obs = _make_obs(seed=100 + t, device=device)
        rp.act(obs, critic_obs=None)
        policy.reset(zero_dones)  # no envs done — hidden state preserved

    # Snapshot the encoder's hidden state at horizon-end. Clone so a
    # later in-place ``_h.copy_`` on the next step doesn't mutate what
    # we're comparing against.
    h_end_0, c_end_0 = policy.get_hidden_states()
    h_end_0 = h_end_0.detach().clone()
    c_end_0 = c_end_0.detach().clone()

    # Sanity: horizon 0 actually moved the LSTM state off zero. If the
    # encoder never ran step-mode this would silently pass the main
    # assertion below since both sides would be zero. Guard.
    assert h_end_0.abs().max().item() > 0, (
        "horizon 0 left h at zero — the encoder's step-mode forward never "
        "advanced the hidden state. Test setup is broken."
    )
    assert c_end_0.abs().max().item() > 0, (
        "horizon 0 left c at zero — the encoder's step-mode forward never "
        "advanced the hidden state. Test setup is broken."
    )

    # ── horizon 1: step 0 — snapshot BEFORE the forward (window boundary)
    rp.snapshot_rnn_state()
    snap = rp.capture_rnn_state()
    rp.act(_make_obs(seed=200, device=device), critic_obs=None)

    assert "_rnn_actor_0" in snap, (
        f"snapshot_rnn_state did not capture _rnn_actor_0; keys: "
        f"{sorted(snap.keys())}. The rollout policy is not snapshotting "
        f"its RNN state — the learner will see zeros at BPTT initial."
    )
    assert "_rnn_actor_1" in snap, (
        f"snapshot_rnn_state did not capture _rnn_actor_1; LSTM snapshot "
        f"only includes h, missing c. keys: {sorted(snap.keys())}"
    )

    snap_h = snap["_rnn_actor_0"]   # (N, layers, units)
    snap_c = snap["_rnn_actor_1"]

    # The env-major move: (layers, N, units) → (N, layers, units).
    expected_h = h_end_0.permute(1, 0, 2).contiguous()
    expected_c = c_end_0.permute(1, 0, 2).contiguous()

    assert snap_h.shape == expected_h.shape, (
        f"_rnn_actor_0 shape mismatch — got {snap_h.shape}, expected "
        f"{expected_h.shape}. Env-major layout contract broke."
    )
    if not torch.equal(snap_h, expected_h):
        diff = (snap_h - expected_h).abs()
        raise AssertionError(
            f"_rnn_actor_0 at horizon 1 step 0 does NOT equal the policy's "
            f"hidden h at the end of horizon 0.\n"
            f"  max abs diff: {diff.max().item()}\n"
            f"  mean abs diff: {diff.mean().item()}\n"
            f"  expected[0,0,:5] = {expected_h[0, 0, :5].tolist()}\n"
            f"  got     [0,0,:5] = {snap_h[0, 0, :5].tolist()}\n"
            f"This means the rollout's RNN state did NOT persist across "
            f"horizons. The learner's BPTT initial is wrong every "
            f"horizon — the per-step rollout and the BPTT learner BOTH "
            f"start from this same wrong state, so the PPO clip ratio "
            f"looks fine while the policy never builds temporal context."
        )
    if not torch.equal(snap_c, expected_c):
        diff = (snap_c - expected_c).abs()
        raise AssertionError(
            f"_rnn_actor_1 (c) at horizon 1 step 0 does NOT equal the "
            f"policy's hidden c at the end of horizon 0.\n"
            f"  max abs diff: {diff.max().item()}\n"
            f"  mean abs diff: {diff.mean().item()}\n"
            f"Cell state lost across horizons."
        )


@pytest.mark.parametrize("device", [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda:0", id="cuda",
                 marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA")),
])
def test_rollout_rnn_zeroed_for_done_envs_only(device: str):
    """Cross-check: ``policy.reset(dones)`` zeros hidden state ONLY for
    envs that terminated. Mixed dones at end of horizon 0 must leave
    non-done envs' hidden state intact at start of horizon 1.

    A bug where ``reset`` zeros *all* envs (or zeros nothing) would also
    explain a no-temporal-context failure. This guards against that.
    """
    rp, policy = _build_rollout_policy(device=device)
    zero_dones = torch.zeros(N, dtype=torch.bool, device=device)

    # Run horizon 0 with no terminations to build up state.
    for t in range(T):
        rp.act(_make_obs(seed=100 + t, device=device), critic_obs=None)
        policy.reset(zero_dones)

    h_end, c_end = policy.get_hidden_states()
    h_end = h_end.detach().clone()
    c_end = c_end.detach().clone()

    # Now simulate end-of-horizon dones: half the envs terminated.
    dones = torch.zeros(N, dtype=torch.bool, device=device)
    dones[: N // 2] = True
    policy.reset(dones)

    # get_hidden_states returns the LIVE _state tensors. The next
    # rp.act() updates them in place via copy_. Clone now, before the
    # forward, so the comparison sees the post-reset (pre-next-forward)
    # state — exactly what snapshot_rnn_state captures.
    h_after, c_after = policy.get_hidden_states()
    h_after = h_after.detach().clone()
    c_after = c_after.detach().clone()

    # First N/2 envs (done): zeroed.
    assert h_after[:, : N // 2, :].abs().max().item() == 0.0, (
        f"reset(dones=True) did not zero hidden h for done envs: "
        f"max={h_after[:, : N // 2, :].abs().max().item()}"
    )
    assert c_after[:, : N // 2, :].abs().max().item() == 0.0, (
        f"reset(dones=True) did not zero hidden c for done envs"
    )
    # Last N/2 envs (not done): preserved exactly.
    assert torch.equal(h_after[:, N // 2 :, :], h_end[:, N // 2 :, :]), (
        "reset(dones=False) zeroed hidden h for non-done envs — bug in "
        "boundary mask logic"
    )
    assert torch.equal(c_after[:, N // 2 :, :], c_end[:, N // 2 :, :]), (
        "reset(dones=False) zeroed hidden c for non-done envs"
    )

    # And the next horizon's first-step snapshot reflects this mixed state.
    rp.snapshot_rnn_state()
    snap = rp.capture_rnn_state()
    rp.act(_make_obs(seed=200, device=device), critic_obs=None)
    snap_h = snap["_rnn_actor_0"]   # (N, layers, units)

    expected_h = h_after.permute(1, 0, 2).contiguous()
    assert torch.equal(snap_h, expected_h), (
        "_rnn_actor_0 at horizon 1 step 0 does not reflect the mixed "
        "(done/not-done) hidden state after reset."
    )
