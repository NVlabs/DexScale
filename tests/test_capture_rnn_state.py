"""Regression for ``RolloutPolicy.snapshot_rnn_state`` / ``capture_rnn_state``.

Originated from a cross-GPU P2P crash on ``_rnn_actor_0`` — per-call
clones had storage that aged out of the writer's allocator before the
consumer's peer copy ran. Post-BlockGraph, ``RolloutPolicy`` no longer
clones RNN state per ``act()`` into ``record.extras``. Instead the
collector calls :meth:`RolloutPolicy.snapshot_rnn_state` at BPTT window
boundaries, which copies the live recurrent state into *pre-allocated,
stable* env-major buffers; :meth:`RolloutPolicy.capture_rnn_state`
returns that same stable dict. Stable storage is exactly what the P2P
copy needs.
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

T = 4
N = 8
OBS_DIM = 6
ACT_DIM = 3
LSTM_UNITS = 16

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda:0", id="cuda",
                 marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA")),
]


def _build_rollout_policy(device: str):
    from dex_rl.core.rollout_policy import RolloutPolicy

    torch.manual_seed(0)
    policy = make_lstm_policy(
        OBS_DIM, ACT_DIM, num_envs=N, lstm_units=LSTM_UNITS,
        obs_key="obs", device=device,
    )
    policy.eval()
    return RolloutPolicy(policy=policy, critic=None), policy


def _make_obs(seed: int, device: str) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    return {"obs": torch.randn((N, OBS_DIM), generator=g, device=device)}


@pytest.mark.parametrize("device", DEVICES)
def test_snapshot_reflects_live_state_then_overwrites_in_place(device: str):
    """Post-refactor contract: ``snapshot_rnn_state`` copies the *live*
    recurrent state into stable pre-allocated storage, overwriting the
    previous snapshot in place. Two snapshots at different LSTM states
    share storage (same data_ptr) but hold different values — that's the
    zero-alloc steady state the P2P consumer relies on.
    """
    rp, policy = _build_rollout_policy(device)
    zero_dones = torch.zeros(N, dtype=torch.bool, device=device)

    rp.act(_make_obs(1, device), critic_obs=None)
    rp.snapshot_rnn_state()
    snap = rp.capture_rnn_state()
    ptr0 = snap["_rnn_actor_0"].untyped_storage().data_ptr()
    val0 = snap["_rnn_actor_0"].detach().clone()

    policy.reset(zero_dones)
    rp.act(_make_obs(2, device), critic_obs=None)
    rp.snapshot_rnn_state()
    ptr1 = rp.capture_rnn_state()["_rnn_actor_0"].untyped_storage().data_ptr()

    # Stable storage: same buffer reused across snapshots (no fresh alloc).
    assert ptr0 == ptr1
    # ...but it now holds the newer live state, overwritten in place.
    assert not torch.equal(rp.capture_rnn_state()["_rnn_actor_0"], val0)


@pytest.mark.parametrize("device", DEVICES)
def test_capture_rnn_state_reuses_storage(device: str):
    """Same dict + same per-key data_ptr across snapshot calls."""
    rp, policy = _build_rollout_policy(device)
    zero_dones = torch.zeros(N, dtype=torch.bool, device=device)

    rp.act(_make_obs(10, device), critic_obs=None)
    rp.snapshot_rnn_state()
    snap_a = rp.capture_rnn_state()
    ptr_a = snap_a["_rnn_actor_0"].untyped_storage().data_ptr()
    for t in range(1, T):
        rp.act(_make_obs(10 + t, device), critic_obs=None)
        policy.reset(zero_dones)

    rp.act(_make_obs(100, device), critic_obs=None)
    rp.snapshot_rnn_state()
    snap_b = rp.capture_rnn_state()
    ptr_b = snap_b["_rnn_actor_0"].untyped_storage().data_ptr()

    assert snap_a is snap_b
    assert ptr_a == ptr_b


@pytest.mark.parametrize("device", DEVICES)
def test_capture_rnn_state_unchanged_by_later_acts(device: str):
    """A snapshot equals the live recurrent state at the moment of
    ``snapshot_rnn_state`` and is NOT mutated by subsequent ``act()``
    calls — only by the next ``snapshot_rnn_state``. Learner BPTT
    consumes the captured window-initial state, so plain ``act()`` must
    not perturb it.
    """
    rp, policy = _build_rollout_policy(device)
    zero_dones = torch.zeros(N, dtype=torch.bool, device=device)

    rp.act(_make_obs(42, device), critic_obs=None)
    rp.snapshot_rnn_state()
    snap = rp.capture_rnn_state()
    # The snapshot is the live (layers, N, units) state moved env-major.
    h_live, c_live = policy.get_hidden_states()
    expected_h = h_live.permute(1, 0, 2).detach().clone()
    expected_c = c_live.permute(1, 0, 2).detach().clone()

    for t in range(1, T):
        policy.reset(zero_dones)
        rp.act(_make_obs(42 + t, device), critic_obs=None)  # no new snapshot

    torch.testing.assert_close(snap["_rnn_actor_0"], expected_h)
    torch.testing.assert_close(snap["_rnn_actor_1"], expected_c)
