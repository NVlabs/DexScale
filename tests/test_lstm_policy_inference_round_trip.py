"""Asymmetric AC inference round-trip — real dex_rl graph LSTM components.

Replicates the dextrah-style asymmetric AC setup (recurrent ``ComposedPolicy``
+ recurrent ``Critic`` + RunningNormDict + RunningNorm) and verifies
the core PPO invariant:

    rollout's per-step ``predict`` log_prob MUST equal the learner's BPTT
    ``forward`` log_prob when weights, RNN initial state, and normalizer
    state are held constant.

If this round-trip fails, then even with no IPC, no weight movement, and no
normalizer change, the rollout (per-step ``predict``) and the learner (BPTT
``forward`` over the full sequence) produce different log_probs on the same
data — a smoking-gun LSTM trajectory-reconstruction bug.

Uses **real** graph blocks (LSTMEncoderBlock + GaussianActionHeadBlock +
LinearValueHeadBlock) that hit cuDNN's per-step vs sequence kernels.

Three independent tests:
  1. Eval-mode obs_normalizer: rolls out + evaluates with normalizer held
     constant. Pure LSTM per-step vs BPTT consistency.
  2. Priv_critic per-step vs BPTT: same, for the SEPARATE critic LSTM.
  3. Train-mode obs_normalizer (iter-0): documents the iter-0 mb-0 drift
     magnitude (no strict assertion).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _graph_fixtures import make_lstm_policy, make_lstm_priv_critic


CUDA_AVAILABLE = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_normalizers(policy, priv_critic, obs_dim, critic_obs_dim, device,
                        *, set_to_data_stats=True):
    """Attach RunningNormDict (policy obs), RunningNorm (policy value), and
    RunningNorm (priv_critic obs). With ``set_to_data_stats=True`` the running
    stats start non-trivial so a stray mb-0 update doesn't shift them."""
    from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
    obs_norm = RunningNormDict({"obs": (obs_dim,)}, clip=5.0,
                               initial_count=1.0).to(device)
    val_norm = RunningNorm((1,), clip=5.0, initial_count=1.0).to(device)
    if set_to_data_stats:
        with torch.no_grad():
            obs_norm.norms["obs"].mean.fill_(0.5)
            obs_norm.norms["obs"].var.fill_(2.0)
            obs_norm.norms["obs"].count.fill_(100000.0)
            val_norm.mean.fill_(0.0)
            val_norm.var.fill_(1.0)
            val_norm.count.fill_(100000.0)
    policy.set_obs_normalizer(obs_norm)
    policy.set_value_normalizer(val_norm)
    policy.eval()
    pc_obs_norm = None
    if priv_critic is not None:
        pc_obs_norm = priv_critic.obs_normalizer  # attached in __init__
        if set_to_data_stats and pc_obs_norm is not None:
            with torch.no_grad():
                pc_obs_norm.mean.fill_(0.3)
                pc_obs_norm.var.fill_(1.5)
                pc_obs_norm.count.fill_(100000.0)
        priv_critic.eval()
    return obs_norm, val_norm, pc_obs_norm


def _zeroed_rnn_initial(policy):
    """Clear state, force a zero-state init, return a clone of (h, c)."""
    policy.clear_state()
    h, c = policy.get_hidden_states()      # lazy-inits to zeros
    return h.detach().clone(), c.detach().clone()


# ---------------------------------------------------------------------------
# Test 1: LSTM trajectory reconstruction — the cleanest invariant
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_policy_log_prob_round_trip_eval_mode():
    """rollout per-step ``predict`` log_prob MUST equal learner BPTT
    ``forward`` log_prob (same weights, obs, actions, rnn_initial,
    eval-mode normalizer). Failure = LSTM per-step vs BPTT divergence."""
    torch.manual_seed(0)
    device = "cuda:0"
    obs_dim, critic_obs_dim, action_dim = 16, 24, 4
    lstm_units = 32
    T, N = 8, 4

    policy = make_lstm_policy(obs_dim, action_dim, num_envs=N,
                              lstm_units=lstm_units, device=device)
    priv_critic = make_lstm_priv_critic(critic_obs_dim, num_envs=N,
                                        lstm_units=lstm_units, device=device)
    _attach_normalizers(policy, priv_critic, obs_dim, critic_obs_dim, device)

    # === Rollout-style per-step ===
    torch.manual_seed(7)
    rnn_h_initial, rnn_c_initial = _zeroed_rnn_initial(policy)

    obs_traj, action_traj, log_prob_traj = [], [], []
    with torch.no_grad():
        for _ in range(T):
            obs = torch.randn(N, obs_dim, device=device)
            obs_traj.append(obs)
            out = policy.predict({"obs": obs})
            action_traj.append(out["action"])
            log_prob_traj.append(out["log_prob"])

    obs_seq = torch.stack(obs_traj)                 # (T, N, obs_dim)
    action_seq = torch.stack(action_traj)
    log_prob_per_step = torch.stack(log_prob_traj)  # (T, N)

    # === Learner-style BPTT ===
    # Set the rollout's initial RNN state, then run forward over the full
    # (N, T, D) sequence scoring the recorded actions.
    policy.set_hidden_states(rnn_h_initial, rnn_c_initial)
    obs_bptt = obs_seq.transpose(0, 1).contiguous()           # (N, T, obs_dim)
    action_bptt = action_seq.transpose(0, 1).contiguous()     # (N, T, action_dim)
    with torch.no_grad():
        out_bptt = policy.forward({"obs": obs_bptt, "action": action_bptt})
    log_prob_bptt = out_bptt["log_prob"].reshape(N, T).transpose(0, 1)  # (T, N)

    diff = (log_prob_per_step - log_prob_bptt).abs()
    max_diff = diff.max().item()
    print(f"  log_prob per-step vs BPTT: max_diff={max_diff:.6g}, "
          f"mean_diff={diff.mean().item():.6g}")

    assert max_diff < 1e-3, (
        f"LSTM trajectory reconstruction FAILED. per-step (rollout) and BPTT "
        f"(learner) log_prob differ by {max_diff:.6g} (max). Same weights, obs, "
        f"actions, rnn_initial — they should match to fp precision.\n"
        f"per_step: {log_prob_per_step.flatten()[:5].tolist()}\n"
        f"bptt:     {log_prob_bptt.flatten()[:5].tolist()}"
    )


# ---------------------------------------------------------------------------
# Test 2: priv_critic per-step vs BPTT
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_priv_critic_value_round_trip_eval_mode():
    """priv_critic per-step ``estimate`` value MUST equal the BPTT forward
    over the full critic_obs sequence when obs_normalizer is held constant."""
    torch.manual_seed(0)
    device = "cuda:0"
    critic_obs_dim = 24
    lstm_units = 32
    T, N = 8, 4

    priv_critic = make_lstm_priv_critic(critic_obs_dim, num_envs=N,
                                        lstm_units=lstm_units, device=device)
    _attach_normalizers(make_lstm_policy(16, 4, num_envs=N, device=device),
                        priv_critic, 16, critic_obs_dim, device)

    # === Rollout per-step ===
    torch.manual_seed(7)
    priv_critic.graph.clear_state()
    h0, c0 = priv_critic.get_hidden_states()  # zero-init
    rnn_h_initial, rnn_c_initial = h0.detach().clone(), c0.detach().clone()

    critic_obs_traj, value_traj = [], []
    with torch.no_grad():
        for _ in range(T):
            critic_obs = torch.randn(N, critic_obs_dim, device=device)
            critic_obs_traj.append(critic_obs)
            value_traj.append(priv_critic.estimate(critic_obs))

    critic_obs_seq = torch.stack(critic_obs_traj)   # (T, N, critic_obs_dim)
    value_per_step = torch.stack(value_traj)        # (T, N) or (T, N, 1)

    # === Learner BPTT ===
    # Normalize the same way estimate does, set initial state, forward the seq.
    critic_obs_norm = priv_critic.obs_normalizer.normalize(critic_obs_seq.float())
    x = critic_obs_norm.transpose(0, 1).contiguous()  # (N, T, D)
    priv_critic.set_hidden_states(rnn_h_initial, rnn_c_initial)
    with torch.no_grad():
        value_bptt = priv_critic.graph.forward({"critic_obs": x})["value"]
    value_bptt = value_bptt.reshape(N, T).transpose(0, 1)  # (T, N)

    diff = (value_per_step.reshape(T, N) - value_bptt).abs()
    max_diff = diff.max().item()
    print(f"  priv_critic per-step vs BPTT: max_diff={max_diff:.6g}, "
          f"mean_diff={diff.mean().item():.6g}")

    assert max_diff < 1e-3, (
        f"priv_critic trajectory reconstruction FAILED. max_diff={max_diff:.6g}. "
        f"per-step estimate doesn't match BPTT forward on the same inputs/weights "
        f"— GAE returns from stored values wouldn't match the learner's."
    )


# ---------------------------------------------------------------------------
# Test 3: documents the obs_normalizer.train() iter-0 effect
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_iter0_obs_normalizer_train_mode_log_prob_drift():
    """iter-0 mb-0: PPO runs the policy in train() so the first forward
    updates the obs-normalizer stats AND normalizes — log_prob_old (rollout)
    and log_prob_new (learner) operate on DIFFERENT normalizations. This
    quantifies the drift magnitude (no strict assertion)."""
    torch.manual_seed(0)
    device = "cuda:0"
    obs_dim, action_dim = 16, 4
    lstm_units = 32
    T, N = 8, 4

    policy = make_lstm_policy(obs_dim, action_dim, num_envs=N,
                              lstm_units=lstm_units, device=device)
    # INITIAL (trivial) obs_normalizer stats — the iter-0 case.
    _attach_normalizers(policy, None, obs_dim, 0, device,
                        set_to_data_stats=False)

    torch.manual_seed(7)
    rnn_h_initial, rnn_c_initial = _zeroed_rnn_initial(policy)

    obs_traj, action_traj, log_prob_traj = [], [], []
    with torch.no_grad():
        for _ in range(T):
            obs = torch.randn(N, obs_dim, device=device) * 2 + 0.5
            obs_traj.append(obs)
            out = policy.predict({"obs": obs})
            action_traj.append(out["action"])
            log_prob_traj.append(out["log_prob"])

    obs_seq = torch.stack(obs_traj)
    action_seq = torch.stack(action_traj)
    log_prob_per_step = torch.stack(log_prob_traj)

    # Learner-side: simulate mb 0 (train() → normalizer update_stats=True).
    policy.train()
    policy.set_hidden_states(rnn_h_initial, rnn_c_initial)
    obs_bptt = obs_seq.transpose(0, 1).contiguous()
    action_bptt = action_seq.transpose(0, 1).contiguous()
    with torch.no_grad():
        out_bptt = policy.forward({"obs": obs_bptt, "action": action_bptt})
    log_prob_bptt = out_bptt["log_prob"].reshape(N, T).transpose(0, 1)

    diff = (log_prob_per_step - log_prob_bptt).abs()
    print(f"  iter-0 train-mode log_prob drift: max={diff.max().item():.6g}, "
          f"mean={diff.mean().item():.6g}")
    # No strict assertion — documents the quirk's magnitude.
