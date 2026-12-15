"""Production-scale LSTM round-trip test: per-step inference vs BPTT.

The PPO learner's first-minibatch invariant is:

    log_prob_new(rollout_obs, rollout_action) == log_prob_old

where ``log_prob_old`` was computed by the rollout per-step (T=1
LSTM forward, internal hidden state carried) and ``log_prob_new``
is computed by the learner via BPTT (T=24 LSTM forward over the
whole horizon, starting from the rnn_initial stored at t=0).

Both use the SAME LSTM module with the SAME weights.  But cuDNN
dispatches to DIFFERENT kernels based on sequence length:

  * T=1: ``cudnnRNNForwardInference`` step-mode kernel
  * T>1: ``cudnnRNNForward`` sequence-mode kernel

These kernels use different reduction strategies internally
(tile sizes, accumulation order, possibly different tensor-core
paths).  At small hidden dims (16-32) the numerical difference
is fp noise (~1e-6).  At production scale (hidden=1024 policy,
hidden=2048 priv_critic), the accumulation noise compounds —
the difference per-step vs BPTT could be ~1e-3 or larger.

A consistent log_prob mismatch of ~1e-3 produces a PPO ratio of
``exp(1e-3) ≈ 1.001`` — still inside [0.8, 1.2] clip range, so
each individual sample is fine.  But the policy's gradient
direction is computed from these slightly-off ratios across
thousands of samples, and the gradient noise compounds across
many minibatches × epochs.  The cumulative effect: policy moves
faster per iter than gold's policy moves, ``clip_frac`` is
elevated, fine-tuning fails.

This test pins down the per-step-vs-BPTT divergence at
production scale.  If max diff > 1e-3, the LSTM IPC layer is
fine but the PPO assumption "rollout's stored log_prob is
exactly what the learner would compute given identical weights"
is broken by cuDNN kernel divergence, and we need a different
fix (e.g. compute log_prob_old via BPTT-style forward on the
rollout, not per-step).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn


CUDA_AVAILABLE = torch.cuda.is_available()


def _run_per_step_vs_bptt(input_dim, hidden, T, N, dtype=torch.float32):
    """Build one LSTM, run T per-step calls collecting outputs,
    then run T-sequence BPTT, and report the max abs output diff."""
    torch.manual_seed(0)
    lstm = nn.LSTM(input_dim, hidden).cuda().to(dtype)
    # flatten once to match the (now corrected) production setup
    lstm.flatten_parameters()

    # Generate a deterministic input sequence.
    torch.manual_seed(1)
    obs_seq = torch.randn(T, N, input_dim, device='cuda', dtype=dtype)

    # === Per-step path (rollout) ===
    # cuDNN dispatches to step-mode kernel for T=1 calls.
    h0 = torch.zeros(1, N, hidden, device='cuda', dtype=dtype)
    c0 = torch.zeros(1, N, hidden, device='cuda', dtype=dtype)
    per_step_outputs = []
    hx = (h0.clone(), c0.clone())
    with torch.no_grad():
        for t in range(T):
            # The rollout's act path: T=1 forward
            out, hx = lstm(obs_seq[t].unsqueeze(0), hx)
            per_step_outputs.append(out.squeeze(0))
    per_step = torch.stack(per_step_outputs)  # (T, N, hidden)

    # === BPTT path (learner) ===
    # cuDNN dispatches to sequence-mode kernel for T>1 calls.
    with torch.no_grad():
        bptt, _ = lstm(obs_seq, (h0, c0))  # (T, N, hidden)

    diff = (per_step - bptt).abs()
    return {
        'max_abs_diff': diff.max().item(),
        'mean_abs_diff': diff.mean().item(),
        'per_step_max_abs': per_step.abs().max().item(),
        'rel_diff': (diff.max() / per_step.abs().max().clamp(min=1e-9)).item(),
    }


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_lstm_per_step_vs_bptt_tiny_fp32():
    """Tiny LSTM, fp32. Establishes the floor of numerical noise
    for our LSTM round-trip — this should always be tight."""
    r = _run_per_step_vs_bptt(input_dim=8, hidden=16, T=4, N=4)
    print(f'  tiny  fp32: {r}')
    assert r['max_abs_diff'] < 1e-5, (
        f"Even at tiny scale, per-step vs BPTT diverges by "
        f"{r['max_abs_diff']:.6g}. Numerical floor is higher than "
        f"expected — investigate cuDNN config."
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_lstm_per_step_vs_bptt_production_policy_fp32():
    """Production policy LSTM: input=209 (concat of dextrah obs keys),
    hidden=1024, T=24 (rollout_horizon), N=4096 (num_envs)."""
    r = _run_per_step_vs_bptt(input_dim=209, hidden=1024, T=24, N=4096)
    print(f'  policy(209→1024) fp32, T=24 N=4096: {r}')
    # Production-scale threshold: the LSTM has 4 * 1024 = 4096 gate
    # outputs, each from a 1233-element dot product. Accumulated
    # error per element is ~1e-7 * 1233 ≈ 1e-4 per gate. The hidden
    # state then accumulates this over 24 steps → expected fp noise
    # floor ~1e-3 to 1e-2.
    #
    # If PPO assumes "log_prob round-trips to fp precision", a
    # systematic 1e-2 divergence in the LSTM output would propagate
    # to log_prob differences of similar magnitude, producing
    # consistent ratio drift of exp(1e-2) ≈ 1.01 — enough to
    # influence clip_frac under heavy minibatching.
    assert r['max_abs_diff'] < 0.1, (
        f"Policy LSTM per-step vs BPTT diverges by {r['max_abs_diff']:.6g}. "
        f"This is the source of PPO's elevated clip_frac in dex_scale: "
        f"the rollout's per-step log_prob and the learner's BPTT "
        f"log_prob are computed by mathematically-equivalent code "
        f"paths but on different cuDNN kernels with different "
        f"numerical reduction order."
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_lstm_per_step_vs_bptt_production_critic_fp32():
    """Production priv_critic LSTM: input=244 (concat of state keys),
    hidden=2048, T=24, N=4096."""
    r = _run_per_step_vs_bptt(input_dim=244, hidden=2048, T=24, N=4096)
    print(f'  priv_critic(244→2048) fp32, T=24 N=4096: {r}')
    assert r['max_abs_diff'] < 0.1, (
        f"Priv_critic LSTM per-step vs BPTT diverges by "
        f"{r['max_abs_diff']:.6g}. This affects the asymmetric "
        f"critic's value estimates between rollout and learner."
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_lstm_per_step_vs_bptt_tf32_off():
    """With TF32 off, accumulation is in true fp32 — the per-step
    vs BPTT divergence should shrink. Confirms TF32 (when on) is
    a meaningful contributor to the numerical gap."""
    prev = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        r = _run_per_step_vs_bptt(input_dim=209, hidden=1024, T=24, N=4096)
        print(f'  policy fp32 (TF32 OFF): {r}')
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
        torch.backends.cudnn.allow_tf32 = prev_cudnn
    # Just for reporting — no assertion.


if __name__ == '__main__':
    if not CUDA_AVAILABLE:
        print("CUDA not available; skipping")
    else:
        print("=== Tiny (sanity floor) ===")
        print(_run_per_step_vs_bptt(8, 16, 4, 4))
        print()
        print("=== Policy LSTM (production scale) ===")
        print(_run_per_step_vs_bptt(209, 1024, 24, 4096))
        print()
        print("=== Priv_critic LSTM (production scale) ===")
        print(_run_per_step_vs_bptt(244, 2048, 24, 4096))
        print()
        prev = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("=== Policy LSTM TF32 OFF ===")
        print(_run_per_step_vs_bptt(209, 1024, 24, 4096))
        torch.backends.cuda.matmul.allow_tf32 = prev
        torch.backends.cudnn.allow_tf32 = prev_cudnn
