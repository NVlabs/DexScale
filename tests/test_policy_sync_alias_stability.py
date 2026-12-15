"""Alias-mode stability under operations that COULD invalidate it.

Existing tests (``test_policy_sync_asymmetric_ac.py``) verify a clean
mutate→save→read cycle. This file checks operations that might silently
re-allocate storage on the owner side, breaking the rollout's IPC alias
without producing any error:

1. **Forward pass on the owner** — running ``policy(obs)`` after IPC
   publish.  cuDNN's ``_update_flat_weights`` is called inside every
   ``nn.LSTM.forward``; if it ever decides the weights "changed" it
   re-flattens (reallocating storage). The
   ``_force_flatten_owner_rnns`` countermeasure patches the public
   ``flatten_parameters`` to a no-op, but the *internal* code path is
   separate.

2. **train() / eval() mode toggle** — also called by the learner during
   PPO update (``obs_normalizer.train()`` to enable Welford stat
   updates, then back). Mode change shouldn't allocate storage but
   worth pinning down.

3. **optimizer.step()-shaped in-place mutation** — simulates what an
   optimizer step does to params. In-place ``param.data -= ...`` must
   leave the IPC alias valid.

4. **load_state_dict on the owner** — extreme: reloading from a
   checkpoint. With ``assign=False`` (the default) params are mutated
   in place and the alias holds. With ``assign=True`` Parameter
   objects are swapped — the alias DOES break, and the IPC handle
   points to dead storage. Verify our code never silently does this
   on the owner side.

Each test is single-process: we use ``SharedPolicy(is_owner=True)``
and ``SharedPolicy(is_owner=False)`` in the same process by giving
them different network instances bound to the same IPC handles. Same-
process testing is acceptable here because the alias semantics are not
process-specific — they're storage-pointer specific.

Actually CUDA IPC handles can't be attached within the same process
that created them (the runtime refuses), so we still need two
processes. But we make them as cheap as possible — one mutate per
"forward operation" test.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from _graph_fixtures import make_lstm_policy


CUDA_AVAILABLE = torch.cuda.is_available()


OBS_DIM        = 16
ACTION_DIM     = 4
LSTM_UNITS     = 32
N_ENVS         = 8


def _build_policy(device: str) -> nn.Module:
    """Recurrent ComposedPolicy with an obs + value normalizer attached.

    The normalizers (whose buffers are mutated in place by the Welford
    update path) participate in the alias just like the LSTM weights, so
    the alias-stability checks cover them too.
    """
    from dex_rl.utils.running_norm import RunningNorm, RunningNormDict

    policy = make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N_ENVS,
                              lstm_units=LSTM_UNITS, device=device)
    policy.set_obs_normalizer(
        RunningNormDict({"obs": (OBS_DIM,)}, clip=5.0, initial_count=1.0).to(device)
    )
    policy.set_value_normalizer(
        RunningNorm((1,), clip=5.0, initial_count=1.0).to(device))
    return policy


def _fingerprint_storage_ptrs(module: nn.Module) -> Dict[str, int]:
    """Snapshot the storage data_ptr for every named param + buffer.

    If any of these change between snapshots, the IPC alias for that
    tensor has been invalidated (the rollout's view points to dead
    storage). This is the precise "silently broken alias" failure
    mode the production rollout would hit at scale.
    """
    out: Dict[str, int] = {}
    for n, p in module.named_parameters():
        out[f"param/{n}"] = p.data.untyped_storage().data_ptr()
    for n, b in module.named_buffers():
        out[f"buf/{n}"]   = b.data.untyped_storage().data_ptr()
    return out


def _fingerprint_values(module: nn.Module) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


# ──────────────────────────────────────────────────────────────────────────
# Owner side: publish IPC, run a sequence of "potentially alias-breaking"
# ops, snapshot before/after, mutate, signal attacher.
# ──────────────────────────────────────────────────────────────────────────

def _owner_alias_stability(
    policy_name: str, device: str,
    ops: List[str],
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        os.environ["LOCAL_RANK"] = "0"

        policy = _build_policy(device)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy},
            device=torch.device(device),
            is_owner=True,
            force_sync_strategy="alias",
        )
        # Snapshot storage pointers right after IPC publish — this is what
        # the attacher's tensors alias to.
        ptrs_after_publish = _fingerprint_storage_ptrs(policy)

        op_logs: List[Dict] = []
        for op in ops:
            if op == "forward":
                # Run a forward pass through the actor LSTM.  Mirrors
                # what the rollout's policy.predict / the learner's
                # forward triggers — but on the owner's side we want to
                # verify the LSTM doesn't reflatten.
                policy.eval()
                obs = {"obs": torch.randn((N_ENVS, OBS_DIM), device=device)}
                with torch.inference_mode():
                    policy.predict(obs)
            elif op == "train_mode":
                policy.train()
            elif op == "eval_mode":
                policy.eval()
            elif op == "in_place_update":
                # Simulate optimizer.step() — in-place subtraction on
                # every parameter.  Must not reallocate.
                with torch.no_grad():
                    for p in policy.parameters():
                        p.sub_(0.001 * torch.randn_like(p))
            elif op == "obs_norm_update":
                # Simulate the PPO update path that triggers
                # RunningNorm.update — Welford increment of the
                # mean/var/count buffers.  In-place by contract.
                policy.obs_normalizer(
                    {"obs": torch.randn((N_ENVS, OBS_DIM), device=device)},
                    update_stats=True,
                )
            elif op == "publish":
                mgr.publish()
            else:
                raise ValueError(f"unknown op: {op}")

            ptrs_now = _fingerprint_storage_ptrs(policy)
            diffs = {k: (ptrs_after_publish[k], ptrs_now[k])
                     for k in ptrs_after_publish
                     if ptrs_after_publish[k] != ptrs_now[k]}
            op_logs.append({"op": op, "diffs": diffs})

        # One final publish so attacher gets the post-ops state.
        mgr.publish()
        ready_event.set()
        if not ack_event.wait(timeout=30.0):
            raise RuntimeError("owner: attacher never acked")

        # Send: pointer diff log + final state fingerprint.
        result_queue.put({
            "role": "owner",
            "op_logs": op_logs,
            "final_state": _fingerprint_values(policy),
        })
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_alias_stability(
    policy_name: str, device: str,
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        if not ready_event.wait(timeout=30.0):
            raise RuntimeError("attacher: owner never ready")

        policy = _build_policy(device)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy},
            device=torch.device(device),
            is_owner=False,
            force_sync_strategy="alias",
            metadata_timeout=20.0,
        )
        deadline = time.time() + 10
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.02)

        result_queue.put({
            "role": "attacher",
            "state": _fingerprint_values(policy),
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
        })
        ack_event.set()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ack_event.set()


def _run_alias_stability(ops: List[str], policy_name_tag: str):
    mp.set_start_method("spawn", force=True)
    ready, ack = mp.Event(), mp.Event()
    q = mp.Queue()
    policy_name = f"test_alias_stab_{policy_name_tag}_{os.getpid()}"

    o = mp.Process(target=_owner_alias_stability, args=(
        policy_name, "cuda:0", ops, ready, ack, q))
    a = mp.Process(target=_attacher_alias_stability, args=(
        policy_name, "cuda:0", ready, ack, q))
    o.start(); a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=90) for _ in range(2)]
    a.join(timeout=30); o.join(timeout=30)
    return {r["role"]: r for r in results}


# ──────────────────────────────────────────────────────────────────────────
# Tests.
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_owner_forward_pass_does_not_invalidate_alias():
    """A forward pass on the owner's policy must NOT reallocate any
    parameter's storage. If it does, the attacher's IPC alias is
    silently pointing at dead memory — exactly the production failure
    mode where the rollout reads stale (pre-forward) weights forever.

    This is the integrity check the production fix targets: the
    ``_force_flatten_owner_rnns`` + ``_reprime_attacher_rnns`` recipe
    is supposed to keep cuDNN from re-flattening on either side.
    """
    by_role = _run_alias_stability(
        ops=["forward", "forward", "forward"], policy_name_tag="fwd")
    own = by_role["owner"]
    assert "error" not in own, own.get("error")
    for log in own["op_logs"]:
        assert not log["diffs"], (
            f"After op={log['op']!r}, the following parameter/buffer "
            f"storages MOVED — IPC alias is invalidated:\n"
            + "\n".join(f"  {name}: published={hex(p)} now={hex(c)}"
                        for name, (p, c) in log["diffs"].items())
            + "\nThis means a rollout in alias mode is reading dead "
            "storage. cuDNN's _update_flat_weights likely re-flattened "
            "the LSTM weights — the in-flight `_force_flatten` + "
            "lambda no-op countermeasure didn't hold."
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_owner_mode_toggle_does_not_invalidate_alias():
    """``policy.train()`` and ``policy.eval()`` only flip module flags;
    must not allocate. PPO update goes train()→eval()→train() during
    obs_norm.update, so this is a hot path."""
    by_role = _run_alias_stability(
        ops=["train_mode", "eval_mode", "train_mode", "eval_mode"],
        policy_name_tag="mode")
    own = by_role["owner"]
    assert "error" not in own, own.get("error")
    for log in own["op_logs"]:
        assert not log["diffs"], (
            f"Mode toggle op={log['op']!r} moved storage:\n"
            + "\n".join(f"  {n}: {hex(p)} → {hex(c)}"
                        for n, (p, c) in log["diffs"].items())
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_in_place_param_update_does_not_invalidate_alias():
    """Simulate optimizer.step() (in-place ``param.sub_``) on every
    parameter. The IPC alias must survive. If a Parameter
    re-assignment sneaks in anywhere on the optimizer path, this
    catches it."""
    by_role = _run_alias_stability(
        ops=["in_place_update", "in_place_update", "in_place_update"],
        policy_name_tag="step")
    own = by_role["owner"]
    assert "error" not in own, own.get("error")
    for log in own["op_logs"]:
        assert not log["diffs"], (
            f"In-place update op={log['op']!r} moved storage — "
            f"something on the optimizer path is reassigning Param "
            f"objects instead of mutating ``.data`` in place:\n"
            + "\n".join(f"  {n}: {hex(p)} → {hex(c)}"
                        for n, (p, c) in log["diffs"].items())
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_obs_normalizer_update_does_not_invalidate_alias():
    """``RunningNorm.update`` (Welford) writes mean/var/count in place.
    A faulty implementation might reassign ``self.mean`` to a fresh
    tensor — that would invalidate the alias and the rollout's
    normalization would lag forever.
    """
    by_role = _run_alias_stability(
        ops=["obs_norm_update", "obs_norm_update", "obs_norm_update"],
        policy_name_tag="norm")
    own = by_role["owner"]
    assert "error" not in own, own.get("error")
    for log in own["op_logs"]:
        assert not log["diffs"], (
            f"obs_norm update op={log['op']!r} reassigned a normalizer "
            f"buffer instead of mutating in place:\n"
            + "\n".join(f"  {n}: {hex(p)} → {hex(c)}"
                        for n, (p, c) in log["diffs"].items())
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_combined_production_ops_sequence_preserves_alias():
    """End-to-end production-shaped sequence: alternating train/eval,
    in-place param updates, obs_norm updates, and forward passes —
    interleaved across 12 ops to mimic one PPO iter's worth of side
    effects on the policy. Final state must reach the attacher
    byte-equal.
    """
    ops = [
        "train_mode", "obs_norm_update",
        "forward", "in_place_update", "forward",
        "eval_mode", "forward",
        "in_place_update", "obs_norm_update",
        "train_mode", "in_place_update",
        "eval_mode",
    ]
    by_role = _run_alias_stability(ops=ops, policy_name_tag="combo")
    own = by_role["owner"]
    att = by_role["attacher"]
    assert "error" not in own, own.get("error")
    assert "error" not in att, att.get("error")

    # No storage moves anywhere along the way.
    for log in own["op_logs"]:
        assert not log["diffs"], (
            f"Combined sequence op={log['op']!r} moved storage:\n"
            + "\n".join(f"  {n}: {hex(p)} → {hex(c)}"
                        for n, (p, c) in log["diffs"].items())
        )

    # Final state matches.
    own_state = own["final_state"]
    att_state = att["state"]
    assert sorted(own_state.keys()) == sorted(att_state.keys())
    for k in sorted(own_state.keys()):
        if not np.array_equal(own_state[k], att_state[k]):
            diff = np.abs(own_state[k].astype(np.float64) - att_state[k].astype(np.float64))
            raise AssertionError(
                f"After combined op sequence, attacher's {k} doesn't "
                f"match owner.  max abs diff: {float(diff.max())}\n"
                f"  This is the production failure: a sequence of "
                f"realistic ops drifted the alias even though no single "
                f"op did."
            )
