"""Deep cross-process policy sync tests for the post-BlockGraph stack.

The production deployment uses SharedPolicy to share BOTH the policy
(a recurrent ``ComposedPolicy`` — LSTM encoder + Gaussian action head +
value head) AND a separate privileged critic (``Critic``, whose
bare ``.graph`` BlockGraph is what IPC publishes as ``central_value_net``)
between the learner and rollout processes.

What this file covers (post-refactor — the legacy LSTMComposedPolicy /
LSTMBackbone / ValueNet classes are gone, replaced by the BlockGraph
has-a design):

1. **Full state_dict round-trip** for the production stack: the recurrent
   ``ComposedPolicy`` (LSTM encoder + GaussianActionHeadBlock +
   LinearValueHeadBlock) AND a separate ``Critic`` (LSTM encoder
   + value head + RunningNorm obs_normalizer). Every parameter and every
   statistic mutated; every state_dict tensor verified after sync.
2. **Iterative sync stability** — 30 successive (mutate->save->load->verify)
   cycles, including Welford-style normalizer updates that increment the
   running ``count`` buffer. Catches state drift / dangling reference bugs
   that don't surface in a single round-trip.
3. **Inference parity**: with policy + priv_critic both synced, the
   attacher's forward outputs must equal the owner's for the SAME obs
   (within fp noise). This is the contract the rollout actually depends on.

Each test runs in BOTH ``alias`` and ``copy`` modes by forcing the
strategy via ``force_sync_strategy``. Production multi-learner co-locates
rollout + learner per shard (alias); the May 21 single-learner config was
rollout-on-cuda:0 + learner-on-cuda:1 (copy). Both modes get covered.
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
from _graph_fixtures import make_lstm_policy, make_lstm_priv_critic


CUDA_AVAILABLE = torch.cuda.is_available()
TWO_GPUS_AVAILABLE = torch.cuda.is_available() and torch.cuda.device_count() >= 2


# ──────────────────────────────────────────────────────────────────────────
# Architecture knobs — small enough for fast tests.
# ──────────────────────────────────────────────────────────────────────────

OBS_DIM         = 16
ACTION_DIM      = 4
CRITIC_OBS_DIM  = 24
LSTM_UNITS      = 32
N_ENVS          = 8


# Builders: ComposedPolicy (shared as 'model'); priv_critic.graph (shared
# as 'central_value_net').

def _build_policy(device: str) -> nn.Module:
    """Recurrent ComposedPolicy (LSTM encoder + Gaussian + value head)."""
    return make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N_ENVS,
                            lstm_units=LSTM_UNITS, device=device)


def _build_priv_critic(device: str):
    """Critic wrapper. Use ``.graph`` for the shared module."""
    return make_lstm_priv_critic(CRITIC_OBS_DIM, num_envs=N_ENVS,
                                 lstm_units=LSTM_UNITS, device=device)


# ──────────────────────────────────────────────────────────────────────────
# Helpers: deterministic mutation + serialization.
# ──────────────────────────────────────────────────────────────────────────

def _mutate_all(module: nn.Module, seed: int) -> None:
    """Fill parameters and persistent floating-point buffers in ``module`` with a
    deterministic pattern derived from (seed, name).

    Buffers like ``count`` (scalar) and ``mean`` / ``var`` (per-dim) are
    all rewritten. Preserve the two Gaussian log-std configuration markers;
    round trips still verify the entire state_dict.
    """
    g = torch.Generator(device=next(module.parameters()).device)
    g.manual_seed(seed)
    persistent_names = module.state_dict().keys()
    with torch.no_grad():
        for name, p in module.named_parameters():
            scale = float(abs(hash(name)) % 7 + 1)
            p.copy_(scale * (torch.rand_like(p) - 0.5))
        for name, b in module.named_buffers():
            if (
                name in persistent_names
                and b.is_floating_point()
                and name.rsplit(".", 1)[-1] not in {"_free_log_std_space", "_free_log_std_bounds"}
            ):
                scale = float(abs(hash(name)) % 5 + 1)
                if "var" in name:
                    b.copy_(scale * torch.rand_like(b) + 0.1)
                elif "count" in name:
                    b.copy_(torch.full_like(b, float(seed + 1)))
                else:
                    b.copy_(scale * (torch.rand_like(b) - 0.5))


def _state_fingerprint(module: nn.Module) -> Dict[str, np.ndarray]:
    """Return numpy copies of every tensor in module.state_dict.

    Numpy because mp.Queue + CUDA tensors break when the sender exits
    before the receiver deserializes.
    """
    out: Dict[str, np.ndarray] = {}
    for k, v in module.state_dict().items():
        out[k] = v.detach().cpu().numpy().copy()
    return out


# ──────────────────────────────────────────────────────────────────────────
# Owner / attacher workers (full state_dict round-trip).
# ──────────────────────────────────────────────────────────────────────────

def _owner_worker_full_sd(
    policy_name: str, device: str,
    force_strategy: str, mutate_seed: int,
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        os.environ["LOCAL_RANK"] = "0"

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)

        _mutate_all(policy, mutate_seed)
        _mutate_all(priv.graph, mutate_seed + 1000)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=True,
            force_sync_strategy=force_strategy,
        )
        mgr.publish()
        ready_event.set()

        if not ack_event.wait(timeout=30.0):
            raise RuntimeError("owner: attacher never acked")

        owner_state = {
            "policy": _state_fingerprint(policy),
            "central_value_net": _state_fingerprint(priv.graph),
        }
        result_queue.put({"role": "owner", "state": owner_state,
                          "sync_strategy": getattr(mgr, "sync_strategy", "unknown")})
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_worker_full_sd(
    policy_name: str, device: str,
    force_strategy: str,
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        if not ready_event.wait(timeout=30.0):
            raise RuntimeError("attacher: owner never signaled ready")

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=False,
            force_sync_strategy=force_strategy,
            metadata_timeout=20.0,
        )
        deadline = time.time() + 20
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.05)

        attacher_state = {
            "policy": _state_fingerprint(policy),
            "central_value_net": _state_fingerprint(priv.graph),
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
            "version": mgr.current_version,
        }
        result_queue.put({"role": "attacher", "state": attacher_state})
        ack_event.set()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ack_event.set()


def _run_full_sd(policy_name: str,
                 owner_device: str, attacher_device: str,
                 force_strategy: str, mutate_seed: int):
    mp.set_start_method("spawn", force=True)
    ready, ack = mp.Event(), mp.Event()
    q = mp.Queue()
    o = mp.Process(target=_owner_worker_full_sd, args=(
        policy_name, owner_device, force_strategy, mutate_seed,
        ready, ack, q))
    a = mp.Process(target=_attacher_worker_full_sd, args=(
        policy_name, attacher_device, force_strategy,
        ready, ack, q))
    o.start(); a.start()
    # Drain before joining: a child cannot exit until its queued
    # payload is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=90) for _ in range(2)]
    a.join(timeout=30); o.join(timeout=30)
    return {r["role"]: r for r in results}


def _assert_states_match(owner_state, attacher_state):
    """Compare owner's state to attacher's state for both networks."""
    for net_name in ("policy", "central_value_net"):
        own = owner_state[net_name]
        att = attacher_state[net_name]
        own_keys = set(own.keys())
        att_keys = set(att.keys())
        if own_keys != att_keys:
            raise AssertionError(
                f"{net_name}: state_dict key mismatch.\n"
                f"  missing on attacher: {sorted(own_keys - att_keys)}\n"
                f"  extra on attacher:   {sorted(att_keys - own_keys)}"
            )
        for k in sorted(own_keys):
            o, a = own[k], att[k]
            if o.shape != a.shape:
                raise AssertionError(
                    f"{net_name}.{k}: shape mismatch — owner {o.shape}, "
                    f"attacher {a.shape}")
            if o.dtype != a.dtype:
                raise AssertionError(
                    f"{net_name}.{k}: dtype mismatch — owner {o.dtype}, "
                    f"attacher {a.dtype}")
            if not np.array_equal(o, a):
                diff = np.abs(o.astype(np.float64) - a.astype(np.float64))
                where = np.unravel_index(int(np.argmax(diff)), diff.shape)
                raise AssertionError(
                    f"{net_name}.{k} differs after policy sync.\n"
                    f"  shape={o.shape} dtype={o.dtype}\n"
                    f"  max abs diff: {float(diff.max())}\n"
                    f"  at index {where}: owner={o[where]} attacher={a[where]}\n"
                    f"  The SharedPolicy sync path lost or corrupted this "
                    f"tensor — rollout inference and learner update will disagree."
                )


# ──────────────────────────────────────────────────────────────────────────
# Tests: full state_dict round-trip, alias + copy modes.
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_full_state_dict_round_trip_alias_same_gpu():
    """ALIAS mode: owner publishes IPC handles pointing at training storage.
    Attacher attaches; its tensors share storage with the owner's. Every
    named tensor in both policy + priv_critic state_dict must reflect the
    owner's mutation after load_policy()."""
    by_role = _run_full_sd(
        policy_name=f"test_sync_alias_{os.getpid()}",
        owner_device="cuda:0", attacher_device="cuda:0",
        force_strategy="alias", mutate_seed=42,
    )
    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")
    own = by_role["owner"]["state"]
    att = by_role["attacher"]["state"]
    assert att["sync_strategy"] == "alias", (
        f"attacher landed in {att['sync_strategy']}, expected alias — "
        f"force_sync_strategy override didn't take")
    assert att["version"] >= 1, f"attacher saw no version bump: {att['version']}"
    _assert_states_match(own, att)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_full_state_dict_round_trip_copy_same_gpu():
    """COPY mode forced on same GPU: stresses the explicit copy path that
    ``load_policy`` runs in copy mode (vs. alias's no-op). Catches
    missing-key bugs where a tensor present in named_parameters /
    named_buffers isn't in the published shared_state."""
    by_role = _run_full_sd(
        policy_name=f"test_sync_copy_same_{os.getpid()}",
        owner_device="cuda:0", attacher_device="cuda:0",
        force_strategy="copy", mutate_seed=123,
    )
    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")
    own = by_role["owner"]["state"]
    att = by_role["attacher"]["state"]
    assert att["sync_strategy"] == "copy", (
        f"attacher landed in {att['sync_strategy']}, expected copy")
    _assert_states_match(own, att)


@pytest.mark.skipif(not TWO_GPUS_AVAILABLE,
                    reason="Requires 2 GPUs for cross-GPU copy mode")
def test_full_state_dict_round_trip_copy_cross_gpu():
    """COPY mode, cross-GPU: matches the May 21 production config
    (rollout_gpus=cuda:0, learner_gpus=cuda:1). Every tensor must cross
    GPU boundaries correctly and land byte-equal on the attacher's
    device."""
    by_role = _run_full_sd(
        policy_name=f"test_sync_copy_xgpu_{os.getpid()}",
        owner_device="cuda:1", attacher_device="cuda:0",
        force_strategy="copy", mutate_seed=7,
    )
    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")
    own = by_role["owner"]["state"]
    att = by_role["attacher"]["state"]
    _assert_states_match(own, att)


# ──────────────────────────────────────────────────────────────────────────
# Iterative sync stability.
# ──────────────────────────────────────────────────────────────────────────

def _owner_worker_iterative(
    policy_name: str, device: str, force_strategy: str,
    n_iters: int,
    iter_ready_events, iter_ack_events, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        os.environ["LOCAL_RANK"] = "0"

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=True,
            force_sync_strategy=force_strategy,
        )

        per_iter_fingerprints: List[Dict[str, Dict[str, np.ndarray]]] = []
        for i in range(n_iters):
            _mutate_all(policy, seed=1000 + i)
            _mutate_all(priv.graph, seed=2000 + i)
            mgr.publish()
            per_iter_fingerprints.append({
                "policy": _state_fingerprint(policy),
                "central_value_net": _state_fingerprint(priv.graph),
            })
            iter_ready_events[i].set()
            if not iter_ack_events[i].wait(timeout=20.0):
                raise RuntimeError(f"owner: attacher never acked iter {i}")

        result_queue.put({"role": "owner", "per_iter": per_iter_fingerprints})
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_worker_iterative(
    policy_name: str, device: str, force_strategy: str,
    n_iters: int,
    iter_ready_events, iter_ack_events, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)

        if not iter_ready_events[0].wait(timeout=30.0):
            raise RuntimeError("attacher: owner never ready")

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=False,
            force_sync_strategy=force_strategy,
            metadata_timeout=20.0,
        )
        per_iter_fingerprints: List[Dict[str, Dict[str, np.ndarray]]] = []

        deadline = time.time() + 10
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.02)
        per_iter_fingerprints.append({
            "policy": _state_fingerprint(policy),
            "central_value_net": _state_fingerprint(priv.graph),
        })
        iter_ack_events[0].set()

        for i in range(1, n_iters):
            if not iter_ready_events[i].wait(timeout=20.0):
                raise RuntimeError(f"attacher: owner never ready iter {i}")
            deadline = time.time() + 10
            while time.time() < deadline:
                if mgr.update_policy_if_needed():
                    break
                time.sleep(0.02)
            per_iter_fingerprints.append({
                "policy": _state_fingerprint(policy),
                "central_value_net": _state_fingerprint(priv.graph),
            })
            iter_ack_events[i].set()

        result_queue.put({"role": "attacher", "per_iter": per_iter_fingerprints,
                          "sync_strategy": getattr(mgr, "sync_strategy", "unknown")})
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        for ev in iter_ack_events:
            ev.set()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
@pytest.mark.parametrize("force_strategy", ["alias", "copy"])
def test_iterative_sync_stability(force_strategy):
    """30 successive sync cycles. Every iter the owner mutates parameters and statistics
    + bumps version; the attacher polls and re-reads. After every iter,
    attacher state must equal owner state for that iter."""
    n_iters = 30
    policy_name = f"test_sync_iter_{force_strategy}_{os.getpid()}"
    mp.set_start_method("spawn", force=True)
    iter_ready = [mp.Event() for _ in range(n_iters)]
    iter_ack   = [mp.Event() for _ in range(n_iters)]
    q = mp.Queue()

    o = mp.Process(target=_owner_worker_iterative, args=(
        policy_name, "cuda:0", force_strategy, n_iters,
        iter_ready, iter_ack, q))
    a = mp.Process(target=_attacher_worker_iterative, args=(
        policy_name, "cuda:0", force_strategy, n_iters,
        iter_ready, iter_ack, q))
    o.start(); a.start()
    # Drain before joining: a child cannot exit until its queued
    # payload is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=180) for _ in range(2)]
    a.join(timeout=30); o.join(timeout=30)
    by_role = {r["role"]: r for r in results}

    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")

    own_iters = by_role["owner"]["per_iter"]
    att_iters = by_role["attacher"]["per_iter"]
    assert len(own_iters) == n_iters
    assert len(att_iters) == n_iters

    for i, (own, att) in enumerate(zip(own_iters, att_iters)):
        try:
            _assert_states_match(own, att)
        except AssertionError as e:
            raise AssertionError(
                f"State divergence at iter {i} / {n_iters - 1} "
                f"(strategy={force_strategy}):\n{e}"
            ) from None


# Inference parity: owner + attacher forward on the same obs must match
# byte-exact after sync.

def _seed_obs(seed: int, device: str) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device); g.manual_seed(seed)
    return {"obs": torch.randn((N_ENVS, OBS_DIM), generator=g, device=device)}


def _seed_critic_obs(seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device=device); g.manual_seed(seed)
    return torch.randn((N_ENVS, CRITIC_OBS_DIM), generator=g, device=device)


def _policy_outputs(policy, priv, obs_seed: int, device: str):
    policy.eval(); priv.eval()
    obs = _seed_obs(obs_seed, device)
    cobs = _seed_critic_obs(obs_seed + 1, device)
    with torch.inference_mode():
        out = policy.predict(obs)
        mean = out["loc"].detach().clone()
        std = out["scale"].detach().clone()
        value = out["value"].detach().clone()
        priv_val = priv.estimate(cobs).detach().clone()
    return mean, std, value, priv_val


def _owner_worker_inference(
    policy_name: str, device: str, force_strategy: str, mutate_seed: int,
    obs_seed: int,
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        os.environ["LOCAL_RANK"] = "0"

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)
        _mutate_all(policy, mutate_seed)
        _mutate_all(priv.graph, mutate_seed + 1000)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=True,
            force_sync_strategy=force_strategy,
        )
        mgr.publish()

        mean, std, value, priv_val = _policy_outputs(policy, priv, obs_seed, device)

        ready_event.set()
        if not ack_event.wait(timeout=30.0):
            raise RuntimeError("owner: attacher never acked")

        result_queue.put({
            "role": "owner",
            "mean":  mean.cpu().numpy(),
            "std":   std.cpu().numpy(),
            "value": value.cpu().numpy(),
            "priv":  priv_val.cpu().numpy(),
        })
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_worker_inference(
    policy_name: str, device: str, force_strategy: str, obs_seed: int,
    ready_event, ack_event, result_queue,
):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        if not ready_event.wait(timeout=30.0):
            raise RuntimeError("attacher: owner never ready")

        policy = _build_policy(device)
        priv   = _build_priv_critic(device)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"policy": policy, "central_value_net": priv.graph},
            device=torch.device(device),
            is_owner=False,
            force_sync_strategy=force_strategy,
            metadata_timeout=20.0,
        )
        deadline = time.time() + 10
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.02)

        mean, std, value, priv_val = _policy_outputs(policy, priv, obs_seed, device)

        result_queue.put({
            "role": "attacher",
            "mean":  mean.cpu().numpy(),
            "std":   std.cpu().numpy(),
            "value": value.cpu().numpy(),
            "priv":  priv_val.cpu().numpy(),
        })
        ack_event.set()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ack_event.set()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
@pytest.mark.parametrize("force_strategy", ["alias", "copy"])
def test_inference_parity_after_sync(force_strategy):
    """The contract that matters in production: after policy IPC sync, if
    both sides run the same forward on the same obs, they get the same
    outputs.

    We compare:
      - Gaussian dist mean (``loc``)
      - Gaussian dist stddev (``scale`` — depends on the log_std param)
      - policy value-head output
      - priv_critic value output

    Any divergence means the rollout's recorded log_prob / value / dist
    params don't match what the learner would re-compute — exactly the
    kind of sync bug that produces flat training while leaving the PPO
    ratio looking healthy.
    """
    policy_name = f"test_sync_infer_{force_strategy}_{os.getpid()}"
    mp.set_start_method("spawn", force=True)
    ready, ack = mp.Event(), mp.Event()
    q = mp.Queue()
    o = mp.Process(target=_owner_worker_inference, args=(
        policy_name, "cuda:0", force_strategy, 99, 17,
        ready, ack, q))
    a = mp.Process(target=_attacher_worker_inference, args=(
        policy_name, "cuda:0", force_strategy, 17,
        ready, ack, q))
    o.start(); a.start()
    # Drain before joining: a child cannot exit until its queued
    # payload is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=90) for _ in range(2)]
    a.join(timeout=30); o.join(timeout=30)
    by_role = {r["role"]: r for r in results}

    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")

    for key in ("mean", "std", "value", "priv"):
        own = by_role["owner"][key]
        att = by_role["attacher"][key]
        if not np.allclose(own, att, rtol=0.0, atol=1e-6):
            diff = np.abs(own - att)
            raise AssertionError(
                f"{key} differs between owner and attacher after sync "
                f"(strategy={force_strategy}).\n"
                f"  max abs diff: {float(diff.max())}\n"
                f"  mean abs diff: {float(diff.mean())}\n"
                f"  owner[:4] = {own.flatten()[:4].tolist()}\n"
                f"  attacher[:4] = {att.flatten()[:4].tolist()}\n"
                f"This means the rollout's policy outputs don't match what "
                f"the learner would re-compute on the same obs — a "
                f"fundamental sync bug."
            )
