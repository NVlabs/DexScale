"""Multi-attacher policy sync: 2 rollouts attached to 1 owner.

Production runs 2+ rollouts per shard (each rollout is its own process
attaching to the learner's IPC handles). Existing tests only cover the
single-attacher case. Multi-attacher could expose:

1. **Connection counter races**: the metadata file's
   ``active_writer_connections`` (the learner uses for shutdown
   coordination) gets bumped twice — if the increment isn't atomic,
   one count is lost.

2. **Per-attacher state corruption**: each attacher has its own
   ``shared_metadata`` + ``shared_param_buffers``. If anything in the
   attach path mutates shared state (not per-attacher state) by
   mistake, attacher 2's view could clobber attacher 1's.

3. **The ``_reprime_attacher_rnns`` recipe**: each attacher patches its
   LSTM's ``_flat_weights`` after attach. If both attachers run this
   pattern on the SAME nn.LSTM weight Parameters (via IPC alias), they
   could race on the cuDNN reflatten.

This test: spawn ONE owner + TWO attachers. Owner mutates + saves.
Both attachers read + report their state. Assert all three states
agree byte-exact (in alias mode; copy mode has independent local
state per attacher, also expected to match).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict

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
    return make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N_ENVS,
                            lstm_units=LSTM_UNITS, device=device)


def _mutate_all(module: nn.Module, seed: int) -> None:
    g = torch.Generator(device=next(module.parameters()).device)
    g.manual_seed(seed)
    persistent_names = module.state_dict().keys()
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(0.5 * (torch.rand_like(p) - 0.5))
        for name, b in module.named_buffers():
            # Gaussian log-std markers must remain valid for state_dict restoration.
            if (
                name in persistent_names
                and b.is_floating_point()
                and name.rsplit(".", 1)[-1] not in {"_free_log_std_space", "_free_log_std_bounds"}
            ):
                if "var" in name:
                    b.copy_(torch.rand_like(b) + 0.1)
                elif "count" in name:
                    b.copy_(torch.full_like(b, float(seed + 1)))
                else:
                    b.copy_(0.1 * (torch.rand_like(b) - 0.5))


def _fingerprint_values(module: nn.Module) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def _owner_worker(policy_name, device, force_strategy, mutate_seed, n_attachers,
                  ready_event, ack_events, result_queue):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy
        os.environ["LOCAL_RANK"] = "0"

        policy = _build_policy(device)
        _mutate_all(policy, mutate_seed)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"model": policy},
            device=torch.device(device),
            is_owner=True,
            force_sync_strategy=force_strategy,
        )
        mgr.publish()
        ready_event.set()

        # Wait for ALL attachers to ack.
        for i, ack in enumerate(ack_events):
            if not ack.wait(timeout=60.0):
                raise RuntimeError(f"owner: attacher {i} never acked")

        result_queue.put({
            "role": "owner",
            "state": _fingerprint_values(policy),
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
        })
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_worker(policy_name, device, force_strategy, attacher_id,
                     ready_event, ack_event, result_queue):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        if not ready_event.wait(timeout=60.0):
            raise RuntimeError(f"attacher {attacher_id}: owner never ready")

        policy = _build_policy(device)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"model": policy},
            device=torch.device(device),
            is_owner=False,
            force_sync_strategy=force_strategy,
            metadata_timeout=30.0,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.05)

        # Also run a forward pass — verifies the attacher's policy
        # functions correctly after attach + load_policy.
        policy.eval()
        with torch.inference_mode():
            obs = {"obs": torch.zeros((N_ENVS, OBS_DIM), device=device)}
            mean = policy.predict(obs)["loc"]

        result_queue.put({
            "role": f"attacher_{attacher_id}",
            "state": _fingerprint_values(policy),
            "mean_out": mean.detach().cpu().numpy(),
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
        })
        ack_event.set()
    except Exception as e:
        import traceback
        result_queue.put({"role": f"attacher_{attacher_id}",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ack_event.set()


def _run_multi_attacher(force_strategy: str, mutate_seed: int, n_attachers: int):
    mp.set_start_method("spawn", force=True)
    policy_name = f"test_sync_multi_{force_strategy}_{os.getpid()}"
    ready = mp.Event()
    acks = [mp.Event() for _ in range(n_attachers)]
    q = mp.Queue()

    o = mp.Process(target=_owner_worker, args=(
        policy_name, "cuda:0", force_strategy, mutate_seed, n_attachers,
        ready, acks, q))
    attachers = [
        mp.Process(target=_attacher_worker, args=(
            policy_name, "cuda:0", force_strategy, i,
            ready, acks[i], q))
        for i in range(n_attachers)
    ]
    o.start()
    for a in attachers:
        a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=120) for _ in range(1 + n_attachers)]
    for a in attachers:
        a.join(timeout=30)
    o.join(timeout=30)
    return {r["role"]: r for r in results}


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
@pytest.mark.parametrize("force_strategy", ["alias", "copy"])
def test_two_attachers_see_same_owner_state(force_strategy):
    """One owner, two attachers. Both attachers must see byte-exact
    owner state. Catches: connection-counter races, per-attacher
    state corruption, _reprime races between two cuDNN-using
    attachers on the same shared LSTM weights.
    """
    by_role = _run_multi_attacher(force_strategy, mutate_seed=314, n_attachers=2)
    own = by_role["owner"]
    a0  = by_role["attacher_0"]
    a1  = by_role["attacher_1"]

    assert "error" not in own, own.get("error")
    assert "error" not in a0, a0.get("error")
    assert "error" not in a1, a1.get("error")

    # All three views must agree.
    for label, view in [("attacher_0", a0), ("attacher_1", a1)]:
        own_state = own["state"]
        att_state = view["state"]
        assert sorted(own_state.keys()) == sorted(att_state.keys()), (
            f"{label}: state_dict keys differ from owner")
        for k in sorted(own_state.keys()):
            if not np.array_equal(own_state[k], att_state[k]):
                diff = np.abs(own_state[k].astype(np.float64) -
                              att_state[k].astype(np.float64))
                where = np.unravel_index(int(np.argmax(diff)), diff.shape)
                raise AssertionError(
                    f"{label}.{k} differs from owner with 2 attachers "
                    f"(strategy={force_strategy}).\n"
                    f"  shape={own_state[k].shape}\n"
                    f"  max abs diff: {float(diff.max())}\n"
                    f"  at {where}: owner={own_state[k][where]} "
                    f"{label}={att_state[k][where]}\n"
                    f"This means having a second attacher present "
                    f"corrupts what either or both see — a production "
                    f"bug for any node with >1 rollout per shard."
                )

    # And the two attachers must agree with each other (both saw the
    # SAME version of the policy).
    for k in sorted(a0["state"].keys()):
        if not np.array_equal(a0["state"][k], a1["state"][k]):
            raise AssertionError(
                f"attacher_0 and attacher_1 disagree on {k} even though "
                f"both attached to the same owner — race in the "
                f"multi-attach path."
            )

    # Forward outputs must also match across attachers.
    if not np.allclose(a0["mean_out"], a1["mean_out"], rtol=0.0, atol=1e-6):
        diff = np.abs(a0["mean_out"] - a1["mean_out"])
        raise AssertionError(
            f"attacher_0 and attacher_1 produce different forward outputs "
            f"on the same zero-obs.\n"
            f"  max diff: {float(diff.max())}\n"
            f"  Each rollout in production sees a different policy "
            f"snapshot under multi-rollout — the rollouts diverge "
            f"silently."
        )
