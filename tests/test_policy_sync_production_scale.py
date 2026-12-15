"""Production-scale policy sync — does anything break at real dimensions?

Existing sync tests use tiny LSTMs (32 units) for speed. The dextrah
teacher policy uses large recurrent encoders:

  - Actor LSTM:  input=209, units=1024, layers=1
  - Critic LSTM: input=244, units=2048, layers=1

cuDNN's reduction kernels and the flat-weights buffer layout differ
significantly at these sizes vs. 32 units.  This test cross-process
syncs a production-shaped policy (large ``ComposedPolicy`` + large
``Critic``) and verifies byte-exact state_dict round-trip in
alias + copy.

If small-scale passes but large-scale fails, the bug is dimension-
dependent — likely a cuDNN behavior the small case doesn't trigger.

(N_ENVS deliberately small — we're stressing the IPC layer per-tensor,
not the kernel throughput.)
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
from _graph_fixtures import make_lstm_policy, make_lstm_priv_critic


CUDA_AVAILABLE = torch.cuda.is_available()


# Production dextrah teacher dims:
OBS_DIM        = 209
ACTION_DIM     = 11
CRITIC_OBS_DIM = 244
ACTOR_UNITS    = 1024
CRITIC_UNITS   = 2048
N_ENVS         = 8  # small — we're testing IPC, not throughput.


def _build_policy(device: str) -> nn.Module:
    """Production-scale recurrent ComposedPolicy (1024-unit LSTM encoder)."""
    return make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N_ENVS,
                            lstm_units=ACTOR_UNITS, device=device)


def _build_priv_critic(device: str):
    """Production-scale Critic (2048-unit LSTM encoder).
    Use ``.graph`` for the shared module."""
    return make_lstm_priv_critic(CRITIC_OBS_DIM, num_envs=N_ENVS,
                                 lstm_units=CRITIC_UNITS, device=device)


def _mutate_all(module: nn.Module, seed: int) -> None:
    g = torch.Generator(device=next(module.parameters()).device)
    g.manual_seed(seed)
    persistent_names = module.state_dict().keys()
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(0.01 * (torch.rand_like(p) - 0.5))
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


def _owner_worker(policy_name, device, force_strategy, mutate_seed,
                  ready_event, ack_event, result_queue):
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

        if not ack_event.wait(timeout=60.0):
            raise RuntimeError("owner: attacher never acked")

        # Also run a forward pass to verify the LSTM doesn't reflatten
        # at production scale.
        policy.eval(); priv.eval()
        with torch.inference_mode():
            obs = {"obs": torch.randn((N_ENVS, OBS_DIM), device=device)}
            cobs = torch.randn((N_ENVS, CRITIC_OBS_DIM), device=device)
            _ = policy.predict(obs)
            _ = priv.estimate(cobs)

        result_queue.put({
            "role": "owner",
            "state": {"policy": _fingerprint_values(policy),
                      "central_value_net": _fingerprint_values(priv.graph)},
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
        })
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


def _attacher_worker(policy_name, device, force_strategy,
                     ready_event, ack_event, result_queue):
    try:
        from dex_scale.policy_sharing.shared_policy import SharedPolicy

        if not ready_event.wait(timeout=60.0):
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
        deadline = time.time() + 15
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.05)

        # Forward pass on attacher side — must produce same outputs as owner
        # because state is byte-identical.
        policy.eval(); priv.eval()
        with torch.inference_mode():
            obs = {"obs": torch.zeros((N_ENVS, OBS_DIM), device=device)}
            cobs = torch.zeros((N_ENVS, CRITIC_OBS_DIM), device=device)
            _ = policy.predict(obs)
            _ = priv.estimate(cobs)

        result_queue.put({
            "role": "attacher",
            "state": {"policy": _fingerprint_values(policy),
                      "central_value_net": _fingerprint_values(priv.graph)},
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
        })
        ack_event.set()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ack_event.set()


def _assert_states_match(own_state, att_state):
    for net_name in ("policy", "central_value_net"):
        own = own_state[net_name]
        att = att_state[net_name]
        assert sorted(own.keys()) == sorted(att.keys()), (
            f"{net_name}: state_dict key mismatch")
        for k in sorted(own.keys()):
            if not np.array_equal(own[k], att[k]):
                diff = np.abs(own[k].astype(np.float64) - att[k].astype(np.float64))
                where = np.unravel_index(int(np.argmax(diff)), diff.shape)
                raise AssertionError(
                    f"{net_name}.{k} differs after production-scale sync.\n"
                    f"  shape={own[k].shape} dtype={own[k].dtype}\n"
                    f"  max abs diff: {float(diff.max())}\n"
                    f"  at {where}: owner={own[k][where]} attacher={att[k][where]}"
                )


def _run(force_strategy, mutate_seed):
    mp.set_start_method("spawn", force=True)
    ready, ack = mp.Event(), mp.Event()
    q = mp.Queue()
    policy_name = f"test_sync_prod_{force_strategy}_{os.getpid()}"
    o = mp.Process(target=_owner_worker, args=(
        policy_name, "cuda:0", force_strategy, mutate_seed,
        ready, ack, q))
    a = mp.Process(target=_attacher_worker, args=(
        policy_name, "cuda:0", force_strategy, ready, ack, q))
    o.start(); a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=180) for _ in range(2)]
    a.join(timeout=30); o.join(timeout=30)
    return {r["role"]: r for r in results}


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
@pytest.mark.parametrize("force_strategy", ["alias", "copy"])
def test_production_scale_state_dict_round_trip(force_strategy):
    """Production dims (actor 1024 / critic 2048 LSTM, 209 / 244 obs)
    end-to-end sync. Catches any dimension-dependent IPC bug that the
    32-unit tests miss — e.g. cuDNN behaving differently for the larger
    flat-weights buffer."""
    by_role = _run(force_strategy, mutate_seed=42)
    own = by_role["owner"]
    att = by_role["attacher"]
    assert "error" not in own, own.get("error")
    assert "error" not in att, att.get("error")
    _assert_states_match(own["state"], att["state"])
