"""
Tests for multi-network SharedPolicy sharing.

Verifies:
1. Owner publishes N named networks; attacher with the same N keys receives all weights.
2. Attacher with a subset of the published keys: skipped networks log a warning, no crash.
3. Attacher that requests a network the learner didn't publish: raises ValueError.
4. sync_from_local (load_policy) correctly syncs all registered networks in copy mode.

All tests that require CUDA IPC use separate processes (IPC attach requires separate
address spaces).  Tests that only validate the key-dispatch logic run in-process.
"""
import os
import multiprocessing as mp
from pathlib import Path

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TinyNet(nn.Module):
    def __init__(self, in_dim=4, out_dim=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


def _policy_name(suffix: str) -> str:
    return f"test_multi_net_{suffix}_{os.getpid()}"


def _cleanup(pname: str):
    Path(f"/tmp/{pname}_rank0_gpu_policy_meta.pkl").unlink(missing_ok=True)
    Path(f"/tmp/{pname}_topology.pkl").unlink(missing_ok=True)
    Path(f"/dev/shm/{pname}_policy_version").unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Process workers
# ---------------------------------------------------------------------------

def _owner_worker(policy_name, device_str, net_specs, ready_event, done_event, result_queue):
    """Owner: publishes all networks in net_specs = {name: (in_dim, out_dim)}."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        networks = {name: TinyNet(*dims).to(device_str) for name, dims in net_specs.items()}
        # Serialize weights as plain lists so queue pickle doesn't try fd-sharing.
        ref_weights = {
            name: {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
            for name, net in networks.items()
        }

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks=networks,
            device=torch.device(device_str),
            is_owner=True,
            local_rank=0,
            local_world_size=1,
        )
        mgr.publish()
        ready_event.set()
        done_event.wait(timeout=30.0)
        mgr.close()
        mgr.unlink()
        result_queue.put(("ok", ref_weights))
    except Exception as e:
        import traceback
        result_queue.put(("error", str(e) + "\n" + traceback.format_exc()))
        ready_event.set()


def _attacher_worker(policy_name, device_str, net_specs, start_event, result_queue):
    """Attacher: attaches with networks in net_specs, reports loaded weights."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        start_event.wait(timeout=30.0)

        networks = {name: TinyNet(*dims).to(device_str) for name, dims in net_specs.items()}
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks=networks,
            device=torch.device(device_str),
            is_owner=False,
            metadata_timeout=15.0,
        )
        # Force a sync (load_policy copies weights in copy mode, alias is live).
        mgr.load_policy(force=True)

        # Serialize weights as plain lists so queue pickle doesn't try fd-sharing.
        loaded_weights = {
            name: {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
            for name, net in networks.items()
        }
        mgr.close()
        result_queue.put(("ok", loaded_weights))
    except Exception as e:
        import traceback
        result_queue.put(("error", str(e) + "\n" + traceback.format_exc()))


def _attacher_worker_missing_net(policy_name, device_str, net_specs, start_event, result_queue):
    """Attacher that requests a network NOT published by the owner — should raise."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        start_event.wait(timeout=30.0)

        networks = {name: TinyNet(*dims).to(device_str) for name, dims in net_specs.items()}
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks=networks,
            device=torch.device(device_str),
            is_owner=False,
            metadata_timeout=15.0,
        )
        # If we got here without raising, that's a failure.
        mgr.close()
        result_queue.put(("no_raise",))
    except ValueError as e:
        result_queue.put(("raised_ValueError", str(e)))
    except Exception as e:
        import traceback
        result_queue.put(("error", str(e) + "\n" + traceback.format_exc()))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA")
def test_three_networks_all_synced():
    """
    Owner publishes {'model', 'central_value_net', 'aux_head'}.
    Attacher subscribes to all three and receives learner weights.
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("three_nets")
    device_str = "cuda:0"
    net_specs = {
        "model":            (4, 2),
        "central_value_net": (8, 1),
        "aux_head":          (4, 4),
    }

    ready = mp.Event()
    done  = mp.Event()
    owner_q   = mp.Queue()
    attacher_q = mp.Queue()

    owner = mp.Process(
        target=_owner_worker,
        args=(pname, device_str, net_specs, ready, done, owner_q),
    )
    owner.start()
    ready.wait(timeout=30)

    attacher = mp.Process(
        target=_attacher_worker,
        args=(pname, device_str, net_specs, ready, attacher_q),
    )
    attacher.start()
    attacher.join(timeout=20)

    done.set()
    owner.join(timeout=10)

    owner_res    = owner_q.get()
    attacher_res = attacher_q.get()

    _cleanup(pname)

    assert owner_res[0] != "error",    f"Owner error: {owner_res[1]}"
    assert attacher_res[0] != "error", f"Attacher error: {attacher_res[1]}"

    ref_weights    = owner_res[1]
    loaded_weights = attacher_res[1]

    for net_name in net_specs:
        assert net_name in loaded_weights, f"Missing network '{net_name}' in loaded weights"
        for param_name, ref_list in ref_weights[net_name].items():
            loaded_list = loaded_weights[net_name][param_name]
            ref_t    = torch.tensor(ref_list)
            loaded_t = torch.tensor(loaded_list)
            assert torch.allclose(ref_t, loaded_t), (
                f"Weight mismatch for '{net_name}/{param_name}': "
                f"max diff={(ref_t - loaded_t).abs().max():.6f}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA")
def test_attacher_subset_skips_extra_published_net(capsys):
    """
    Owner publishes {'model', 'central_value_net', 'aux_head'}.
    Attacher only subscribes to {'model', 'aux_head'} — 'central_value_net'
    should be skipped (with a debug print) and no crash.
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("subset")
    device_str = "cuda:0"
    owner_specs   = {"model": (4, 2), "central_value_net": (8, 1), "aux_head": (4, 4)}
    attacher_specs = {"model": (4, 2), "aux_head": (4, 4)}

    ready = mp.Event()
    done  = mp.Event()
    owner_q    = mp.Queue()
    attacher_q = mp.Queue()

    owner = mp.Process(
        target=_owner_worker,
        args=(pname, device_str, owner_specs, ready, done, owner_q),
    )
    owner.start()
    ready.wait(timeout=30)

    attacher = mp.Process(
        target=_attacher_worker,
        args=(pname, device_str, attacher_specs, ready, attacher_q),
    )
    attacher.start()
    attacher.join(timeout=20)

    done.set()
    owner.join(timeout=10)

    owner_res    = owner_q.get()
    attacher_res = attacher_q.get()

    _cleanup(pname)

    assert owner_res[0] != "error",    f"Owner error: {owner_res[1]}"
    assert attacher_res[0] != "error", f"Attacher error: {attacher_res[1]}"

    loaded_weights = attacher_res[1]
    assert "model" in loaded_weights
    assert "aux_head" in loaded_weights
    assert "central_value_net" not in loaded_weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA")
def test_attacher_requests_unpublished_net_raises():
    """
    Owner publishes {'model'}.
    Attacher requests {'model', 'missing_net'} — must raise ValueError.
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("missing")
    device_str = "cuda:0"
    owner_specs   = {"model": (4, 2)}
    attacher_specs = {"model": (4, 2), "missing_net": (4, 2)}

    ready = mp.Event()
    done  = mp.Event()
    owner_q    = mp.Queue()
    attacher_q = mp.Queue()

    owner = mp.Process(
        target=_owner_worker,
        args=(pname, device_str, owner_specs, ready, done, owner_q),
    )
    owner.start()
    ready.wait(timeout=30)

    attacher = mp.Process(
        target=_attacher_worker_missing_net,
        args=(pname, device_str, attacher_specs, ready, attacher_q),
    )
    attacher.start()
    attacher.join(timeout=20)

    done.set()
    owner.join(timeout=10)

    owner_res    = owner_q.get()
    attacher_res = attacher_q.get()

    _cleanup(pname)

    assert owner_res[0] != "error", f"Owner error: {owner_res[1]}"
    kind = attacher_res[0]
    assert kind == "raised_ValueError", (
        f"Expected ValueError for missing network, got: {attacher_res}"
    )
    assert "missing_net" in attacher_res[1], (
        f"Error message should mention 'missing_net', got: {attacher_res[1]}"
    )


# ---------------------------------------------------------------------------
# In-process signature check (no CUDA required)
# ---------------------------------------------------------------------------

def test_new_signature_no_model_kwarg():
    """SharedPolicy.__init__ must accept 'networks' and reject 'model'."""
    import inspect
    from dex_scale.policy_sharing.shared_policy import SharedPolicy

    sig = inspect.signature(SharedPolicy.__init__)
    params = list(sig.parameters.keys())
    assert "networks" in params, f"'networks' not in signature: {params}"
    assert "model" not in params, f"'model' still in signature: {params}"
    assert "central_value_net" not in params, (
        f"'central_value_net' still in signature: {params}"
    )


def test_create_policy_manager_requires_model_key():
    """_create_policy_manager raises ValueError if 'model' key is absent."""
    from dex_scale.learners.base import Learner

    class _MinimalLearner(Learner):
        def load_algorithm_config(self): return {}
        def create_policy(self, env_info): pass
        def get_extra_buffer_tensors(self, env_info): return []
        def run(self): pass

    learner = _MinimalLearner.__new__(_MinimalLearner)
    learner.config = {"buffer_name": "test_buf"}
    learner.device = "cpu"
    learner.local_rank = 0
    learner.local_world_size = 1

    with pytest.raises(ValueError, match="'model' key"):
        learner._create_policy_manager({"central_value_net": TinyNet()})


def test_create_policy_manager_arbitrary_keys_no_raise():
    """_create_policy_manager no longer raises for keys beyond 'model'+'central_value_net'."""
    from dex_scale.learners.base import Learner

    class _MinimalLearner(Learner):
        def load_algorithm_config(self): return {}
        def create_policy(self, env_info): pass
        def get_extra_buffer_tensors(self, env_info): return []
        def run(self): pass

    learner = _MinimalLearner.__new__(_MinimalLearner)
    learner.config = {"buffer_name": "test_buf"}
    learner.device = "cpu"
    learner.local_rank = 0
    learner.local_world_size = 1

    networks = {
        "model": TinyNet(),
        "central_value_net": TinyNet(),
        "aux_head": TinyNet(),
    }
    # Should NOT raise NotImplementedError — raises only when it tries CUDA IPC on CPU.
    # We verify the guard is gone by confirming the error (if any) is not NotImplementedError.
    try:
        learner._create_policy_manager(networks)
    except NotImplementedError as e:
        pytest.fail(
            f"_create_policy_manager raised NotImplementedError for extra keys: {e}"
        )
    except Exception:
        # Any other error (e.g. no CUDA on CPU device) is fine — the guard is gone.
        pass
