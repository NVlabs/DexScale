"""End-to-end multi-process test for priv_critic IPC alias.

The structural-unit test ``test_priv_critic_ipc_alias.py`` verifies state_dict
key parity in a single process. This test exercises the real flow:

  1. Owner process builds a ``ValueNet`` + ``RunningNorm`` (the same shape
     ``Critic`` does), exposes them via ``SharedPolicy``.
  2. Attacher process builds its own ``ValueNet`` (the rollout's bare net),
     attaches via ``SharedPolicy(is_owner=False)``.
  3. Owner mutates its ``value_head.weight`` in-place + its
     ``obs_normalizer.mean`` / ``var`` / ``count`` (simulating an
     optimizer step + an obs-normalizer update during PPO training).
  4. Owner calls ``publish()``.
  5. Attacher polls version, calls ``load_policy()``.
  6. Attacher's tensors are checked against owner's values.

If the IPC alias / copy path is broken end-to-end, the attacher reads stale
values, mismatching what the owner published.  That fingerprint matches the
production failure: rollout-side priv_critic returns garbage value estimates
because its ``obs_normalizer`` running stats and value_head weights never
reflect learner updates.
"""
from __future__ import annotations

import os
import time
from typing import Tuple

import pytest
import torch
import torch.multiprocessing as mp


CUDA_AVAILABLE = torch.cuda.is_available()


def _make_value_net(critic_obs_dim: int = 8, hidden: int = 16, device: str = "cuda:0"):
    """Tiny ValueNet-shaped module matching the rollout's priv_critic structure.

    Mirrors what ``build_priv_critic`` returns from dex_rl, then
    ``attach_inference_normalizers`` attaches a ``RunningNorm`` as
    ``_obs_norm_module``.  We build it manually here to keep the test fast
    and decoupled from dex_rl/IsaacLab imports.
    """
    from dex_rl.utils.running_norm import RunningNorm
    import torch.nn as nn

    class TinyValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(critic_obs_dim, hidden)
            self.value_head = nn.Linear(hidden, 1)

        @property
        def obs_normalizer(self):
            return self._modules.get("_obs_norm_module")

        def set_obs_normalizer(self, norm):
            self.add_module("_obs_norm_module", norm)

    net = TinyValueNet().to(device)
    norm = RunningNorm((critic_obs_dim,), clip=5.0, initial_count=1.0).to(device)
    net.set_obs_normalizer(norm)
    return net


def _make_lstm_value_net(critic_obs_dim: int = 8, hidden: int = 16,
                        device: str = "cuda:0"):
    """Tiny LSTM-bearing critic — exercises the cuDNN reflatten path.

    Pre-fix this was the failure case: ``nn.LSTM`` re-flattened on the
    attacher's first forward, allocating fresh storage and silently
    breaking the IPC alias. The owner kept training the (now
    independent) original storage; the rollout kept reading stale
    near-random-init weights. Symptom: ``log_prob_new ≈ log_prob_old``,
    PPO clip ratio ≈ 1, policy loss ≈ 0, reward stuck.

    Post-fix: ``SharedPolicy`` pre-flattens the owner's RNNs before
    publishing IPC, and re-primes ``_flat_weights`` /
    ``_flat_weight_refs`` on the attacher after ``load_state_dict``
    so cuDNN doesn't compact on the first forward.
    """
    from dex_rl.utils.running_norm import RunningNorm
    import torch.nn as nn

    class TinyLSTMValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(critic_obs_dim, hidden, batch_first=False)
            self.value_head = nn.Linear(hidden, 1)

        @property
        def obs_normalizer(self):
            return self._modules.get("_obs_norm_module")

        def set_obs_normalizer(self, norm):
            self.add_module("_obs_norm_module", norm)

        def forward(self, x):
            # Forward pass through LSTM + head — the call that triggers
            # cuDNN's reflatten check before our fix.
            out, _ = self.lstm(x)
            return self.value_head(out[-1])

    net = TinyLSTMValueNet().to(device)
    norm = RunningNorm((critic_obs_dim,), clip=5.0, initial_count=1.0).to(device)
    net.set_obs_normalizer(norm)
    return net


def _owner_worker(policy_name: str, device: str, ready_event, done_event,
                  result_queue, target_value_head_mean: float,
                  target_norm_mean: float, target_norm_count: float):
    """Owner: create IPC, signal ready, mutate, publish, wait for done."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        net = _make_value_net(device=device)
        # Reset to known initial state so the test's assertions are anchored.
        with torch.no_grad():
            net.value_head.weight.zero_()
            net.value_head.bias.zero_()
            net._obs_norm_module.mean.zero_()
            net._obs_norm_module.var.fill_(1.0)
            net._obs_norm_module.count.fill_(1.0)

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"central_value_net": net},
            device=torch.device(device),
            is_owner=True,
            local_rank=0, local_world_size=1,
        )

        # Signal attacher to attach now.
        ready_event.set()

        # Wait for attacher to attach before we mutate (avoids the
        # version=0 race where attacher loads stale during attach).
        time.sleep(1.0)

        # Simulate one PPO training iteration:
        # - optimizer.step() mutates params in-place via .data.add_/.copy_
        # - RunningNorm.update() mutates mean/var/count in-place
        with torch.no_grad():
            net.value_head.weight.data.fill_(target_value_head_mean)
            net._obs_norm_module.mean.data.fill_(target_norm_mean)
            net._obs_norm_module.var.data.fill_(2.5)
            net._obs_norm_module.count.data.fill_(target_norm_count)

        # Publish the version bump.
        mgr.publish()

        result_queue.put({
            "role": "owner",
            "value_head_mean": net.value_head.weight.detach().mean().item(),
            "norm_mean_0": net._obs_norm_module.mean.flatten()[0].item(),
            "norm_var_0": net._obs_norm_module.var.flatten()[0].item(),
            "norm_count": net._obs_norm_module.count.flatten()[0].item(),
            "version": mgr._get_version(),
        })

        done_event.wait(timeout=30)
        mgr.close()
        mgr.unlink()
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner", "error": f"{e}\n{traceback.format_exc()}"})
        ready_event.set()


def _attacher_worker(policy_name: str, device: str, ready_event, done_event,
                     result_queue):
    """Attacher: build its own net, attach via SharedPolicy, wait for
    version bump, load_policy, report what it sees."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        ready_event.wait(timeout=30)

        net = _make_value_net(device=device)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"central_value_net": net},
            device=torch.device(device),
            is_owner=False,
            metadata_timeout=15.0,
        )

        # Poll for version bump from owner.
        deadline = time.time() + 20
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.05)

        # Report what we see AFTER load.
        result_queue.put({
            "role": "attacher",
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
            "value_head_mean": net.value_head.weight.detach().mean().item(),
            "norm_mean_0": net._obs_norm_module.mean.flatten()[0].item(),
            "norm_var_0": net._obs_norm_module.var.flatten()[0].item(),
            "norm_count": net._obs_norm_module.count.flatten()[0].item(),
            "version": mgr.current_version,
        })
        done_event.set()
        mgr.close()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher", "error": f"{e}\n{traceback.format_exc()}"})
        done_event.set()


def _run_two_proc_priv_critic(owner_device: str, attacher_device: str, pname: str,
                              target_w_mean: float, target_n_mean: float,
                              target_n_count: float):
    """Spawn owner + attacher procs, return collected fingerprints + setup info."""
    mp.set_start_method("spawn", force=True)
    ready = mp.Event()
    done = mp.Event()
    q = mp.Queue()

    o = mp.Process(target=_owner_worker, args=(
        pname, owner_device, ready, done, q,
        target_w_mean, target_n_mean, target_n_count))
    a = mp.Process(target=_attacher_worker, args=(
        pname, attacher_device, ready, done, q))

    o.start()
    a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=60) for _ in range(2)]
    o.join(timeout=30)
    a.join(timeout=30)
    by_role = {r["role"]: r for r in results}
    return by_role


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_priv_critic_ipc_alias_same_gpu_alias_mode():
    """Owner and attacher on the same GPU → ALIAS mode → attacher sees
    owner's mutation immediately on the next load_policy()."""
    mp.set_start_method("spawn", force=True)
    pname = f"test_pc_alias_{os.getpid()}"
    device = "cuda:0"
    ready = mp.Event()
    done = mp.Event()
    q = mp.Queue()

    target_w_mean = 0.42
    target_n_mean = 7.5
    target_n_count = 13.0

    o = mp.Process(target=_owner_worker, args=(
        pname, device, ready, done, q,
        target_w_mean, target_n_mean, target_n_count))
    a = mp.Process(target=_attacher_worker, args=(
        pname, device, ready, done, q))

    o.start()
    a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=60) for _ in range(2)]
    o.join(timeout=30)
    a.join(timeout=30)
    by_role = {r["role"]: r for r in results}
    assert "error" not in by_role.get("owner", {}), by_role["owner"]["error"]
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"]["error"]

    owner, att = by_role["owner"], by_role["attacher"]

    # Sanity: attacher saw the version bump.
    assert att["version"] >= 1, f"attacher never saw version bump: {att}"

    # Critical assertions: attacher's tensors reflect owner's mutation.
    assert abs(att["value_head_mean"] - target_w_mean) < 1e-5, (
        f"BUG: attacher's value_head.weight stayed at {att['value_head_mean']}; "
        f"owner published {target_w_mean}. IPC sync of priv_critic params is broken."
    )
    assert abs(att["norm_mean_0"] - target_n_mean) < 1e-5, (
        f"BUG: attacher's obs_normalizer.mean stayed at {att['norm_mean_0']}; "
        f"owner published {target_n_mean}. IPC sync of obs_normalizer buffers is "
        f"broken — this is what corrupts the rollout's critic_obs normalization "
        f"and stalls PPO learning."
    )
    assert abs(att["norm_count"] - target_n_count) < 1e-5, (
        f"BUG: attacher's obs_normalizer.count stayed at {att['norm_count']}; "
        f"owner published {target_n_count}. Welford count not syncing."
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires 2 GPUs for cross-GPU COPY-mode test")
def test_priv_critic_ipc_copy_mode_cross_gpu():
    """Owner on cuda:0, attacher on cuda:1 → COPY mode → attacher's local
    mirror must be refreshed from owner's IPC tensors on every load_policy.

    This is the production path for 1-learner + 1-rollout on different
    GPUs (e.g., learner cuda:1, rollout cuda:0).  If the COPY path skips
    any of (params, value_head, obs_normalizer running stats), the
    rollout's terminal_value computation drifts from the learner's
    trained critic — exactly the production symptom.
    """
    by_role = _run_two_proc_priv_critic(
        owner_device="cuda:0", attacher_device="cuda:1",
        pname=f"test_pc_copy_{os.getpid()}",
        target_w_mean=0.71, target_n_mean=11.5, target_n_count=29.0,
    )
    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")

    att = by_role["attacher"]
    assert att["sync_strategy"] == "copy", \
        f"Expected COPY mode for cross-GPU; got {att['sync_strategy']}"
    assert att["version"] >= 1, f"attacher never saw version bump: {att}"

    assert abs(att["value_head_mean"] - 0.71) < 1e-5, (
        f"COPY-mode BUG: attacher's value_head.weight stayed at "
        f"{att['value_head_mean']}; owner published 0.71. "
        f"_copy_tensors_from_shared didn't sync the params on version bump."
    )
    assert abs(att["norm_mean_0"] - 11.5) < 1e-5, (
        f"COPY-mode BUG: attacher's obs_normalizer.mean stayed at "
        f"{att['norm_mean_0']}; owner published 11.5. "
        f"_copy_tensors_from_shared didn't sync the obs_normalizer "
        f"running stats — rollout's critic_obs normalization will use "
        f"initial (mean=0, var=1) forever and the learner-trained "
        f"normalizer never propagates."
    )
    assert abs(att["norm_count"] - 29.0) < 1e-5, (
        f"COPY-mode BUG: obs_normalizer.count stayed at {att['norm_count']}; "
        f"owner published 29.0. Welford count not syncing in COPY mode."
    )


# ---------------------------------------------------------------------------
# LSTM-bearing critic — regression test for the 2026-05-21 dextrah bug.
# Pre-fix the attacher's first LSTM forward triggers cuDNN's flatten_parameters
# (because _weights_have_changed() returns True after load_state_dict assigned
# new Parameter objects), which silently allocates fresh storage and breaks the
# IPC alias. The owner keeps updating the original storage; the rollout reads
# from the new storage. After this commit:
#   - Owner pre-flattens RNN modules before publishing IPC (recipe step 1)
#   - Attacher re-primes _flat_weights / _flat_weight_refs after load_state_dict
#     so cuDNN won't reflatten (recipe step 2)
#   - Sampled alignment check on every load_policy as a safety net
# ---------------------------------------------------------------------------


def _lstm_owner_worker(policy_name, device, ready_event, done_event,
                       result_queue, target_value_head_mean,
                       target_norm_mean, target_norm_count, n_forwards,
                       target_lstm_hh_mean, target_lstm_ih_mean):
    """Owner with LSTM: simulate n_forwards inference passes (cuDNN
    reflatten triggers on these) THEN mutate, publish, wait.

    Mutates BOTH ``weight_ih_l0`` (offset 0 in the flattened storage)
    AND ``weight_hh_l0`` (offset 512 elements in the flattened
    storage) to distinct values.  Pre-slice-offset-fix, the attacher
    would read both as the same value because tensor_from_ipc_handle
    discarded the offset and aliased both to the buffer's start.
    """
    try:
        from dex_scale.policy_sharing import SharedPolicy

        net = _make_lstm_value_net(device=device)
        with torch.no_grad():
            net.value_head.weight.zero_()
            net.value_head.bias.zero_()
            net._obs_norm_module.mean.zero_()
            net._obs_norm_module.var.fill_(1.0)
            net._obs_norm_module.count.fill_(1.0)
            net.lstm.weight_ih_l0.zero_()
            net.lstm.weight_hh_l0.zero_()

        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"central_value_net": net},
            device=torch.device(device),
            is_owner=True,
            local_rank=0, local_world_size=1,
        )

        # Sanity: after the manager's pre-flatten, the LSTM weights are
        # slices of one storage. weight_hh_l0 MUST be at a non-zero
        # offset, otherwise this test isn't actually exercising the
        # slice-offset round-trip.
        hh_offset = net.lstm.weight_hh_l0.storage_offset()
        assert hh_offset > 0, (
            f"Test invariant broken: weight_hh_l0 has storage_offset="
            f"{hh_offset}; flatten_parameters didn't compact into a "
            f"single storage. Slice-offset bug isn't being exercised."
        )

        # Run a few forward passes BEFORE signaling ready — this exercises
        # cuDNN's reflatten path on the owner side.  With the recipe's
        # pre-flatten, owner-side storage stays stable; without it, the
        # IPC handles published above would point at storage that the
        # owner's first forward already replaced.
        x = torch.randn(2, 4, 8, device=device)
        for _ in range(n_forwards):
            _ = net(x)

        ready_event.set()
        time.sleep(1.0)

        with torch.no_grad():
            net.value_head.weight.data.fill_(target_value_head_mean)
            net._obs_norm_module.mean.data.fill_(target_norm_mean)
            net._obs_norm_module.var.data.fill_(2.5)
            net._obs_norm_module.count.data.fill_(target_norm_count)
            # The smoking-gun mutations: distinct values for two
            # parameters that live in the SAME flattened storage at
            # different offsets.
            net.lstm.weight_ih_l0.data.fill_(target_lstm_ih_mean)
            net.lstm.weight_hh_l0.data.fill_(target_lstm_hh_mean)

        # Another set of forwards to make sure owner-side storage stays
        # stable across forward + mutate cycles.
        for _ in range(n_forwards):
            _ = net(x)

        mgr.publish()

        result_queue.put({
            "role": "owner",
            "value_head_mean": net.value_head.weight.detach().mean().item(),
            "norm_mean_0": net._obs_norm_module.mean.flatten()[0].item(),
            "norm_count": net._obs_norm_module.count.flatten()[0].item(),
            "lstm_ih_mean": net.lstm.weight_ih_l0.detach().mean().item(),
            "lstm_hh_mean": net.lstm.weight_hh_l0.detach().mean().item(),
            "lstm_hh_offset": net.lstm.weight_hh_l0.storage_offset(),
            "version": mgr._get_version(),
            "owner_drift": mgr.recheck_alignment(),  # should be []
        })

        done_event.wait(timeout=30)
        mgr.close()
        mgr.unlink()
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})
        ready_event.set()


def _lstm_attacher_worker(policy_name, device, ready_event, done_event,
                          result_queue, n_forwards):
    """Attacher with LSTM: forward BEFORE load_policy (this is the path
    that fires cuDNN reflatten and would break the alias pre-fix), then
    load_policy and verify the alias survived."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        ready_event.wait(timeout=30)

        net = _make_lstm_value_net(device=device)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={"central_value_net": net},
            device=torch.device(device),
            is_owner=False,
            metadata_timeout=15.0,
        )

        # Forward passes on the attacher side BEFORE load_policy. Pre-fix,
        # this is exactly where cuDNN reflattens, allocates fresh storage,
        # and breaks the alias. Post-fix, _reprime_attacher_rnns set up
        # _flat_weights so cuDNN's reflatten check returns False on the
        # first forward.
        x = torch.randn(2, 4, 8, device=device)
        for _ in range(n_forwards):
            _ = net(x)

        deadline = time.time() + 20
        while time.time() < deadline:
            if mgr.update_policy_if_needed():
                break
            time.sleep(0.05)

        # More forwards — make sure the alias keeps holding under load.
        for _ in range(n_forwards):
            _ = net(x)

        # Explicit recheck — alignment should still be intact.
        drifted = mgr.recheck_alignment()

        result_queue.put({
            "role": "attacher",
            "sync_strategy": getattr(mgr, "sync_strategy", "unknown"),
            "value_head_mean": net.value_head.weight.detach().mean().item(),
            "norm_mean_0": net._obs_norm_module.mean.flatten()[0].item(),
            "norm_count": net._obs_norm_module.count.flatten()[0].item(),
            "lstm_ih_mean": net.lstm.weight_ih_l0.detach().mean().item(),
            "lstm_hh_mean": net.lstm.weight_hh_l0.detach().mean().item(),
            "lstm_hh_offset": net.lstm.weight_hh_l0.storage_offset(),
            "version": mgr.current_version,
            "drifted": drifted,
        })
        done_event.set()
        mgr.close()
    except Exception as e:
        import traceback
        result_queue.put({"role": "attacher",
                          "error": f"{e}\n{traceback.format_exc()}"})
        done_event.set()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_lstm_critic_ipc_alias_survives_cudnn_reflatten():
    """Regression test: LSTM-bearing critic IPC alias survives cuDNN's
    weight-flatten path on BOTH owner and attacher sides.

    Pre-fix symptom: attacher's first LSTM forward triggered cuDNN
    reflatten → fresh storage on attacher side → alias to owner's
    storage silently broken. The attacher subsequently reads stale
    near-random-init weights forever; PPO ratio≈1, policy loss≈0,
    reward plateaus. Discovered while debugging dextrah 2026-05-21.

    The test runs forwards before AND after load_policy on both sides
    to exercise both the initial reflatten window and the steady-state
    path.
    """
    mp.set_start_method("spawn", force=True)
    pname = f"test_lstm_alias_{os.getpid()}"
    device = "cuda:0"
    ready = mp.Event()
    done = mp.Event()
    q = mp.Queue()

    target_w_mean = 0.55
    target_n_mean = 3.5
    target_n_count = 17.0
    # Distinct LSTM-weight targets to detect the slice-offset bug:
    # both ih_l0 and hh_l0 live in the same flattened storage at
    # different offsets. If tensor_from_ipc_handle silently aliases
    # them (loses storage_offset), the attacher reads ih_l0's value
    # for both. Different targets make that failure mode visible.
    target_lstm_ih = 0.11
    target_lstm_hh = 0.99
    n_forwards = 3

    o = mp.Process(target=_lstm_owner_worker, args=(
        pname, device, ready, done, q,
        target_w_mean, target_n_mean, target_n_count, n_forwards,
        target_lstm_hh, target_lstm_ih))
    a = mp.Process(target=_lstm_attacher_worker, args=(
        pname, device, ready, done, q, n_forwards))

    o.start()
    a.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=60) for _ in range(2)]
    o.join(timeout=30)
    a.join(timeout=30)
    by_role = {r["role"]: r for r in results}
    assert "error" not in by_role.get("owner", {}), by_role["owner"].get("error")
    assert "error" not in by_role.get("attacher", {}), by_role["attacher"].get("error")

    owner, att = by_role["owner"], by_role["attacher"]
    assert owner["owner_drift"] == [], (
        f"Owner-side storage drifted post-publish despite recipe: "
        f"{owner['owner_drift']}. cuDNN re-flattened on owner forward, "
        f"breaking _force_flatten_owner_rnns's stability guarantee."
    )
    assert att["version"] >= 1, f"attacher never saw version bump: {att}"

    # The smoking gun: did the attacher actually see the owner's mutation?
    # Pre-fix, value_head_mean would stay at 0.0 (random init).
    assert abs(att["value_head_mean"] - target_w_mean) < 1e-5, (
        f"BUG: attacher's value_head.weight is {att['value_head_mean']}; "
        f"owner published {target_w_mean}. cuDNN reflatten on the "
        f"attacher's first LSTM forward broke the IPC alias.  Check "
        f"_reprime_attacher_rnns ran after load_state_dict."
    )
    assert abs(att["norm_mean_0"] - target_n_mean) < 1e-5
    assert abs(att["norm_count"] - target_n_count) < 1e-5

    # Slice-offset round-trip: weight_ih_l0 (offset 0) and weight_hh_l0
    # (offset 512 elements in the flattened storage) MUST be read as
    # the DIFFERENT values the owner published. Pre-fix, both came
    # back as target_lstm_ih because tensor_from_ipc_handle hardcoded
    # offset=0, silently aliasing every LSTM weight to weight_ih_l0's
    # slice.
    assert owner["lstm_hh_offset"] > 0, (
        f"Test setup invariant: weight_hh_l0 must be at non-zero "
        f"offset to exercise the slice-offset bug (got "
        f"{owner['lstm_hh_offset']})"
    )
    assert abs(att["lstm_ih_mean"] - target_lstm_ih) < 1e-5, (
        f"BUG: attacher reads weight_ih_l0.mean={att['lstm_ih_mean']}; "
        f"owner published {target_lstm_ih}."
    )
    assert abs(att["lstm_hh_mean"] - target_lstm_hh) < 1e-5, (
        f"SLICE-OFFSET BUG: attacher reads weight_hh_l0.mean="
        f"{att['lstm_hh_mean']}; owner published {target_lstm_hh}. "
        f"If this equals target_lstm_ih ({target_lstm_ih}), the IPC "
        f"reconstruction lost the storage_offset and aliased "
        f"weight_hh_l0 to weight_ih_l0's slice."
    )

    # No drift detected by recheck — alias intact end-to-end.
    assert att["drifted"] == [], (
        f"Attacher-side drift detected: {att['drifted']}. The recipe + "
        f"sampled check didn't keep the alias intact across forwards."
    )
    # And the manager stayed in ALIAS mode (no auto-fallback to COPY).
    assert att["sync_strategy"] == "alias", (
        f"Expected ALIAS to survive intact; got {att['sync_strategy']}. "
        f"The sampled check auto-flipped to COPY, indicating drift was "
        f"detected somewhere we didn't expect."
    )
