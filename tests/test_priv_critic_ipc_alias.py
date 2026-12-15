"""Structural assertions for priv_critic IPC aliasing in dex_scale (post-BlockGraph).

Goal: verify that after the rollout-side build sequence
  (build_priv_critic → attach_inference_normalizers → SharedPolicy attach),
the rollout's priv_critic tensors are aliases of the learner's priv_critic tensors,
or at least carry the same VALUES after an explicit sync.

These tests run in a single process and simulate IPC semantics by sharing
tensor storages directly (no CUDA IPC fork). The shared object is the
Critic's bare ``self.graph`` (a BlockGraph) — exactly what
``SharedPolicy`` publishes as ``central_value_net``. The obs normalizer
rides on the graph as the ``_obs_norm_module`` submodule (single attach).

  1. KEY PARITY: learner and rollout ``graph.state_dict()`` keys match, so
     strict=True load succeeds.
  2. ALIAS SEMANTICS: after load_state_dict(assign=True), the rollout's
     ``_obs_norm_module.mean`` shares storage with the learner's — in-place
     learner updates (mean.copy_) are immediately visible on the rollout.
  3. SINGLE-SET: the normalizer is attached exactly once (in
     Critic.__init__ when normalize_input=True); set_obs_normalizer
     replaces the submodule in-place.
  4. NORMALIZE_INPUT=False: no normalizer attached on either side → keys
     still match (neither side has _obs_norm_module.*).

Failures here indicate the IPC alias chain is broken before any CUDA IPC is
involved — the fundamental structural pre-condition for cross-process aliasing.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _graph_fixtures import make_lstm_priv_critic


# ---------------------------------------------------------------------------
# Test 1: key parity
# ---------------------------------------------------------------------------

class TestKeyParity:
    """Learner and rollout priv_critic graph.state_dict keys must be
    bit-identical so that load_state_dict(strict=True) can succeed."""

    def test_normalize_input_true(self):
        learner = make_lstm_priv_critic(10, normalize_input=True)
        rollout = make_lstm_priv_critic(10, normalize_input=True)

        l_keys = sorted(learner.graph.state_dict().keys())
        r_keys = sorted(rollout.graph.state_dict().keys())
        assert l_keys == r_keys, (
            f"Key mismatch.\n"
            f"  Learner-only : {sorted(set(l_keys) - set(r_keys))}\n"
            f"  Rollout-only : {sorted(set(r_keys) - set(l_keys))}"
        )
        assert any("_obs_norm_module" in k for k in l_keys), (
            "normalize_input=True: expected _obs_norm_module.* keys"
        )

    def test_normalize_input_false(self):
        learner = make_lstm_priv_critic(10, normalize_input=False)
        rollout = make_lstm_priv_critic(10, normalize_input=False)

        l_keys = sorted(learner.graph.state_dict().keys())
        r_keys = sorted(rollout.graph.state_dict().keys())
        assert l_keys == r_keys, (
            f"Key mismatch with normalize_input=False.\n"
            f"  Learner-only : {sorted(set(l_keys) - set(r_keys))}\n"
            f"  Rollout-only : {sorted(set(r_keys) - set(l_keys))}"
        )
        assert not any("_obs_norm_module" in k for k in l_keys), (
            "normalize_input=False: _obs_norm_module.* should NOT be present"
        )

    def test_ipc_published_keys_match_state_dict(self):
        """The keys SharedPolicy publishes (named_parameters + named_buffers
        of the bare graph) must equal graph.state_dict() so that
        load_state_dict(strict=True) doesn't raise."""
        from dex_scale.policy_sharing.shared_policy import _persistent_named_buffers

        learner = make_lstm_priv_critic(10, normalize_input=True)
        graph = learner.graph

        ipc_param_keys = sorted(n for n, _ in graph.named_parameters())
        ipc_buf_keys   = sorted(n for n, _ in _persistent_named_buffers(graph))
        ipc_all_keys   = sorted(ipc_param_keys + ipc_buf_keys)

        sd_keys = sorted(graph.state_dict().keys())

        assert ipc_all_keys == sd_keys, (
            f"SharedPolicy publishes {len(ipc_all_keys)} keys but "
            f"graph.state_dict() has {len(sd_keys)} keys.\n"
            f"  IPC-only  : {sorted(set(ipc_all_keys) - set(sd_keys))}\n"
            f"  SD-only   : {sorted(set(sd_keys) - set(ipc_all_keys))}"
        )


# ---------------------------------------------------------------------------
# Test 2: alias semantics
# ---------------------------------------------------------------------------

class TestAliasSemantics:
    """After load_state_dict(assign=True) with the learner's tensors, the
    rollout graph's _obs_norm_module.mean buffer must share storage so that
    in-place learner updates are immediately visible."""

    def test_load_state_dict_assign_aliases_buffers(self):
        learner = make_lstm_priv_critic(10, normalize_input=True)
        rollout = make_lstm_priv_critic(10, normalize_input=True)
        l_graph, r_graph = learner.graph, rollout.graph

        # state_dict() returns live tensor refs (persistent only) — exactly
        # what SharedPolicy publishes for IPC.
        shared_state = l_graph.state_dict()

        r_graph.requires_grad_(False)
        missing, unexpected = r_graph.load_state_dict(
            shared_state, strict=True, assign=True
        )
        assert not missing,    f"Missing keys after load_state_dict: {missing}"
        assert not unexpected, f"Unexpected keys after load_state_dict: {unexpected}"

        r_mean = rollout.obs_normalizer.mean
        l_mean = learner.obs_normalizer.mean
        assert r_mean.data_ptr() == l_mean.data_ptr(), (
            "ALIAS BROKEN: after load_state_dict(assign=True), the rollout's "
            "_obs_norm_module.mean does NOT share storage with the learner's. "
            "In-place learner updates (mean.copy_) would not be visible.\n"
            f"  rollout data_ptr={r_mean.data_ptr()}\n"
            f"  learner data_ptr={l_mean.data_ptr()}"
        )

    def test_learner_inplace_update_visible_on_rollout_alias(self):
        learner = make_lstm_priv_critic(10, normalize_input=True)
        rollout = make_lstm_priv_critic(10, normalize_input=True)
        l_graph, r_graph = learner.graph, rollout.graph

        r_graph.load_state_dict(l_graph.state_dict(), strict=True, assign=True)

        # Learner training update: update obs_normalizer in-place (mean.copy_).
        learner.obs_normalizer.update(torch.randn(64, 10))

        assert torch.allclose(
            rollout.obs_normalizer.mean.float(),
            learner.obs_normalizer.mean.float(),
        ), (
            "Learner's in-place obs_normalizer.mean update NOT visible on rollout. "
            "The alias was broken — likely by a non-in-place assignment to "
            "learner.obs_normalizer.mean instead of mean.copy_(...)."
        )


# ---------------------------------------------------------------------------
# Test 3: single-attach normalizer contract
# ---------------------------------------------------------------------------

class TestSingleSetContract:
    """The normalizer is attached exactly once as the graph's _obs_norm_module
    submodule (Critic.__init__ when normalize_input=True). A second
    set_obs_normalizer replaces that submodule in-place."""

    def test_normalizer_attached_to_graph(self):
        pc = make_lstm_priv_critic(10, normalize_input=True)
        assert pc.obs_normalizer is not None
        # Single attach point: the graph submodule IS the normalizer alias.
        assert pc.graph._obs_norm_module is pc.obs_normalizer
        assert not pc.normalize_input is False  # sanity: flag respected

    def test_no_normalizer_when_flag_off(self):
        pc = make_lstm_priv_critic(10, normalize_input=False)
        assert pc.obs_normalizer is None
        assert "_obs_norm_module" not in dict(pc.graph.named_children())

    def test_set_obs_normalizer_replaces_submodule(self):
        from dex_rl.utils.running_norm import RunningNorm

        pc = make_lstm_priv_critic(10, normalize_input=True)
        norm1 = pc.obs_normalizer
        norm2 = RunningNorm((10,), clip=5.0, initial_count=1.0)

        pc.set_obs_normalizer(norm2)
        assert pc.obs_normalizer is norm2, "set_obs_normalizer must replace submodule"
        assert pc.obs_normalizer is not norm1, "Old normalizer must be detached"
        assert pc.graph._obs_norm_module is norm2

        # load_state_dict(assign=True) now targets norm2; norm1 is orphaned.
        sd = pc.graph.state_dict()
        shared_state = {k: v.clone() + 99.0 for k, v in sd.items()}
        pc.graph.load_state_dict(shared_state, strict=True, assign=True)
        assert pc.obs_normalizer.mean.abs().max() > 1.0, (
            "load_state_dict after replace must update norm2 (current submodule)"
        )


# ---------------------------------------------------------------------------
# Test 4: estimate() uses the IPC-aliased obs_normalizer
# ---------------------------------------------------------------------------

class TestEstimateUsesNormalizer:
    """Critic.estimate() must normalize via self.obs_normalizer.
    After IPC alias setup, the normalizer is the learner's. If estimate()
    bypasses it, per-step / terminal bootstrap values are wrong."""

    def test_estimate_normalizes_with_ipc_aliased_normalizer(self):
        learner = make_lstm_priv_critic(10, normalize_input=True)
        rollout = make_lstm_priv_critic(10, normalize_input=True)
        l_graph, r_graph = learner.graph, rollout.graph

        r_graph.load_state_dict(l_graph.state_dict(), strict=True, assign=True)

        # Learner training: drive normalizer to non-trivial stats.
        obs_batch = torch.randn(256, 10) * 5 + 3
        for _ in range(10):
            learner.obs_normalizer.update(obs_batch)

        test_obs = torch.randn(4, 10)
        # LSTM: clear state so both paths run from the same (zero) initial state.
        rollout.graph.clear_state()
        actual_val = rollout.estimate(test_obs)

        rollout.graph.clear_state()
        with torch.no_grad():
            expected_normed = learner.obs_normalizer.normalize(test_obs)
            # Same weights after IPC; predict on already-normalized obs.
            expected_val = rollout.graph.predict({"critic_obs": expected_normed})["value"]

        assert torch.allclose(actual_val, expected_val, atol=1e-5), (
            "rollout.estimate() does not match manually normalized predict.\n"
            "Either estimate() is not using self.obs_normalizer.normalize(), "
            "or the IPC-aliased normalizer stats are not visible.\n"
            f"  Expected: {expected_val.flatten().tolist()}\n"
            f"  Actual  : {actual_val.flatten().tolist()}"
        )
