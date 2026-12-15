"""Regression test for the BlockGraph aliased-submodule IPC publish bug.

Background — 2026-06-05 dex-rl BlockGraph merge:
    ``ComposedPolicy`` exposes block submodules under two paths simultaneously:

        self.blocks = nn.ModuleDict({"action_head": GaussianHeadBlock, ...})
        self._action_head = self.blocks["action_head"]   # alias

    PyTorch's default ``named_parameters()`` dedups by tensor identity, so
    the owner published only the canonical path (``blocks.action_head.*``).
    The attacher's ``load_state_dict(strict=True)`` then walked **both**
    paths via ``self._modules`` recursion and failed with::

        Missing key(s): _action_head.mean_layer.weight,
                        _action_head.log_std, _value_head.net.weight, ...

    Fix (in ``shared_policy.py`` publish path): enumerate via
    ``module.named_parameters(remove_duplicate=False)`` so all paths are
    published. IPC handles are shared (same storage behind every alias),
    so the cost is zero memory + a few extra dict keys.

This test asserts:
    1. Default ``named_parameters()`` dedups (sanity — confirms the bug
       premise; should fail if PyTorch changes default behaviour).
    2. ``remove_duplicate=False`` exposes all paths.
    3. The owner's publish metadata contains every alias path the
       attacher needs.
    4. The attacher's strict ``load_state_dict`` succeeds on the
       publish dict (the bug repro — the test the author should have
       written before declaring the merge done).
    5. Aliased paths share storage (no IPC handle duplication).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn


CUDA_AVAILABLE = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Minimal BlockGraph-shaped policy
#
# Replicates ``ComposedPolicy``'s aliasing pattern without pulling in dex-rl
# (the merge is mid-flight; keeping the test self-contained avoids coupling
# the test to upstream's evolving API). If develop changes the aliasing
# scheme (e.g. drops ``self._action_head``), this test must be updated.
# ---------------------------------------------------------------------------
class _ActionHead(nn.Module):
    def __init__(self, dim: int = 16, action_dim: int = 4):
        super().__init__()
        self.mean_layer = nn.Linear(dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))


class _ValueHead(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.net = nn.Linear(dim, 1)


class _Encoder(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 16):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)


class _RunningNormLike(nn.Module):
    """Module whose state lives entirely in BUFFERS (no Parameters).

    Mirrors ``dex_rl.utils.running_norm.RunningNorm`` — its persistent
    state (mean / var / count) is registered via ``register_buffer``.
    The IPC publisher must walk buffers, not just parameters.
    """

    def __init__(self, dim: int = 4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(1))


class _AliasedPolicy(nn.Module):
    """Mirrors ``ComposedPolicy`` + ``Critic`` aliasing:

    * Heads live in ``self.blocks`` AND as plain attributes
      (``self._action_head = blocks["action_head"]``) — autouwrap via
      ``nn.Module.__setattr__`` registers them under both names.
    * The obs_normalizer is attached via ``add_module("_obs_norm_module",
      …)`` (canonical) AND as plain attribute ``self.obs_normalizer = …``
      (alias). Its persistent state is buffers, not parameters — exercises
      the buffer-publish path independently of parameter aliasing.
    """

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleDict({
            "encoder":     _Encoder(),
            "action_head": _ActionHead(),
            "value_head":  _ValueHead(),
        })
        # Param-side aliases — covered by the original tests.
        self._action_head = self.blocks["action_head"]
        self._value_head  = self.blocks["value_head"]
        # Buffer-side aliases — covered by the buffer tests below.
        norm = _RunningNormLike(dim=4)
        self.add_module("_obs_norm_module", norm)
        self.obs_normalizer = norm  # plain attr → second registration as submodule


# ---------------------------------------------------------------------------
# Premise checks (1 + 2): confirm the bug shape independently of dex_scale.
# ---------------------------------------------------------------------------
def test_default_named_parameters_dedups_aliased_submodules():
    """If this fails, PyTorch changed defaults; the publish bug premise
    may no longer hold and this whole test family is suspect."""
    pol = _AliasedPolicy()
    canonical = {n for n, _ in pol.named_parameters()}
    assert "blocks.action_head.mean_layer.weight" in canonical
    assert "_action_head.mean_layer.weight" not in canonical, (
        "PyTorch default named_parameters() no longer dedups by tensor "
        "identity — the BlockGraph aliasing bug premise is broken; "
        "revisit shared_policy.py publish comment."
    )


def test_remove_duplicate_false_exposes_alias_paths():
    pol = _AliasedPolicy()
    all_paths = {n for n, _ in pol.named_parameters(remove_duplicate=False)}
    assert "blocks.action_head.mean_layer.weight" in all_paths
    assert "_action_head.mean_layer.weight" in all_paths
    assert "blocks.value_head.net.weight" in all_paths
    assert "_value_head.net.weight" in all_paths


def test_aliased_params_share_storage():
    """Both alias paths must point at the same tensor — IPC handle dedup
    relies on this. If two different storages back the two names, the
    publish dict is wrong shape and the attacher would see two unrelated
    tensors instead of two views on one."""
    pol = _AliasedPolicy()
    p_via_blocks = pol.blocks["action_head"].mean_layer.weight
    p_via_alias  = pol._action_head.mean_layer.weight
    assert p_via_blocks.data_ptr() == p_via_alias.data_ptr()
    assert p_via_blocks is p_via_alias


# ---------------------------------------------------------------------------
# End-to-end (4 + 5): publish dict shape + strict load.
#
# CUDA IPC handles must attach in a *different* process from the owner
# (same-process attach hits "invalid device context"), so we don't run
# the full cross-process IPC dance here — that lives in the dextrah
# training pipeline. Instead, replicate what SharedPolicy's publish
# path builds (the dict-of-paths shape) and assert the attacker's
# strict ``load_state_dict`` accepts it. The 5-line dict-build in
# ``_publish`` is the exact code under test; we mirror it byte-for-byte.
# ---------------------------------------------------------------------------
def _build_publish_dict(module: nn.Module) -> dict:
    """Mirror the dict construction in
    ``shared_policy.py``'s publish path (the line with
    ``remove_duplicate=False``). If this helper drifts from the source,
    update the source too — they're the contract under test."""
    return {
        **{n: p.data for n, p in module.named_parameters(remove_duplicate=False)},
        # Buffers walk goes via ``_persistent_named_buffers`` in the real
        # publish; we have no buffers in this minimal policy so a plain
        # ``named_buffers(remove_duplicate=False)`` is equivalent.
        **{n: b.data for n, b in module.named_buffers(remove_duplicate=False)},
    }


def test_publish_dict_contains_all_alias_paths():
    """The actual fix: the dict the owner publishes must carry both the
    canonical and aliased paths so the attacher's strict load resolves
    every key."""
    pol = _AliasedPolicy()
    published = _build_publish_dict(pol)
    for path in (
        "blocks.action_head.mean_layer.weight",
        "_action_head.mean_layer.weight",
        "blocks.value_head.net.weight",
        "_value_head.net.weight",
        "blocks.action_head.log_std",
        "_action_head.log_std",
    ):
        assert path in published, f"publish dict missing alias path {path!r}"


def test_attacher_strict_load_succeeds_on_publish_dict():
    """The exact failure mode from the 2026-06-05 ant_training run:
    attacher's ``load_state_dict(..., strict=True)`` must succeed on
    the dict the owner published. Before the fix this raised::

        RuntimeError: Error(s) in loading state_dict for _AliasedPolicy:
            Missing key(s): _action_head.mean_layer.weight,
                            _action_head.log_std,
                            _value_head.net.weight, _value_head.net.bias

    With the fix this passes silently.
    """
    owner = _AliasedPolicy()
    published = _build_publish_dict(owner)

    attacher = _AliasedPolicy()
    # Throws RuntimeError without the fix; passes with it. ``assign=True``
    # mirrors the IPC path's use of the param storage in-place.
    attacher.load_state_dict(published, strict=True, assign=True)


def test_attacher_strict_load_fails_without_fix():
    """Negative control: confirm the dedup'd dict (what publish used to
    build) genuinely breaks strict load. If this stops failing, the
    aliasing pattern in ``ComposedPolicy`` changed and the fix may no
    longer be needed."""
    owner = _AliasedPolicy()
    deduped = {n: p.data for n, p in owner.named_parameters()}  # no remove_duplicate=False
    deduped.update({n: b.data for n, b in owner.named_buffers()})  # default dedups too

    attacher = _AliasedPolicy()
    with pytest.raises(RuntimeError, match="Missing key"):
        attacher.load_state_dict(deduped, strict=True, assign=True)


# ---------------------------------------------------------------------------
# Buffer-alias tests — same shape as param tests, but for ``register_buffer``
# state (RunningNorm.mean / .var / .count). This is the exact bug surfaced
# by the 2026-06-08 dextrah dex_scale run::
#
#     RuntimeError: Error(s) in loading state_dict for Critic:
#       Missing key(s) in state_dict: "obs_normalizer.mean",
#         "obs_normalizer.var", "obs_normalizer.count".
#
# The original ``_persistent_named_buffers`` helper called
# ``Module.named_buffers(module)`` without ``remove_duplicate=False`` — so
# only the canonical ``_obs_norm_module.*`` paths got published and the
# attacher's strict load couldn't find ``obs_normalizer.*``. Fix mirrors
# the parameter-side fix in 397483a.
# ---------------------------------------------------------------------------
def test_default_named_buffers_dedups_aliased_submodules():
    """Buffer-side premise check. Mirrors the param-side dedup test."""
    pol = _AliasedPolicy()
    canonical = {n for n, _ in pol.named_buffers()}
    assert "_obs_norm_module.mean" in canonical
    assert "obs_normalizer.mean" not in canonical, (
        "PyTorch default named_buffers() no longer dedups by tensor "
        "identity — the buffer-publish bug premise is broken; revisit "
        "_persistent_named_buffers in shared_policy.py."
    )


def test_remove_duplicate_false_exposes_buffer_alias_paths():
    pol = _AliasedPolicy()
    all_paths = {n for n, _ in pol.named_buffers(remove_duplicate=False)}
    for path in ("_obs_norm_module.mean", "obs_normalizer.mean",
                 "_obs_norm_module.var",  "obs_normalizer.var",
                 "_obs_norm_module.count", "obs_normalizer.count"):
        assert path in all_paths, f"missing buffer alias {path!r}"


def test_aliased_buffers_share_storage():
    """Both alias paths must point at the same buffer storage — IPC
    handle dedup relies on this just like for params."""
    pol = _AliasedPolicy()
    b_canonical = pol._obs_norm_module.mean
    b_alias     = pol.obs_normalizer.mean
    assert b_canonical.data_ptr() == b_alias.data_ptr()
    assert b_canonical is b_alias


def test_persistent_named_buffers_includes_alias_paths():
    """The exact production helper must emit both alias paths. Catches
    the 2026-06-08 regression — ``_persistent_named_buffers`` without
    ``remove_duplicate=False`` returns only the canonical path."""
    from dex_scale.policy_sharing.shared_policy import (
        _persistent_named_buffers,
    )
    pol = _AliasedPolicy()
    paths = {n for n, _ in _persistent_named_buffers(pol)}
    for path in ("_obs_norm_module.mean", "obs_normalizer.mean",
                 "_obs_norm_module.var",  "obs_normalizer.var",
                 "_obs_norm_module.count", "obs_normalizer.count"):
        assert path in paths, (
            f"_persistent_named_buffers missing alias path {path!r}. "
            f"The helper must use remove_duplicate=False on named_buffers — "
            f"matches the parameter-side fix in 397483a."
        )
