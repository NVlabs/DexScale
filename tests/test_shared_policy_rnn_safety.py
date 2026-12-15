"""Unit tests for the RNN-alias-safety machinery in ``SharedPolicy``.



These cover the pure-helper code paths in isolation — no multi-process IPC
required.  The cross-process LSTM regression test
(``test_priv_critic_ipc_e2e.py::test_lstm_critic_ipc_alias_survives_cudnn_reflatten``)
covers the end-to-end behavior; here we verify each piece in isolation
so a regression in one helper produces a focused failure.

Background — the 2026-05-21 dextrah PPO regression:
    ``nn.LSTM`` keeps an internal ``_flat_weights`` cache so cuDNN can
    use its fast path.  After ``load_state_dict(strict=True,
    assign=True)`` replaces the Parameter objects on the attacher side,
    the next forward triggers ``_update_flat_weights`` →
    ``flatten_parameters`` → allocates fresh storage → silently breaks
    the IPC alias.  The attacher then reads stale near-random-init
    weights for the rest of training; PPO clip ratio ≈ 1, policy loss
    ≈ 0, reward plateaus.

The fix has three parts, each unit-tested below:
    1. ``_force_flatten_owner_rnns`` — pre-compact owner-side RNNs
       so cuDNN's stability check passes on subsequent forwards.
    2. ``_reprime_attacher_rnns`` — reset attacher-side
       ``_flat_weights`` / ``_flat_weight_refs`` so cuDNN's
       ``_weights_have_changed`` check returns False, preventing
       the reflatten that would break the alias.
    3. ``_verify_ipc_alignment`` + ``_maybe_sample_alignment`` +
       ``recheck_alignment`` — defensive checks that catch any
       residual drift and gracefully fall back to COPY mode.
"""
from __future__ import annotations

import weakref

import warnings

import pytest
import torch
import torch.nn as nn

from dex_scale.policy_sharing.shared_policy import (
    AliasDriftWarning,
    SharedPolicy,
)


CUDA_AVAILABLE = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# _force_flatten_owner_rnns
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_force_flatten_walks_nested_rnns():
    """Pre-flatten walks ``module.modules()`` so RNNs at any depth are
    covered — including ones nested inside currently-frozen submodules
    (the DAgger ``TrainableModule(cnn, finetune_after=N)`` case)."""
    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, 8)

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 1)
            self.inner = Inner()
            # Frozen by default — pre-flatten should still cover it.
            for p in self.inner.parameters():
                p.requires_grad = False

    m = Outer().cuda()
    n = SharedPolicy._force_flatten_owner_rnns({"m": m})
    assert n == 1, f"Expected exactly 1 nested LSTM flattened, got {n}"

    # After flatten, the LSTM's storage is stable across forwards +
    # optimizer steps. We verify by running a forward and checking
    # data_ptr doesn't change.
    x = torch.randn(2, 3, 4).cuda()
    ptr_before = m.inner.lstm.weight_ih_l0.data_ptr()
    _ = m.inner.lstm(x)
    ptr_after_fwd = m.inner.lstm.weight_ih_l0.data_ptr()
    assert ptr_before == ptr_after_fwd, (
        "Owner-side LSTM storage moved across a forward — "
        "_force_flatten_owner_rnns didn't keep cuDNN's flat cache "
        "compatible with the IPC handle"
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_force_flatten_handles_zero_rnns():
    """Networks without RNNs are no-ops — function returns 0."""
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).cuda()
    n = SharedPolicy._force_flatten_owner_rnns({"m": m})
    assert n == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_force_flatten_covers_multiple_rnn_types():
    """LSTM, GRU, RNN — all are ``nn.RNNBase`` and all should be
    pre-flattened by the same helper."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, 8)
            self.gru = nn.GRU(4, 8)
            self.rnn = nn.RNN(4, 8)

    m = M().cuda()
    n = SharedPolicy._force_flatten_owner_rnns({"m": m})
    assert n == 3


# ---------------------------------------------------------------------------
# _reprime_attacher_rnns
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_reprime_after_assign_keeps_alias_intact_through_forward():
    """The full recipe: owner pre-flattens, attacher load_state_dict +
    re-primes — alias survives an attacher forward pass.

    Without ``_reprime_attacher_rnns``, ``_update_flat_weights`` would
    notice the Parameter swap on the next forward and call
    ``flatten_parameters``, allocating fresh storage and breaking the
    alias.
    """
    owner = nn.LSTM(4, 8).cuda()
    owner.flatten_parameters()  # owner-side recipe step
    owner_ptr = owner.weight_ih_l0.data_ptr()

    attacher = nn.LSTM(4, 8).cuda()
    src_state = {
        n: t.detach()
        for n, t in {
            **dict(owner.named_parameters()),
            **dict(owner.named_buffers()),
        }.items()
    }
    attacher.requires_grad_(False)
    attacher.load_state_dict(src_state, strict=True, assign=True)
    SharedPolicy._reprime_attacher_rnns(attacher)

    # Run a forward — pre-fix this is where the alias would break.
    x = torch.randn(2, 3, 4).cuda()
    _ = attacher(x)

    assert attacher.weight_ih_l0.data_ptr() == owner_ptr, (
        "Attacher's LSTM storage moved after forward despite "
        "_reprime_attacher_rnns. cuDNN reflattened because "
        "_weights_have_changed() returned True."
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_reprime_attacher_sees_owner_mutations_through_alias():
    """End-to-end: after the recipe, owner-side ``.data.fill_()``
    mutations are visible on the attacher's forward output — that's
    the contract IPC alias was supposed to deliver."""
    owner = nn.LSTM(4, 8).cuda()
    owner.flatten_parameters()
    attacher = nn.LSTM(4, 8).cuda()
    src_state = {
        n: t.detach()
        for n, t in {
            **dict(owner.named_parameters()),
            **dict(owner.named_buffers()),
        }.items()
    }
    attacher.requires_grad_(False)
    attacher.load_state_dict(src_state, strict=True, assign=True)
    SharedPolicy._reprime_attacher_rnns(attacher)

    # Pre-flatten owner, mutate, both forward — outputs should match.
    with torch.no_grad():
        owner.weight_ih_l0.data.fill_(0.3)

    x = torch.randn(2, 3, 4).cuda()
    y_owner = owner(x)[0]
    y_attacher = attacher(x)[0]
    diff = (y_owner - y_attacher).abs().max().item()
    assert diff < 1e-6, (
        f"Attacher's output differs from owner's by {diff} after "
        f"owner mutated weight_ih_l0 — IPC alias is broken"
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_reprime_keeps_flat_weight_refs_in_sync():
    """``_flat_weight_refs`` must point at the current Parameters so
    ``_weights_have_changed`` returns False on subsequent forwards."""
    owner = nn.LSTM(4, 8).cuda()
    owner.flatten_parameters()
    attacher = nn.LSTM(4, 8).cuda()
    src_state = {
        n: t.detach()
        for n, t in {
            **dict(owner.named_parameters()),
            **dict(owner.named_buffers()),
        }.items()
    }
    attacher.requires_grad_(False)
    attacher.load_state_dict(src_state, strict=True, assign=True)
    SharedPolicy._reprime_attacher_rnns(attacher)

    for wname, wref in zip(
        attacher._flat_weights_names, attacher._flat_weight_refs
    ):
        # wref is a weakref to the current Parameter; resolving it
        # must yield the same object as getattr(attacher, wname).
        assert wref() is getattr(attacher, wname), (
            f"_flat_weight_refs[{wname}] is stale after re-prime — "
            f"_weights_have_changed() will return True and cuDNN "
            f"will reflatten on next forward"
        )


# ---------------------------------------------------------------------------
# Attribute-tracking integration via __init__ / IPC publish.
# ---------------------------------------------------------------------------


def _make_owner_manager(networks, device="cuda:0", policy_name=None,
                       **kwargs) -> SharedPolicy:
    """Owner-side manager. Uses a unique name per call so multiple
    tests can run in the same process without colliding on the
    /tmp/<name>_*.pkl files."""
    import os
    import uuid
    pname = policy_name or f"test_pm_{uuid.uuid4().hex[:8]}_{os.getpid()}"
    return SharedPolicy(
        policy_name=pname,
        networks=networks,
        device=torch.device(device),
        is_owner=True,
        local_rank=0, local_world_size=1,
        **kwargs,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_owner_records_data_ptrs_at_publish():
    """``_create_ipc_handles`` snapshots every parameter + buffer's
    storage pointer into ``_published_data_ptrs`` for later
    recheck_alignment use."""
    m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2)).cuda()
    mgr = _make_owner_manager({"m": m})
    try:
        published = mgr._published_data_ptrs["m"]
        expected = {
            n: p.data.untyped_storage().data_ptr()
            for n, p in m.named_parameters()
        }
        assert set(published.keys()) >= set(expected.keys())
        for k, v in expected.items():
            assert published[k] == v, (
                f"Published ptr for '{k}' doesn't match the current "
                f"parameter's storage at publish time"
            )
    finally:
        mgr.close()
        mgr.unlink()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_owner_recheck_detects_storage_replacement():
    """If the owner re-allocates a parameter's storage post-publish
    (simulating cuDNN reflatten gone wrong, or a late ``add_module``),
    ``recheck_alignment`` returns the drifted tensor name."""
    m = nn.Linear(4, 2).cuda()
    mgr = _make_owner_manager({"m": m})
    try:
        # No drift initially.
        assert mgr.recheck_alignment() == []

        # Re-allocate the weight's storage. (In production: cuDNN
        # reflatten on an LSTM would do this implicitly.)
        with torch.no_grad():
            new_weight = m.weight.detach().clone()
            m.weight = nn.Parameter(new_weight)

        drifted = mgr.recheck_alignment()
        assert "m.weight" in drifted, (
            f"Owner-side drift not detected. Got drifted={drifted}"
        )
    finally:
        mgr.close()
        mgr.unlink()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_sampled_alignment_handles_tensor_truthiness():
    """Regression: the sampled-alignment check used to combine
    ``params.get(...) or buffers.get(...)`` — but ``A or B`` evaluates
    ``bool(A)``, and for any multi-element tensor that raises
    ``RuntimeError: Boolean value of Tensor with more than one value
    is ambiguous`` (caught in the wild at iter 595 of dextrah teacher).

    The check must use explicit ``is None`` semantics; this test
    triggers the sampled path by setting ``alignment_check_every=1``
    and verifies no exception is raised over many calls."""
    m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2)).cuda()
    mgr = _make_owner_manager({"m": m}, alignment_check_every=1)
    try:
        # Manually populate sample list + flip to attacher-side state so
        # _maybe_sample_alignment exercises its code path. Owner-side
        # never calls _maybe_sample_alignment in normal flow, so we
        # simulate by manipulating private state.
        mgr.sync_strategy = "alias"
        mgr._shared_states["m"] = {
            n: p.data for n, p in m.named_parameters()
        }
        mgr._shared_states["m"].update({
            n: b.data for n, b in m.named_buffers()
        })
        mgr._build_sampleable_tensors()
        assert mgr._sampleable_tensors, (
            "Test setup failed: no tensors available to sample from"
        )
        # Run the sampled check many times — without the fix this would
        # raise on the first multi-element tensor sampled.
        for _ in range(100):
            mgr._maybe_sample_alignment()
        # And sync_strategy should still be alias — no drift was real.
        assert mgr.sync_strategy == "alias"
    finally:
        mgr.close()
        mgr.unlink()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_force_flatten_runs_at_ipc_publish():
    """Constructing a ``SharedPolicy(is_owner=True)`` with an LSTM
    in the networks dict pre-flattens it, so subsequent forwards
    don't move the storage."""
    m = nn.LSTM(4, 8).cuda()
    mgr = _make_owner_manager({"m": m})
    try:
        ptr_after_publish = m.weight_ih_l0.data_ptr()
        x = torch.randn(2, 3, 4).cuda()
        _ = m(x)
        ptr_after_fwd = m.weight_ih_l0.data_ptr()
        assert ptr_after_publish == ptr_after_fwd, (
            "LSTM storage shifted across a forward after IPC publish — "
            "_force_flatten_owner_rnns didn't run or didn't take effect"
        )
        # And recheck_alignment confirms no owner-side drift.
        assert mgr.recheck_alignment() == []
    finally:
        mgr.close()
        mgr.unlink()


# Note: testing the actual ``tensor_from_ipc_handle`` slice-offset
# round-trip in-process isn't possible — CUDA IPC ``_share_cuda_``
# handles raise "invalid device context" when consumed in the same
# process. The slice-offset behavior is covered by the cross-process
# LSTM regression test in ``test_priv_critic_ipc_e2e.py`` (which now
# mutates and asserts on ``weight_hh_l0`` specifically — a Parameter
# at non-zero ``storage_offset`` after ``flatten_parameters``).


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_force_flatten_neuters_flatten_parameters_on_owner():
    """**The real bug** that broke both ALIAS and COPY mode.

    ``torch.nn.LSTM.flatten_parameters`` is NOT idempotent — every
    call relocates the LSTM weight storage (verified empirically:
    ``data_ptr`` changes on each call when weights are slices of
    one buffer with unique offsets, which they always are after
    the FIRST flatten).

    ``LSTMBackbone.encode`` calls ``self.lstm.flatten_parameters()``
    at the start of every forward (backbones/lstm.py:152). So the
    owner's storage MOVES on every forward.

    The IPC handles published at attach time are snapshots — they
    point to the storage that existed at publish time. Once the
    owner's first ``encode`` reallocates, the IPC handles are
    stale. The rollout's ``_copy_tensors_from_shared`` reads from
    the stale storage; ALIAS mode aliases to the stale storage.
    Both modes silently lose ALL training updates after iter 0.

    This is the dextrah PPO regression — both rollouts (ALIAS and
    COPY) read near-random-init weights for the entire run.

    Fix: ``_force_flatten_owner_rnns`` runs ONCE at publish to
    establish the layout, then replaces ``flatten_parameters`` with
    a no-op so subsequent ``encode`` calls can't move the storage.
    cuDNN still uses the fast path because the layout was already
    set up correctly; the no-op just prevents the gratuitous
    reallocation.
    """
    owner = nn.LSTM(8, 16).cuda()
    # Simulate the manager's pre-flatten + (the new) no-op patch.
    SharedPolicy._force_flatten_owner_rnns({"m": owner})

    storage_ptr_after_publish = owner.weight_ih_l0.untyped_storage().data_ptr()

    # Simulate LSTMBackbone.encode forward — calls flatten_parameters first.
    x = torch.randn(2, 4, 8).cuda()
    for i in range(5):
        owner.flatten_parameters()  # explicit call from encode
        _ = owner(x)
        ptr = owner.weight_ih_l0.untyped_storage().data_ptr()
        assert ptr == storage_ptr_after_publish, (
            f"Owner storage moved on iter {i}: "
            f"published={storage_ptr_after_publish}, now={ptr}. "
            f"flatten_parameters wasn't neutered — IPC handles will "
            f"go stale and the rollout will read frozen weights "
            f"forever. This is the dextrah PPO regression bug."
        )

    # Sanity: in-place mutations on the owner are visible to whoever
    # holds a view into the published storage (i.e., the rollout via
    # IPC).
    with torch.no_grad():
        owner.weight_ih_l0.data.fill_(0.42)
    storage_ptr_after_mutate = owner.weight_ih_l0.untyped_storage().data_ptr()
    assert storage_ptr_after_mutate == storage_ptr_after_publish, (
        "Owner storage moved during optimizer-step-like mutation; "
        "IPC consumers will read stale data."
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_reprime_neuters_flatten_parameters_on_attacher():
    """Regression: ``LSTMBackbone.encode`` calls
    ``self.lstm.flatten_parameters()`` at the start of every forward
    (line 152 in dex_rl's backbones/lstm.py). On the attacher, this
    re-allocates the LSTM weight storage and silently breaks the IPC
    alias on the very first inference call.

    This is the bug that survived the slice-offset + reprime fix
    (which only catches the cuDNN ``_update_flat_weights`` path on
    forward — not explicit ``flatten_parameters`` calls from
    upstream code like LSTMBackbone.encode).

    The fix: ``_reprime_attacher_rnns`` must also neutralize
    ``flatten_parameters`` itself on each attacher-side RNN. The
    owner has already flattened before publishing IPC, so further
    flatten calls from the attacher are pure alias-breaking churn.

    This is the production bug behind dextrah PPO's plateaued reward
    (clip_frac ≈ 0.2 vs gold's ≈ 0.1, ~3x reward gap at iter ~100).
    """
    owner = nn.LSTM(8, 16).cuda()
    owner.flatten_parameters()
    owner_storage_ptr = owner.weight_ih_l0.untyped_storage().data_ptr()

    src_state = {
        n: t.detach()
        for n, t in {**dict(owner.named_parameters()),
                     **dict(owner.named_buffers())}.items()
    }
    attacher = nn.LSTM(8, 16).cuda()
    attacher.requires_grad_(False)
    attacher.load_state_dict(src_state, strict=True, assign=True)
    # Re-prime via SharedPolicy's helper (which must also neutralize
    # flatten_parameters to fix the bug).
    SharedPolicy._reprime_attacher_rnns(attacher)

    # Simulate what LSTMBackbone.encode does on every forward.
    attacher.flatten_parameters()

    # Without the fix: storage was re-allocated, alias broken.
    # With the fix: flatten_parameters was neutered, storage intact.
    assert attacher.weight_ih_l0.untyped_storage().data_ptr() == owner_storage_ptr, (
        "Attacher's flatten_parameters reallocated storage despite "
        "_reprime_attacher_rnns. The IPC alias is now broken — owner's "
        "subsequent weight mutations won't propagate to the attacher's "
        "inference. This is the dextrah PPO regression bug."
    )

    # And mutations on owner must propagate to attacher.
    with torch.no_grad():
        owner.weight_ih_l0.data.fill_(0.42)
    diff = (owner.weight_ih_l0.data - attacher.weight_ih_l0.data).abs().max()
    assert diff.item() < 1e-6, (
        f"After owner mutate to 0.42, attacher reads "
        f"{attacher.weight_ih_l0.mean().item():.4f} — alias broken"
    )

    # Forward outputs must match (the practical impact).
    x = torch.randn(2, 4, 8).cuda()
    y_owner = owner(x)[0]
    y_attacher = attacher(x)[0]
    assert (y_owner - y_attacher).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Warning contract — AliasDriftWarning is the channel external callers
# (CI configs, pytest filters) can use to escalate silent drift into
# loud failures.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_owner_recheck_emits_alias_drift_warning():
    """Owner-side drift triggers ``AliasDriftWarning`` (via
    ``warnings.warn``) so test runs / CI can promote it to a hard
    failure via warning filters."""
    m = nn.Linear(4, 2).cuda()
    mgr = _make_owner_manager({"m": m})
    try:
        # Replace the weight's storage to simulate drift.
        with torch.no_grad():
            m.weight = nn.Parameter(m.weight.detach().clone())

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", AliasDriftWarning)
            drifted = mgr.recheck_alignment()

        assert drifted, "Expected recheck to find drift"
        assert any(
            issubclass(w.category, AliasDriftWarning) for w in captured
        ), (
            f"Expected AliasDriftWarning to be raised; got categories: "
            f"{[w.category.__name__ for w in captured]}"
        )
        # The warning text must include the policy name and at least one
        # drifted tensor — otherwise the user can't tell what went wrong.
        msg = str(captured[0].message)
        assert mgr.policy_name in msg
        assert "weight" in msg
    finally:
        mgr.close()
        mgr.unlink()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_alias_drift_warning_promotable_to_error():
    """CI configs can promote drift warnings to errors via
    ``warnings.filterwarnings("error", category=AliasDriftWarning)``.
    Verify the warning category integrates correctly with that flow."""
    m = nn.Linear(4, 2).cuda()
    mgr = _make_owner_manager({"m": m})
    try:
        with torch.no_grad():
            m.weight = nn.Parameter(m.weight.detach().clone())

        with warnings.catch_warnings():
            warnings.simplefilter("error", AliasDriftWarning)
            with pytest.raises(AliasDriftWarning):
                mgr.recheck_alignment()
    finally:
        mgr.close()
        mgr.unlink()


# ---------------------------------------------------------------------------
# Tests for the algorithm-side hook contract live in dex_rl/tests; here
# we cover the dex_scale glue end-to-end via the LSTM e2e regression
# test (``test_priv_critic_ipc_e2e.py``), which runs the full owner +
# attacher process pair.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_frozen_owner_recheck_tracks_the_exported_snapshot_after_live_weights_move():
    """Frozen mode exports the snapshot, not the live parameters: recheck_alignment
    stays clean while live storage changes and still flags exported storage moving."""
    m = nn.Linear(4, 2).cuda()
    mgr = _make_owner_manager({"model": m}, inference_policy="frozen", frozen_publish="best_effort")
    try:
        assert mgr.recheck_alignment() == []
        m.weight = nn.Parameter(m.weight.detach().clone())
        mgr.publish()
        assert mgr.recheck_alignment() == []
        snapshot = mgr._frozen.frozen["model"]
        snapshot["weight"] = snapshot["weight"].detach().clone()   # the export moved: rollouts alias stale storage
        assert "model.weight" in mgr.recheck_alignment()
    finally:
        mgr.close()
        mgr.unlink()
