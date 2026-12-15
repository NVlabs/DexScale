"""FrozenPolicyBuffer: storage-aware (BlockGraph alias) clone + RW-lock state.

CPU-only, no IPC/multi-process — exercises the two correctness-critical pieces:
  1. allocate() preserves the live alias structure (shared storage, weight-tying,
     view/slice aliases) in the snapshot, and the snapshot's values match.
  2. The RW-lock state machine: best_effort skips on an active reader, blocking
     waits, the reader refcount is balanced, and publish() refreshes the snapshot.
"""

import torch

from dex_scale.policy_sharing.frozen_policy import FrozenPolicyBuffer

CPU = torch.device("cpu")


def _ptr(t):
    return t.untyped_storage().data_ptr()


def test_allocate_preserves_aliasing():
    base = torch.randn(4, 8)
    tied = torch.randn(6, 6)
    live = {"model": {
        "a.weight": base,            # storage S1
        "b.weight": base,            # ALIAS of a.weight (BlockGraph dual path) — same S1
        "enc.w": tied,               # storage S2
        "dec.w": tied,               # weight-tying — same S2
        "slice": base[1:3, :],       # VIEW into S1 (offset, sub-shape)
        "indep": torch.randn(3, 3),  # storage S3 (distinct)
    }}
    fb = FrozenPolicyBuffer("test_frozen_alias", is_owner=True, frozen_device=CPU)
    try:
        frozen = fb.allocate(live)["model"]

        # (1) aliased names collapse to ONE frozen storage, like the live module.
        assert _ptr(frozen["a.weight"]) == _ptr(frozen["b.weight"]), "a/b alias lost"
        assert _ptr(frozen["enc.w"]) == _ptr(frozen["dec.w"]), "weight-tying lost"
        assert _ptr(frozen["slice"]) == _ptr(frozen["a.weight"]), "view alias lost"
        # distinct storages stay distinct (and distinct from the aliased groups).
        ptrs = {_ptr(frozen["a.weight"]), _ptr(frozen["enc.w"]), _ptr(frozen["indep"])}
        assert len(ptrs) == 3, f"expected 3 distinct storages, got {ptrs}"
        # frozen storage is NOT the live storage (it's a real snapshot copy).
        assert _ptr(frozen["a.weight"]) != _ptr(live["model"]["a.weight"]), "not copied"

        # (2) shapes/strides/offsets and values reproduce the live tensors.
        for k, t in live["model"].items():
            assert frozen[k].shape == t.shape, f"{k} shape"
            assert frozen[k].stride() == t.stride(), f"{k} stride"
            assert frozen[k].storage_offset() == t.storage_offset(), f"{k} offset"
            assert torch.equal(frozen[k], t), f"{k} value"

        # (3) the alias is LIVE inside the snapshot: a write through one name is
        # visible through every name sharing that storage.
        frozen["a.weight"][1, 0] = 123.0
        assert frozen["b.weight"][1, 0] == 123.0, "frozen a/b alias not live"
        assert frozen["slice"][0, 0] == 123.0, "frozen view alias not live"  # slice=base[1:3] → [0,0]=base[1,0]
        assert frozen["indep"][1, 0] != 123.0, "distinct storage wrongly aliased"
    finally:
        fb.close()
    print("PASS test_allocate_preserves_aliasing")


def test_publish_refreshes_and_preserves_aliasing():
    base = torch.zeros(2, 3)
    live = {"model": {"a": base, "b": base}}  # aliased
    fb = FrozenPolicyBuffer("test_frozen_publish", is_owner=True, frozen_device=CPU)
    try:
        frozen = fb.allocate(live)["model"]
        assert torch.equal(frozen["a"], torch.zeros(2, 3))

        bumped = []
        base.add_(7.0)                       # learner "trains": mutate live
        ok = fb.publish(live, on_published=lambda: bumped.append(1))
        assert ok is True
        assert bumped == [1], "on_published not called on a real publish"
        assert torch.equal(frozen["a"], torch.full((2, 3), 7.0)), "snapshot not refreshed"
        assert _ptr(frozen["a"]) == _ptr(frozen["b"]), "publish broke the alias"
    finally:
        fb.close()
    print("PASS test_publish_refreshes_and_preserves_aliasing")


def test_best_effort_skips_when_reader_active():
    live = {"model": {"a": torch.zeros(2, 2)}}
    fb = FrozenPolicyBuffer("test_frozen_skip", is_owner=True, frozen_device=CPU,
                            publish="best_effort")
    try:
        frozen = fb.allocate(live)["model"]
        live["model"]["a"].add_(5.0)
        # Simulate a rollout mid-read: hold a read-lock, then a concurrent publish.
        bumped = []
        with fb.read_guard():
            ok = fb.publish(live, on_published=lambda: bumped.append(1))
        assert ok is False, "best_effort must skip while a reader holds the buffer"
        assert bumped == [], "skipped publish must not bump the version"
        assert torch.equal(frozen["a"], torch.zeros(2, 2)), "skipped publish wrote anyway"
        # No reader now → it publishes.
        ok2 = fb.publish(live, on_published=lambda: bumped.append(1))
        assert ok2 is True and bumped == [1]
        assert torch.equal(frozen["a"], torch.full((2, 2), 5.0))
    finally:
        fb.close()
    print("PASS test_best_effort_skips_when_reader_active")


def test_blocking_publishes_after_readers_drain():
    live = {"model": {"a": torch.ones(2, 2)}}
    fb = FrozenPolicyBuffer("test_frozen_block", is_owner=True, frozen_device=CPU,
                            publish="blocking")
    try:
        fb.allocate(live)
        # No reader → blocking publishes immediately (doesn't hang).
        ok = fb.publish(live, on_published=lambda: None)
        assert ok is True
    finally:
        fb.close()
    print("PASS test_blocking_publishes_after_readers_drain")


def test_read_guard_refcount_balanced():
    fb = FrozenPolicyBuffer("test_frozen_refcount", is_owner=True, frozen_device=CPU)
    try:
        assert fb._state[1] == 0
        with fb.read_guard():
            assert fb._state[1] == 1, "reader_count not incremented"
            with fb.read_guard():  # concurrent readers don't block each other
                assert fb._state[1] == 2, "second reader not counted"
            assert fb._state[1] == 1
        assert fb._state[1] == 0, "reader_count not restored"
    finally:
        fb.close()
    print("PASS test_read_guard_refcount_balanced")


def test_mixed_dtype_aliasing():
    """Byte-level clone must handle heterogeneous dtypes (SFZ FBPolicy publishes
    float params + an RND float-scalar `count` buffer; custom nets may add int/bool
    masks), including same-dtype aliasing among them.
    """
    f = torch.randn(3, 4)
    live = {"model": {
        "w": f, "w_tied": f,                              # float32, aliased
        "count": torch.tensor(1e-4),                      # float32 scalar (RND)
        "step": torch.zeros(5, dtype=torch.long),         # int64 buffer
        "mask": torch.tensor([True, False, True]),        # bool buffer
    }}
    fb = FrozenPolicyBuffer("test_frozen_mixed", is_owner=True, frozen_device=CPU)
    try:
        frozen = fb.allocate(live)["model"]
        for k, t in live["model"].items():
            assert frozen[k].dtype == t.dtype, f"{k} dtype changed"
            assert torch.equal(frozen[k], t), f"{k} value"
        assert _ptr(frozen["w"]) == _ptr(frozen["w_tied"]), "float alias lost"
        assert _ptr(frozen["step"]) != _ptr(frozen["w"]), "int wrongly aliased to float"
    finally:
        fb.close()
    print("PASS test_mixed_dtype_aliasing")


def test_cuda_aliasing_survives_ipc_publish_dedup():
    """The published snapshot must dedup to the SAME distinct-storage count as the
    live module, or the attacher's strict load_state_dict sees a different alias
    structure. Validates the BlockGraph-alias path through the real IPC publisher.
    """
    if not torch.cuda.is_available():
        print("SKIP test_cuda_aliasing_survives_ipc_publish_dedup (no CUDA)")
        return
    from dex_scale.utils.ipc import publish_cuda_tensors, release_ipc_handle

    dev = torch.device("cuda:0")
    w = torch.randn(8, 16, device=dev)
    tied = torch.randn(5, 5, device=dev)
    live = {
        "a.weight": w, "b.weight": w,            # alias → 1 storage
        "enc.w": tied, "dec.w": tied,            # weight-tying → 1 storage
        "slice": w[2:5, :],                      # view of w → same storage
        "indep": torch.randn(4, 4, device=dev),  # distinct
    }  # 6 names, 3 distinct storages

    fb = FrozenPolicyBuffer("test_frozen_cuda", is_owner=True, frozen_device=dev)
    exported_handles = []
    try:
        frozen = fb.allocate({"model": live})["model"]
        live_payload = publish_cuda_tensors(live)
        exported_handles.extend(live_payload["storages"].values())
        frozen_payload = publish_cuda_tensors(frozen)
        exported_handles.extend(frozen_payload["storages"].values())
        n_live = len(live_payload["storages"])
        n_frozen = len(frozen_payload["storages"])
        assert n_live == 3, f"sanity: live should dedup to 3 storages, got {n_live}"
        assert n_frozen == n_live, (
            f"frozen dedup ({n_frozen}) != live ({n_live}) — alias structure diverged; "
            "the attacher's strict load_state_dict would break")
        # narrow CUDA sync path in publish() runs without error
        for v in live.values():
            v.add_(1.0)
        assert fb.publish({"model": live}, on_published=lambda: None) is True
        assert torch.equal(frozen["a.weight"], live["a.weight"])
    finally:
        # This fixture inspects exports without importing them into a client.
        for handle in exported_handles:
            release_ipc_handle(handle)
        fb.close()
    print(f"PASS test_cuda_aliasing_survives_ipc_publish_dedup (live={n_live} frozen={n_frozen} storages)")


if __name__ == "__main__":
    test_allocate_preserves_aliasing()
    test_publish_refreshes_and_preserves_aliasing()
    test_best_effort_skips_when_reader_active()
    test_blocking_publishes_after_readers_drain()
    test_read_guard_refcount_balanced()
    test_mixed_dtype_aliasing()
    test_cuda_aliasing_survives_ipc_publish_dedup()
    print("\nALL FROZEN-POLICY TESTS PASSED")
