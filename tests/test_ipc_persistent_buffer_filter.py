"""Regression test: the IPC publisher must enumerate only persistent
buffers, otherwise ``load_state_dict(strict=True)`` on the attacher
side raises Unexpected key(s).

Triggered when ``RunningNorm`` added ``_synced_*`` as
``persistent=False`` buffers — they appeared in ``named_buffers()`` but
not in ``state_dict()``, so the publisher's tensor list and the
attacher's expected key set diverged.
"""
import torch
import torch.nn as nn

from dex_scale.policy_sharing.shared_policy import (
    _persistent_named_buffers,
)


class _ModuleWithNonPersistentBuffers(nn.Module):
    """Mirrors ``RunningNormDict``'s persistence pattern: a few
    persistent buffers (mean/var/count analogues) plus a few
    non-persistent snapshot buffers."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(4))            # persistent
        self.register_buffer("var", torch.ones(4))              # persistent
        self.register_buffer("count", torch.zeros(1))           # persistent
        self.register_buffer("_synced_n", torch.zeros(1),       persistent=False)
        self.register_buffer("_synced_sum", torch.zeros(4),     persistent=False)


class _NestedWithSubmodule(nn.Module):
    def __init__(self):
        super().__init__()
        self.sub = _ModuleWithNonPersistentBuffers()
        # Also some non-persistent at the OUTER level to confirm the
        # walker handles both layers.
        self.register_buffer("_outer_cache", torch.zeros(3), persistent=False)
        self.register_buffer("outer_weight", torch.ones(3))


def test_persistent_named_buffers_matches_state_dict_simple():
    m = _ModuleWithNonPersistentBuffers()
    persistent = {n for n, _ in _persistent_named_buffers(m)}
    sd_buffer_names = set(m.state_dict().keys()) - {n for n, _ in m.named_parameters()}
    assert persistent == sd_buffer_names
    assert "_synced_n" not in persistent
    assert "_synced_sum" not in persistent


def test_persistent_named_buffers_walks_submodules():
    m = _NestedWithSubmodule()
    persistent = {n for n, _ in _persistent_named_buffers(m)}
    # Persistent at outer + nested submodule, non-persistent at both
    # layers must be filtered.
    assert persistent == {
        "outer_weight",
        "sub.mean", "sub.var", "sub.count",
    }
    assert "_outer_cache" not in persistent
    assert "sub._synced_n" not in persistent
    assert "sub._synced_sum" not in persistent


def test_ipc_publisher_key_set_matches_load_state_dict():
    """Real-world failure mode: build a publisher's expected tensor
    dict, then try to load it via ``strict=True`` on a fresh attacher
    of the same module class. Must round-trip without
    Missing/Unexpected key errors."""
    publisher = _NestedWithSubmodule()
    publisher.sub.mean.copy_(torch.full((4,), 2.0))
    publisher.sub.count.copy_(torch.tensor([7.0]))

    # Build the dict the IPC publisher would publish: params + persistent buffers.
    pub_tensors = {n: p.data for n, p in publisher.named_parameters()}
    pub_tensors.update({n: b.data for n, b in _persistent_named_buffers(publisher)})

    attacher = _NestedWithSubmodule()
    missing, unexpected = attacher.load_state_dict(pub_tensors, strict=True)
    assert missing == [], f"unexpected missing keys: {missing}"
    assert unexpected == [], f"unexpected extra keys: {unexpected}"


def test_running_norm_dict_via_persistent_filter_loads_strict():
    """Combine with the real ``RunningNormDict``: pipe it through the
    publisher filter, then load_state_dict(strict=True). Pins the bug
    that caused 'Unexpected key(s): _synced_n, _synced_sum_x, ...'."""
    from dex_rl.utils.running_norm import RunningNormDict

    publisher = RunningNormDict({"a": (3,), "b": (2,)}, eps=1e-5, clip=5.0)
    publisher.update({"a": torch.randn(8, 3), "b": torch.randn(8, 2)})

    pub_tensors = {n: p.data for n, p in publisher.named_parameters()}
    pub_tensors.update({n: b.data for n, b in _persistent_named_buffers(publisher)})

    attacher = RunningNormDict({"a": (3,), "b": (2,)}, eps=1e-5, clip=5.0)
    missing, unexpected = attacher.load_state_dict(pub_tensors, strict=True)
    assert missing == [], missing
    assert unexpected == [], unexpected
