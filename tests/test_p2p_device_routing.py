"""Regression: P2P copy process must spawn on the STORAGE's device,
not the writer's device.

The bug
=======
After the writer-device-locality fix (commit 9e3785c), the writer's
``self.device`` is the writer's own GPU (e.g. ``cuda:0``). But the
buffer's actual storage lives on the OWNER's GPU (the device the
shard was allocated on, e.g. ``cuda:1`` for a disjoint layout).

``_get_or_create_p2p`` had two branches:

  * single-shard: ``device = self.device``   ← BUG: writer's device
  * multi-shard:  ``device = self.shard_devices[shard_idx]``
                  (falls back to ``self.config.device``)

In disjoint layouts (e.g. learner on cuda:1, rollout on cuda:0,
``num_shards=1``), the single-shard branch spawned the P2P copy
process on cuda:0 (writer's device). The P2P process then tried to
attach to the cuda:1 storage via the IPC handle and PyTorch refused::

    RuntimeError: Attempted to set the storage of a tensor on device
    "cuda:0" to a storage on different device "cuda:1". This is no
    longer allowed; the devices must match.

The fix
=======
Both branches use ``shard_devices[shard_idx]`` (populated by
``attach_via_ipc`` from the owner's handles file via the
``owner_device`` field, ``tensor_store.py:298``). The P2P
process always spawns on the storage's device, where it can attach
to the IPC tensor.

What this test pins
===================
1. Code shape: ``_get_or_create_p2p`` reads ``shard_devices[...]``,
   NOT ``self.device``, when picking the P2P process's device. Catches
   the regression where the single-shard branch reaches back for
   ``self.device``.
2. Buffer-name shape stays per-shard for multi-shard runs.
"""

from __future__ import annotations

from types import SimpleNamespace
import inspect
import textwrap

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


def _get_p2p_source() -> str:
    src = textwrap.dedent(inspect.getsource(SharedGPUStorage._get_or_create_p2p))
    open_q = src.find('"""')
    if open_q != -1:
        close_q = src.find('"""', open_q + 3)
        if close_q != -1:
            src = src[:open_q] + src[close_q + 3:]
    return src


def test_p2p_device_uses_shard_devices_not_self_device():
    """The P2P process device must come from ``shard_devices``
    (populated from the owner's IPC handle), not from ``self.device``
    (writer's device). Pre-fix, the single-shard branch did
    ``device = self.device`` which broke disjoint layouts."""
    src = _get_p2p_source()

    # The assignment ``device = self.device`` is the bug signature.
    # Allow ``self.shard_devices`` reads; forbid bare ``self.device`` reads.
    code_lines = [line for line in src.splitlines() if line.strip()]
    for line in code_lines:
        # Match assignments like ``device = self.device`` (whitespace
        # tolerant). Won't match ``self.shard_devices`` or ``device = ...
        # self.shard_devices[...]``.
        stripped = line.strip()
        if stripped.startswith("device") and "=" in stripped:
            rhs = stripped.split("=", 1)[1].strip()
            assert rhs != "self.device", (
                f"BUG: ``device = self.device`` in _get_or_create_p2p. "
                f"P2P device must come from ``shard_devices[shard_idx]`` "
                f"(storage's device), not the writer's ``self.device``. "
                f"Pre-fix this broke disjoint layouts (writer cuda:0, "
                f"learner cuda:1) with a cross-device IPC storage rebind "
                f"refusal from PyTorch."
            )


def test_p2p_reads_shard_devices():
    """Positive form: ``_get_or_create_p2p`` must reference
    ``shard_devices`` to pick the device."""
    src = _get_p2p_source()
    assert "self.shard_devices[shard_idx]" in src or "shard_devices[shard_idx]" in src, (
        "_get_or_create_p2p should pick the P2P device from "
        "``shard_devices[shard_idx]``, which is populated by "
        "``attach_via_ipc`` to reflect the owner's storage device."
    )


def test_p2p_buffer_name_per_shard_for_multishard():
    """The multi-shard naming convention must remain — the IPC handles
    file for shard N is ``{buffer_name}_shard{N}_cuda_handles.pkl``,
    and P2P uses that file via ``buffer_name = f"...shard{N}"``."""
    src = _get_p2p_source()
    assert "buffer_name = self._shard_name(shard_idx)" in src, (
        "the P2P process must open shard N's own handles file, "
        "otherwise it would try to read the legacy single-shard handles file."
    )
    from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

    multi = SimpleNamespace(num_shards=4, config=SimpleNamespace(buffer_name="job"))
    single = SimpleNamespace(num_shards=1, config=SimpleNamespace(buffer_name="job"))
    assert SharedGPUStorage._shard_name(multi, 2) == "job_shard2"
    assert SharedGPUStorage._shard_name(single, 0) == "job"
