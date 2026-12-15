"""Raw payload reads for tests that check what a writer put in a shard.

Production reads go through ``SharedSlotBuffer.gather`` inside a draw; a test
that holds the lease itself (``draw_window_anchors`` / ``recent_rows``) reads
the stored rows with this, bypassing the reader's key aliases.
"""
import numpy as np
import torch

_CORE = ("observations", "actions", "rewards", "dones")


def gather_windows(storage, anchor_slots: np.ndarray, rows: torch.Tensor, keys) -> dict[str, torch.Tensor]:
    """``{key: tensor[rows, cols]}`` at the shard-local columns of the global
    ``anchor_slots``; ``rows`` is [M] or [M, W]."""
    shard_lo = storage.shard_index * storage.slots_per_shard
    cols = torch.from_numpy(anchor_slots - shard_lo).pin_memory().to(storage.device, non_blocking=True)
    if rows.dim() == 2:
        cols = cols[:, None]
    store = storage.tensor_store
    return {key: (store.get_core_tensor(key) if key in _CORE else store.get_extra_tensor(key))[rows, cols]
            for key in keys}
