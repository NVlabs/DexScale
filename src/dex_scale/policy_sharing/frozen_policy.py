"""Frozen-policy snapshot with a cross-process reader-writer lock.

Gives the policy the slots' "synced-then-immutable-while-exposed" property with ONE
extra buffer (not double-buffered — big VLA can't afford two copies/GPU). The single
buffer is shared, so an RW-lock serializes the learner's snapshot (writer) against
rollout copies (readers, refcounted/concurrent); best_effort makes the writer skip
rather than stall when a reader holds it. Sync-before-expose mirrors mark_complete.
"""

import mmap
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch

from dex_scale.utils.shared_memory_utils import SharedMemoryLock

_STATE_BYTES = 16          # 2 x int64: [writing, reader_count]
_IDX_WRITING = 0
_IDX_READERS = 1
_SPIN_S = 5e-4             # re-poll while waiting on the (brief) opposite party
_READER_DRAIN_S = 5.0      # a reader holding the guard this long died inside it (SIGKILL/segfault)
_LOCK_TIMEOUT_S = 30.0     # the state lock is held for microseconds; longer means a dead holder


def clone_network_tensors(
    networks: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Copy tensor storage once, preserving tied, sliced and mixed-dtype views."""
    clones: dict[tuple[torch.device, int], torch.UntypedStorage] = {}
    copied: dict[str, dict[str, torch.Tensor]] = {}
    for net, tensors in networks.items():
        copied[net] = {}
        for name, tensor in tensors.items():
            storage = tensor.untyped_storage()
            key = (tensor.device, storage.data_ptr())
            if key not in clones:
                source = torch.empty(0, dtype=torch.uint8, device=tensor.device)
                source.set_(storage, 0, (storage.nbytes(),), (1,))
                clones[key] = source.to(device=device, copy=True).untyped_storage()
            view = torch.empty(0, dtype=tensor.dtype, device=device)
            view.set_(clones[key], tensor.storage_offset(), tensor.shape, tensor.stride())
            copied[net][name] = view
    return copied


class FrozenPolicyBuffer:
    """Single snapshot buffer + cross-process RW-lock.

    Owner allocates the buffer and publishes IT via IPC (rollout copy source);
    attacher only touches the lock + shm state to guard its copy.
    """

    def __init__(
        self,
        policy_name: str,
        *,
        is_owner: bool,
        frozen_device: torch.device,
        publish: str = "best_effort",
        reader_drain_s: float = _READER_DRAIN_S,
        lock_timeout_s: float = _LOCK_TIMEOUT_S,
    ):
        self.policy_name = policy_name
        self.is_owner = is_owner
        self.frozen_device = frozen_device
        self.publish_mode = publish  # "best_effort" | "blocking"
        self.reader_drain_s = reader_drain_s
        self.lock_timeout_s = lock_timeout_s
        self.frozen: Dict[str, Dict[str, torch.Tensor]] = {}  # net -> {name: snapshot tensor}

        self._lock = SharedMemoryLock(f"{policy_name}_frozen_lock", create=is_owner)
        self._state_name = f"{policy_name}_frozen_state"
        self._state_shm = None
        self._state_mmap = None
        self._state = self._create_state() if is_owner else self._attach_state()

    # ---- shm state (mirrors _create/_attach_version_shm) ----------------------

    def _create_state(self) -> np.ndarray:
        from multiprocessing import shared_memory
        try:
            old = shared_memory.SharedMemory(name=self._state_name)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        self._state_shm = shared_memory.SharedMemory(
            name=self._state_name, create=True, size=_STATE_BYTES
        )
        state = np.ndarray((2,), dtype=np.int64, buffer=self._state_shm.buf)
        state[:] = 0
        return state

    def _attach_state(self) -> np.ndarray:
        path = f"/dev/shm/{self._state_name}"
        waited = 0.0
        while not Path(path).exists() and waited < 30.0:
            time.sleep(0.1)
            waited += 0.1
        if not Path(path).exists():
            raise TimeoutError(f"Frozen-policy state shm not found: {self._state_name}")
        fd = os.open(path, os.O_RDWR)
        self._state_mmap = mmap.mmap(fd, _STATE_BYTES)
        os.close(fd)
        return np.ndarray((2,), dtype=np.int64, buffer=self._state_mmap)

    # ---- owner: allocate + snapshot/publish -----------------------------------

    def allocate(self, named_tensors_by_net: Dict[str, Dict[str, torch.Tensor]]):
        """Clone params+buffers into the snapshot, preserving shared-storage aliasing.

        Clones each distinct storage once at BYTE granularity (dtype-agnostic — handles
        mixed float/int/bool params from custom nets like SFZ's PlayNetwork) and rebuilds
        every name as a view, so aliased/tied/sliced tensors keep one storage and the
        snapshot's IPC dedup matches the live module's.
        """
        self.frozen = clone_network_tensors(named_tensors_by_net, self.frozen_device)
        return self.frozen

    def publish(
        self,
        live_by_net: Dict[str, Dict[str, torch.Tensor]],
        on_published: Callable[[], None],
    ) -> bool:
        """Snapshot live->frozen under the write-lock, then publish (owner only).

        Returns True if it published, False if best_effort skipped (a reader was
        active). on_published (e.g. bump the version) runs only on a real publish.
        """
        self._acquire()
        held = True
        try:
            if self._state[_IDX_READERS] > 0:
                if self.publish_mode == "best_effort":
                    return False  # skip; rollout keeps the older snapshot (staleness += 1)
                deadline = time.monotonic() + self.reader_drain_s
                while self._state[_IDX_READERS] > 0:  # blocking: wait for readers to drain
                    if time.monotonic() >= deadline:
                        # A reader that never left the guard is a dead rollout; its
                        # count is wedged. Skip this publish instead of spinning forever.
                        print(f"[FrozenPolicy] ⚠️  {int(self._state[_IDX_READERS])} reader(s) still inside "
                              f"read_guard after {self.reader_drain_s:g}s — a rollout likely died mid-read; "
                              f"skipping this publish.", flush=True)
                        return False
                    self._lock.release()
                    held = False
                    time.sleep(_SPIN_S)
                    self._acquire()
                    held = True
            self._state[_IDX_WRITING] = 1
        finally:
            if held:                      # a timed-out re-acquire must not post a lock we do not hold
                self._lock.release()

        for net, live in live_by_net.items():
            dst = self.frozen[net]
            for name, src in live.items():
                dst[name].copy_(src, non_blocking=True)
        # Sync-before-expose: narrow to the copy's stream (optimizer.step writes are
        # already ordered ahead of it), not a device-wide sync. CPU copies are sync.
        if torch.device(self.frozen_device).type == "cuda":
            torch.cuda.current_stream(self.frozen_device).synchronize()

        self._acquire()
        try:
            self._state[_IDX_WRITING] = 0
            on_published()
        finally:
            self._lock.release()
        return True

    def _acquire(self) -> None:
        if not self._lock.acquire(timeout=self.lock_timeout_s):
            raise RuntimeError(f"frozen-policy state lock not released within {self.lock_timeout_s:g}s: "
                               f"a holder died inside its critical section")

    # ---- attacher: guard the snapshot->local copy -----------------------------

    @contextmanager
    def read_guard(self):
        """Read-lock around the rollout's snapshot->local copy (concurrent readers OK).

        Caller must sync inside the block before it exits, so the writer can't
        overwrite the snapshot while the copy kernel is still in flight.
        """
        self._acquire()
        held = True
        try:
            while self._state[_IDX_WRITING] == 1:  # writer mid-snapshot (brief)
                self._lock.release()
                held = False
                time.sleep(_SPIN_S)
                self._acquire()
                held = True
            self._state[_IDX_READERS] += 1
        finally:
            if held:
                self._lock.release()
        try:
            yield
        finally:
            self._acquire()
            try:
                self._state[_IDX_READERS] -= 1
            finally:
                self._lock.release()

    def close(self):
        try:
            if self._state_mmap is not None:
                self._state_mmap.close()
            if self._state_shm is not None:
                self._state_shm.close()
                if self.is_owner:
                    self._state_shm.unlink()
        except Exception:
            pass
        try:
            if self.is_owner:
                self._lock.unlink()          # the named semaphore is the owner's to remove
        except Exception:
            pass
