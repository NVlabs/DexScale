"""CPU shared-memory layout and lock for GPU replay coordination.

SlotManager binds the per-slot columns into dex-rl's SlotTable. Callers hold
this metadata's process lock for coordinated mutations; counter methods are
ordinary shared-memory reads and writes, not atomic operations by themselves.
"""

from __future__ import annotations

from multiprocessing import shared_memory
from typing import TYPE_CHECKING

import numpy as np
import torch
from dex_rl.buffers.publication_index import PublicationIndex
from dex_rl.core.types import WindowMode, validate_window_mode

from dex_scale.utils.shared_memory_utils import DirectMemoryMapper, SharedMemoryLock

if TYPE_CHECKING:
    from dex_rl.buffers.logical_windows import LogicalStorage

# Slot status codes
STATUS_EMPTY = 0
STATUS_FILLING = 1
STATUS_COMPLETE = 2


class MetadataLockTimeout(RuntimeError):
    """The shared metadata semaphore stayed held past the metadata's ``lock_timeout_s``."""


class StorageShutdown(RuntimeError):
    """The owner is retiring this allocation; clients must release their mappings."""


class SharedMetadata:
    """
    Manages CPU shared memory metadata for GPU buffer coordination.

    Global metadata fields (shared by all processes):
    [0] (reserved)
    [1] (reserved)
    [2] shutdown_flag: 1 if learner requested shutdown, 0 otherwise
    [3] (reserved)
    [4] (reserved — status counts derive from slot_status; see get_*_count)
    [5] (reserved)
    [6] (reserved)
    [7] num_active_writer_connections: Count of attached writer processes (rollout workers)
    [8] (reserved — was a single shared scalar_aggregate_contributions counter;
        replaced by the per-shard counters at [11..] below)
    [9] num_active_reader_connections: Count of attached reader clients
    [10] (reserved)
    [11 .. 11+MAX_SHARDS) scalar_aggregate_contributions[shard]: per-shard count of
        horizons added to that shard's scalar aggregates since its last reset. One
        counter per learner shard (= local rank) so each (numerator, count) pair is
        owned by exactly one rank — no cross-rank reset race, consistent under
        concurrent producers and staggered DDP ranks.

    Per-slot metadata (arrays of length max_num_slots):
    - slot_worker_ids: Which worker owns this slot (or -1 if empty)
    - slot_status: State of this slot (STATUS_*)
    - slot_last_updated: Unix timestamp of last update (claim time / heartbeat)
    - slot_claim_seq: monotonic claim order — the age key the slot table sorts by
    - slot_policy_version: Policy version that produced this slot (set at
      mark_complete) — read by the learner for the staleness/version-gap metric
    - slot_times_trained: how many training batches included this slot
      (incremented at consume/retention time)
    - slot_priority: learner-writable PER priority (insert at 1.0)
    - slot_transitions_drawn: window-draw usage counter (+= W per anchor hit;
      usage fraction = drawn / T)
    - slot_lease_count: active read leases — a leased COMPLETE slot must not
      be evicted or freed before the reader finishes
    """

    METADATA_SIZE = 1024
    # Per-shard scalar-aggregate contribution counters occupy [_SCALAR_CONTRIB_BASE
    # .. _SCALAR_CONTRIB_BASE + _MAX_SHARDS). _MAX_SHARDS bounds learner ranks per node
    # (LOCAL_WORLD_SIZE); 16 covers any current node. METADATA_SIZE (1024 B = 128 int64)
    # has ample room.
    _SCALAR_CONTRIB_BASE = 11
    _MAX_SHARDS = 16

    # Counter slot indices
    _WRITER_CONNECTIONS_SLOT = 7   # attached rollout writers
    _READER_CONNECTIONS_SLOT = 9   # attached reader clients

    # Global counters (after the per-shard contribution block). The first five are
    # the dex_rl Counters a SlotTable keeps, backed here so every process shares
    # them (inserted/trained in TRANSITION units; discarded_unread counts slots
    # recycled or swept with times_trained == 0). "generation" is host-only — the
    # SlotTable never reads it — sharing this block only for the same lock discipline.
    _COUNTER_BASE = _SCALAR_CONTRIB_BASE + _MAX_SHARDS              # 27
    COUNTER_SLOTS = {
        "inserted": _COUNTER_BASE,
        "trained": _COUNTER_BASE + 1,
        "discarded_unread": _COUNTER_BASE + 2,
        "next_claim_seq": _COUNTER_BASE + 3,
        "cursor": _COUNTER_BASE + 4,
        # Host-only (the SlotTable does not read it): the pool-reset generation,
        # bumped by clear() within this allocation. A slot claimed at an older
        # generation is retired at mark_complete instead of becoming COMPLETE,
        # so a fill that started before the reset cannot repopulate the pool.
        "generation": _COUNTER_BASE + 5,
    }
    _WINDOW_MODE_SLOT = _COUNTER_BASE + len(COUNTER_SLOTS)
    _LOGICAL_BLOCK_SLOT = _WINDOW_MODE_SLOT + 1
    _PUBLICATION_TRACKING_SLOT = _LOGICAL_BLOCK_SLOT + 1
    # Shard membership: the grid is sized for _MAX_SHARDS; a shard exists only
    # while its owner holds its bit in the present mask. Owners register after
    # their IPC handles are published and deregister after draining; writers
    # re-read the set when the epoch changes. Fixed cohorts register every shard
    # before the ready flag, so the fixed path sees a full mask.
    _SHARD_PRESENT_SLOT = _PUBLICATION_TRACKING_SLOT + 1
    _SHARD_DRAINING_SLOT = _SHARD_PRESENT_SLOT + 1
    _SHARD_EPOCH_SLOT = _SHARD_DRAINING_SLOT + 1
    _SHARD_DEVICE_BASE = _SHARD_EPOCH_SLOT + 1            # CUDA ordinal per shard, -1 = absent
    _SHARD_ATTACH_BASE = _SHARD_DEVICE_BASE + _MAX_SHARDS  # writers mapping each shard's tensors
    GLOBAL_METADATA_FIELDS = _SHARD_ATTACH_BASE + _MAX_SHARDS
    # These layouts fence clients without publication and shard-membership tracking.
    _WINDOW_LAYOUT_IDS = {"default": 8, "logical": 9, "trailing": 10}

    # Per-slot column table: (attr name, dtype, fill value). Arrays are laid
    # out consecutively in one shm block, each aligned to its own itemsize.
    # Create and attach both map from this single table — layout can't skew.
    _SLOT_FIELDS = (
        ("slot_worker_ids", np.int32, -1),
        ("slot_status", np.int8, STATUS_EMPTY),
        ("slot_last_updated", np.float64, 0.0),
        ("slot_claim_seq", np.int64, -1),
        ("slot_policy_version", np.int64, 0),
        ("slot_times_trained", np.int64, 0),   # int64 like dex-rl's SlotTable: an unbounded re-read count
        ("slot_priority", np.float32, 1.0),
        ("slot_transitions_drawn", np.int64, 0),
        ("slot_lease_count", np.int32, 0),
        # Host-only bookkeeping (like slot_worker_ids / slot_last_updated; NOT
        # bound into dex_rl's SlotTable): the buffer generation at claim time.
        # mark_complete retires a slot whose claim generation is stale.
        ("slot_claim_generation", np.int64, -1),
    )

    #: Critical sections are microseconds long; a holder that has not released
    #: after this long died mid-mutation (SIGKILL/OOM) and the semaphore is not
    #: robust, so every attached process would hang silently without a bound.
    LOCK_TIMEOUT_S = 30.0

    def __init__(
        self,
        buffer_name: str,
        max_num_slots: int,
        create: bool = True,
        window_mode: WindowMode = "default",
        logical_block_slots: int | None = None,
        track_publications: bool = False,
        lock_timeout_s: float = LOCK_TIMEOUT_S,
    ):
        """
        Initialize buffer metadata.

        Args:
            buffer_name: Unique name for this buffer
            max_num_slots: Maximum number of parallel slots
            create: If True, create new metadata. If False, attach to existing.
            lock_timeout_s: Seconds a blocking acquire waits before MetadataLockTimeout.
        """
        self.buffer_name = buffer_name
        self.max_num_slots = max_num_slots
        self.lock_timeout_s = lock_timeout_s
        self.create = create
        self.window_mode = validate_window_mode(window_mode)
        self.logical_storage: LogicalStorage | None = None
        self.publications: PublicationIndex | None = None
        self.track_publications = track_publications
        self.logical_block_slots = logical_block_slots
        if create and window_mode == "logical":
            from dex_rl.buffers.logical_windows import LogicalStorage
            if logical_block_slots is None:
                raise ValueError("logical metadata creation requires logical_block_slots")
            LogicalStorage.word_count(max_num_slots, logical_block_slots)

        # Setup main metadata and lock
        self._setup_metadata(create)
        if create:
            self.metadata[self._WINDOW_MODE_SLOT] = self._WINDOW_LAYOUT_IDS[window_mode]
        elif self.metadata[self._WINDOW_MODE_SLOT] != self._WINDOW_LAYOUT_IDS[window_mode]:
            self.close()
            raise ValueError("window_mode differs or logical metadata layout differs between owner and attaching process")
        if create:
            self.metadata[self._PUBLICATION_TRACKING_SLOT] = int(track_publications)
        elif bool(self.metadata[self._PUBLICATION_TRACKING_SLOT]) != track_publications:
            self.close()
            raise ValueError("publication tracking differs between owner and attaching process")
        if window_mode == "logical":
            if create:
                self.metadata[self._LOGICAL_BLOCK_SLOT] = logical_block_slots
            else:
                owner_block_slots = int(self.metadata[self._LOGICAL_BLOCK_SLOT])
                if logical_block_slots is not None and logical_block_slots != owner_block_slots:
                    self.close()
                    raise ValueError("logical_block_slots differs between owner and attaching process")
                self.logical_block_slots = owner_block_slots

        # Setup per-slot metadata
        self._setup_slot_metadata(create)

    def _setup_metadata(self, create: bool):
        """Setup CPU shared memory for global metadata."""
        metadata_name = f"{self.buffer_name}_meta"

        if create:
            try:
                # Clean up existing
                shm = shared_memory.SharedMemory(name=metadata_name)
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

            self.metadata_shm = shared_memory.SharedMemory(
                name=metadata_name,
                create=True,
                size=self.METADATA_SIZE
            )

            # Initialize metadata
            metadata = np.ndarray(
                (self.GLOBAL_METADATA_FIELDS,),
                dtype=np.int64,
                buffer=self.metadata_shm.buf
            )
            metadata[:] = 0
            metadata[self._SHARD_DEVICE_BASE:self._SHARD_DEVICE_BASE + self._MAX_SHARDS] = -1
        else:
            # Attach using direct mmap (rollout process)
            self.metadata_mmap = DirectMemoryMapper.attach(metadata_name, self.METADATA_SIZE)
            self.metadata_shm = DirectMemoryMapper.create_fake_shm_wrapper(metadata_name, self.metadata_mmap)

        # Create numpy view
        metadata_np = np.ndarray(
            (self.GLOBAL_METADATA_FIELDS,),
            dtype=np.int64,
            buffer=self.metadata_shm.buf
        )
        self.metadata = torch.from_numpy(metadata_np)

        # Create shared memory lock
        self._lock = SharedMemoryLock(
            name=f"{self.buffer_name}_metadata",
            create=create
        )

    def _slot_layout(self) -> tuple[list, int]:
        """Compute (name, dtype, fill, offset) for every per-slot column plus
        the total byte size, from the single _SLOT_FIELDS table."""
        layout = []
        offset = 0
        for name, dtype, fill in self._SLOT_FIELDS:
            item = np.dtype(dtype).itemsize
            offset = ((offset + item - 1) // item) * item   # align to itemsize
            layout.append((name, dtype, fill, offset))
            offset += self.max_num_slots * item
        return layout, offset

    def _setup_slot_metadata(self, create: bool):
        """Setup per-slot metadata in shared memory."""
        slot_meta_name = f"{self.buffer_name}_env_meta"

        layout, used = self._slot_layout()
        logical_offset = (used + 7) // 8 * 8
        logical_words = 0
        if self.window_mode == "logical":
            from dex_rl.buffers.logical_windows import LogicalStorage
            logical_words = LogicalStorage.word_count(self.max_num_slots, self.logical_block_slots)
            used = logical_offset + logical_words * 8
        publication_offset = (used + 7) // 8 * 8
        publication_words = 0
        if self.track_publications:
            publication_words = PublicationIndex.word_count(self.max_num_slots)
            used = publication_offset + publication_words * 8
        slot_meta_size = ((used // 4096) + 1) * 4096  # Round up to page size

        if create:
            try:
                shm = shared_memory.SharedMemory(name=slot_meta_name)
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

            self.slot_meta_shm = shared_memory.SharedMemory(
                name=slot_meta_name,
                create=True,
                size=slot_meta_size
            )
        else:
            slot_meta_mmap = DirectMemoryMapper.attach(slot_meta_name, slot_meta_size)
            self.slot_meta_shm = DirectMemoryMapper.create_fake_shm_wrapper(slot_meta_name, slot_meta_mmap)

        for name, dtype, fill, offset in layout:
            arr = np.ndarray(
                (self.max_num_slots,), dtype=dtype,
                buffer=self.slot_meta_shm.buf, offset=offset
            )
            if create:
                arr[:] = fill
            setattr(self, name, arr)

        if self.window_mode == "logical":
            words = torch.frombuffer(
                self.slot_meta_shm.buf, dtype=torch.int64,
                count=logical_words, offset=logical_offset)
            if create:
                words.zero_()
            self.logical_storage = LogicalStorage(words, self.max_num_slots, self.logical_block_slots)
        if self.track_publications:
            words = torch.frombuffer(self.slot_meta_shm.buf, dtype=torch.int64,
                                     count=publication_words, offset=publication_offset)
            if create:
                words.zero_()
            self.publications = PublicationIndex(words, self.max_num_slots)

    # === Per-shard scalar-aggregate contribution counters ===
    # The writer that routes a horizon's aggregates to shard S bumps S's counter in
    # the same lock cycle as the adds; shard S's owner reads + resets only its own.

    def _shard_contrib_slot(self, shard_idx: int) -> int:
        if not (0 <= shard_idx < self._MAX_SHARDS):
            raise ValueError(
                f"shard_idx={shard_idx} out of range [0, {self._MAX_SHARDS}); "
                f"bump SharedMetadata._MAX_SHARDS for more ranks per node."
            )
        return self._SCALAR_CONTRIB_BASE + shard_idx

    def increment_shard_contributions(self, shard_idx: int, delta: int = 1):
        """Bump shard `shard_idx`'s contribution counter (must hold lock)."""
        self.metadata[self._shard_contrib_slot(shard_idx)] += delta

    def get_shard_contributions(self, shard_idx: int) -> int:
        """Read shard `shard_idx`'s contribution counter."""
        return int(self.metadata[self._shard_contrib_slot(shard_idx)])

    def reset_shard_contributions(self, shard_idx: int):
        """Zero shard `shard_idx`'s contribution counter (must hold lock)."""
        self.metadata[self._shard_contrib_slot(shard_idx)] = 0

    # === Shard membership (hold the lock for every mutation) ===

    def shard_present_mask(self) -> int:
        return int(self.metadata[self._SHARD_PRESENT_SLOT])

    def shard_draining_mask(self) -> int:
        return int(self.metadata[self._SHARD_DRAINING_SLOT])

    def shard_epoch(self) -> int:
        """Bumped by every membership change; a lock-free read decides whether to refresh."""
        return int(self.metadata[self._SHARD_EPOCH_SLOT])

    def present_shards(self) -> list[int]:
        mask = self.shard_present_mask()
        return [i for i in range(self._MAX_SHARDS) if mask >> i & 1]

    def active_shards(self) -> list[int]:
        """Present shards still accepting claims."""
        mask = self.shard_present_mask() & ~self.shard_draining_mask()
        return [i for i in range(self._MAX_SHARDS) if mask >> i & 1]

    def shard_device(self, shard_idx: int) -> int:
        """CUDA ordinal of a present shard's storage, -1 when absent."""
        return int(self.metadata[self._SHARD_DEVICE_BASE + self._shard_slot_index(shard_idx)])

    def register_shard(self, shard_idx: int, device_ordinal: int) -> int:
        """Publish a shard whose handles are already readable. Returns the new epoch."""
        i = self._shard_slot_index(shard_idx)
        if self.shard_present_mask() >> i & 1:
            raise ValueError(f"shard {shard_idx} is already registered")
        self.metadata[self._SHARD_DEVICE_BASE + i] = int(device_ordinal)
        self.metadata[self._SHARD_PRESENT_SLOT] |= 1 << i
        self.metadata[self._SHARD_DRAINING_SLOT] &= ~(1 << i)
        self.metadata[self._SHARD_EPOCH_SLOT] += 1
        return self.shard_epoch()

    def set_shard_draining(self, shard_idx: int) -> int:
        """Stop new claims on a shard while its writers finish their current ones."""
        i = self._shard_slot_index(shard_idx)
        self.metadata[self._SHARD_DRAINING_SLOT] |= 1 << i
        self.metadata[self._SHARD_EPOCH_SLOT] += 1
        return self.shard_epoch()

    def deregister_shard(self, shard_idx: int) -> int:
        """Remove a drained shard; writers detach at their next refresh. Returns the present mask."""
        i = self._shard_slot_index(shard_idx)
        self.metadata[self._SHARD_PRESENT_SLOT] &= ~(1 << i)
        self.metadata[self._SHARD_DRAINING_SLOT] &= ~(1 << i)
        self.metadata[self._SHARD_DEVICE_BASE + i] = -1
        self.metadata[self._SHARD_EPOCH_SLOT] += 1
        return self.shard_present_mask()

    def shard_attachments(self, shard_idx: int) -> int:
        return int(self.metadata[self._SHARD_ATTACH_BASE + self._shard_slot_index(shard_idx)])

    def change_shard_attachments(self, shard_idx: int, delta: int) -> None:
        self.metadata[self._SHARD_ATTACH_BASE + self._shard_slot_index(shard_idx)] += delta

    def _shard_slot_index(self, shard_idx: int) -> int:
        if not (0 <= shard_idx < self._MAX_SHARDS):
            raise ValueError(f"shard_idx={shard_idx} out of range [0, {self._MAX_SHARDS})")
        return shard_idx

    # === Slot-table counters (must hold lock to write) ===

    def get_counter_named(self, name: str) -> int:
        return int(self.metadata[self.COUNTER_SLOTS[name]])

    def set_counter_named(self, name: str, value: int):
        self.metadata[self.COUNTER_SLOTS[name]] = int(value)

    # === Pool-reset generation within one allocation; hold lock to bump ===

    def get_generation(self) -> int:
        """Current buffer generation (0 at creation)."""
        return self.get_counter_named("generation")

    def bump_generation(self) -> int:
        """Advance the buffer generation (must hold lock). Returns the new value."""
        self.metadata[self.COUNTER_SLOTS["generation"]] += 1
        return self.get_counter_named("generation")

    def add_inserted_units(self, count: int):
        self.metadata[self.COUNTER_SLOTS["inserted"]] += count

    def get_inserted_units(self) -> int:
        return self.get_counter_named("inserted")

    def get_trained_units(self) -> int:
        return self.get_counter_named("trained")

    def get_discarded_untrained(self) -> int:
        return self.get_counter_named("discarded_unread")

    def is_shutdown_requested(self) -> bool:
        """Check if shutdown was requested."""
        return bool(self.metadata[2])

    def request_shutdown(self):
        """Signal shutdown to all processes (must hold lock)."""
        self.metadata[2] = 1

    # === Connection tracking (two-counter: writer + reader) ===

    def increment_writer_connections(self):
        """Increment active writer-connection count (must hold lock)."""
        self.metadata[self._WRITER_CONNECTIONS_SLOT] += 1

    def decrement_writer_connections(self):
        """Decrement active writer-connection count (must hold lock)."""
        self.metadata[self._WRITER_CONNECTIONS_SLOT] -= 1

    def get_active_writer_connections(self) -> int:
        """Get number of active writer connections."""
        return int(self.metadata[self._WRITER_CONNECTIONS_SLOT])

    def increment_reader_connections(self):
        """Increment active reader-connection count (must hold lock)."""
        self.metadata[self._READER_CONNECTIONS_SLOT] += 1

    def decrement_reader_connections(self):
        """Decrement active reader-connection count (must hold lock)."""
        self.metadata[self._READER_CONNECTIONS_SLOT] -= 1

    def get_active_reader_connections(self) -> int:
        """Get number of active reader connections."""
        return int(self.metadata[self._READER_CONNECTIONS_SLOT])

    def get_active_connections(self) -> int:
        """Get total number of active connections (writer + reader)."""
        return self.get_active_writer_connections() + self.get_active_reader_connections()

    # === Slot state queries ===

    def get_empty_count(self) -> int:
        """Number of EMPTY slots, derived from the status column."""
        return int(np.count_nonzero(self.slot_status == STATUS_EMPTY))

    def get_filling_count(self) -> int:
        return int(np.count_nonzero(self.slot_status == STATUS_FILLING))

    def get_complete_count(self) -> int:
        return int(np.count_nonzero(self.slot_status == STATUS_COMPLETE))

    # === Lock management ===

    def acquire_lock(self, block: bool = True, timeout: float | None = None):
        """Acquire metadata lock. A blocking acquire without an explicit
        ``timeout`` is bounded by ``lock_timeout_s`` and fails loud."""
        if not block:
            return self._lock.acquire(block=False)
        acquired = self._lock.acquire(timeout=self.lock_timeout_s if timeout is None else timeout)
        if not acquired and timeout is None:
            self._lock_timed_out()
        return acquired

    def _lock_timed_out(self):
        from dex_scale.utils.hang_debug import dump_now
        dump_now(f"metadata lock {self.buffer_name}")
        raise MetadataLockTimeout(
            f"metadata lock '{self.buffer_name}_metadata' was not released within "
            f"{self.lock_timeout_s:g}s: a holder likely died inside a critical section, so the "
            f"slot table may be half-mutated — failing loud instead of hanging every attached process")

    def release_lock(self):
        """Release metadata lock."""
        self._lock.release()

    def __enter__(self):
        """Context manager: acquire lock (bounded, see :meth:`acquire_lock`)."""
        self.acquire_lock()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager: release lock."""
        self._lock.release()
        return False

    # === Cleanup ===

    def close(self):
        """Close shared memory handles."""
        import traceback
        try:
            if getattr(self, 'metadata_mmap', None):
                self.metadata_mmap.close()
            elif getattr(self, 'metadata_shm', None):
                self.metadata_shm.close()

            slot_meta_shm = getattr(self, 'slot_meta_shm', None)
            if slot_meta_shm:
                if self.create:
                    slot_meta_shm.close()
                elif getattr(slot_meta_shm, 'buf', None):
                    slot_meta_shm.buf.close()
        except Exception:
            print("[shared_metadata] close() failed:")
            traceback.print_exc()

    def unlink(self):
        """Delete shared memory (owner only)."""
        if not self.create:
            return

        import traceback
        try:
            if getattr(self, 'metadata_shm', None):
                self.metadata_shm.unlink()
            if getattr(self, 'slot_meta_shm', None):
                self.slot_meta_shm.unlink()
            if getattr(self, '_lock', None):
                self._lock.unlink()
        except Exception:
            print("[shared_metadata] unlink() failed:")
            traceback.print_exc()
