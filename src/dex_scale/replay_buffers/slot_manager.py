"""Process coordination around dex_rl's shared slot table.

Every decision about slots — which block a claim takes or recycles, what a
consume frees, whether a side is gated, which units compose a batch — is a
:class:`dex_rl.buffers.slot_table.SlotTable` call over columns that live in
this buffer's CPU shared memory. What SlotManager adds is what a table cannot
know: the metadata lock, the processes on either side (worker ids, the
heartbeat that reclaims a dead writer's slots), shard locality, and leases
that outlive a call because the reader is another process.
"""
import time

import numpy as np
import torch
from dex_rl.buffers.slot_table import Counters, ReplayRules, SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.replay_sampler import ReplaySampler

from dex_scale.utils.debug import is_debug_enabled

from .shared_metadata import STATUS_FILLING, SharedMetadata, StorageShutdown


def _debug_tag(slot_start: int, slot_count: int, slots_per_shard: int | None) -> str:
    """Format ``[a:b] shard=N`` for debug prints — surfaces which shard a
    slot range lands in (e.g. a stuck rollout shows as repeated activity
    on one shard)."""
    end = slot_start + slot_count
    if slots_per_shard:
        first = slot_start // slots_per_shard
        last = (end - 1) // slots_per_shard
        shard = f"shard={first}" if first == last else f"shards={first}-{last}"
        return f"[{slot_start}:{end}] {shard}"
    return f"[{slot_start}:{end}]"


def _as_numpy(slot_indices) -> np.ndarray:
    if isinstance(slot_indices, torch.Tensor):
        # ``.cpu()`` on a CUDA tensor synchronizes against the work that
        # produced it — callers do this outside the lock where they can.
        slot_indices = slot_indices.cpu().numpy()
    return np.asarray(slot_indices).astype(np.int64, copy=False)


class SharedCounters(Counters):
    """The table's counters over the global metadata block, so every
    attached process reads and bumps the same values."""

    def __init__(self, metadata: SharedMetadata) -> None:
        self._md = metadata

    def _get(self, name: str) -> int:
        return self._md.get_counter_named(name)

    def _set(self, name: str, value: int) -> None:
        self._md.set_counter_named(name, value)

    next_claim_seq = property(lambda self: self._get("next_claim_seq"),
                              lambda self, v: self._set("next_claim_seq", v))
    inserted = property(lambda self: self._get("inserted"), lambda self, v: self._set("inserted", v))
    trained = property(lambda self: self._get("trained"), lambda self, v: self._set("trained", v))
    discarded_unread = property(lambda self: self._get("discarded_unread"),
                                lambda self, v: self._set("discarded_unread", v))
    cursor = property(lambda self: self._get("cursor"), lambda self, v: self._set("cursor", v))


class SlotManager:
    """Slot lifecycle for the GPU buffer, decided by a :class:`SlotTable`
    bound over the shared-memory columns.

    Claims are aligned ranges: each writer's ``num_slots`` tiles the pool.
    Logical writers may claim one, two or four base blocks. Locality orders
    EMPTY ranges (local, then cross-shard touching local, then foreign);
    under ``claim_locality=require`` a colocated writer whose claim fits its
    shard takes local ranges only and waits while they are full. The shared
    table's retention rules decide recycling.
    """

    def __init__(
        self,
        metadata: SharedMetadata,
        stale_timeout: float = 60.0,
        num_shards: int = 1,
        slots_per_shard: int | None = None,
        replay_buffer=None,
        timesteps: int = 1,
    ):
        """
        Args:
            metadata: Buffer metadata (shared memory columns + lock).
            stale_timeout: Seconds without a heartbeat before a FILLING range
                is reclaimed from its writer.
            num_shards: Number of learner storage shards.
            slots_per_shard: Slots per shard (default ``max_num_slots // num_shards``).
            replay_buffer: BufferConfig (None = defaults: FreeAfterUse, no
                flow control, zero-copy reads). Its ``round_slots`` sizes flow
                control's tolerance; unset, one round is the whole buffer.
            timesteps: Horizon T — the slots↔transitions exchange rate.
        """
        from .config import BufferConfig
        self.metadata = metadata
        self.stale_timeout = stale_timeout
        self.num_shards = num_shards
        self.replay_buffer = replay_buffer or BufferConfig()
        self.slots_per_shard = (slots_per_shard if slots_per_shard is not None
                                else metadata.max_num_slots // num_shards)
        md = metadata
        self.table = SlotTable.over(
            columns={
                "status": md.slot_status, "claim_seq": md.slot_claim_seq,
                "version": md.slot_policy_version, "times_trained": md.slot_times_trained,
                "transitions_drawn": md.slot_transitions_drawn, "priority": md.slot_priority,
                "lease": md.slot_lease_count,
            },
            counters=SharedCounters(md), horizon=timesteps,
            replay_rules=self.replay_buffer.replay_rules(),
            round_slots=self.replay_buffer.round_slots or md.max_num_slots,
            learner_read=self.replay_buffer.learner_read)
        if md.publications is not None:
            self.table.index_publications(md.publications)
        self._locality_orders: dict[tuple[int, int | None, bool, int], np.ndarray] = {}
        self._locality_logged: set[int] = set()
        if self.replay_buffer.window_mode == "logical":
            if num_shards != 1:
                raise ValueError("window_mode=logical currently requires one learner shard")
            if metadata.window_mode != "logical":
                raise ValueError("window_mode=logical metadata must be enabled on create and attach")
            if md.logical_storage is None:
                raise ValueError("window_mode=logical requires shared logical storage")
            self.table.index_logical(md.logical_storage,
                min_complete_slots=self.replay_buffer.min_complete_slots or 1)

    @property
    def logical(self):
        return self.table.logical

    @property
    def replay_rules(self) -> ReplayRules:
        return self.table.replay_rules

    # ------------------------------------------------------------------
    # Write side
    # ------------------------------------------------------------------

    def _locality_order(self, num_slots: int, preferred_shard: int | None, *,
                        local_only: bool = False) -> np.ndarray:
        """Grid positions in preference order for a writer near
        ``preferred_shard``: pure-local first (no cross-PCIe per-step writes),
        then positions straddling into that shard, then the rest. ``None``
        = no preference (multi-pod layouts). ``local_only`` keeps the
        pure-local tier alone."""
        # The grid may hold shards that no owner has registered yet (elastic
        # growth) or that are draining before they leave; neither takes claims.
        # The epoch keys the cache so a membership change rebuilds the order.
        # Epoch 0 (no owner has ever registered: a slot table used without
        # SharedGPUStorage) treats the whole grid as present; every storage owner
        # registers before the allocation is published to writers.
        epoch = self.metadata.shard_epoch()
        key = (num_slots, preferred_shard, local_only, epoch)
        order = self._locality_orders.get(key)
        if order is None:
            self._locality_orders = {k: v for k, v in self._locality_orders.items() if k[3] == epoch}
            active = set(range(self.num_shards)) if epoch == 0 else set(self.metadata.active_shards())
            max_slots = self.metadata.max_num_slots
            if max_slots % num_slots:
                raise ValueError(
                    f"claim_slots num_slots={num_slots} does not tile max_num_slots="
                    f"{max_slots}. The grid-aligned allocator needs envs_per_rollout to "
                    f"divide the buffer size; check total_envs % envs_per_rollout == 0.")
            tiers: list[list[int]] = [[], [], []]
            for pos in range(0, max_slots, num_slots):
                first = pos // self.slots_per_shard
                last = (pos + num_slots - 1) // self.slots_per_shard
                if any(shard not in active for shard in range(first, last + 1)):
                    continue
                if preferred_shard is None:
                    tier = 2
                elif first == preferred_shard and last == preferred_shard:
                    tier = 0
                elif preferred_shard in (first, last):
                    tier = 1
                else:
                    tier = 2
                tiers[tier].append(pos // num_slots)
            if local_only:
                tiers = tiers[:1]
            order = np.array([pos for tier in tiers for pos in tier], dtype=np.int64)
            self._locality_orders[key] = order
        return order

    def _local_only(self, num_slots: int, preferred_shard: int | None) -> bool:
        """Whether a claim is held to the pure-local tier: ``claim_locality=require``,
        a colocated writer, and a claim that fits inside one shard. Spanning claims
        and writers with no colocated shard keep the full order (the P2P route)."""
        return (self.replay_buffer.claim_locality == "require" and preferred_shard is not None
                and num_slots <= self.slots_per_shard)

    def _try_claim(self, num_slots: int, preferred_shard: int | None,
                   worker_id: int) -> tuple[np.ndarray, int] | None:
        """One claim attempt under the lock; None when the pool cannot make room.
        The order restricts the EMPTY choice only; a recycling retention names
        its victim by age."""
        try:
            if self.logical is not None:
                order = None
            else:
                order = self._locality_order(num_slots, preferred_shard,
                                             local_only=self._local_only(num_slots, preferred_shard))
            return self.table.claim_block(num_slots, policy_version=0, worker_id=worker_id, order=order)
        except NotEnoughUnits:
            return None

    def _print_claim_locality(self, worker_id: int, num_slots: int, preferred_shard: int | None,
                              local_only: bool) -> None:
        mode = self.replay_buffer.claim_locality
        if local_only:
            where = f"waiting for local shard {preferred_shard} ({num_slots}-slot claims stay inside it)"
        elif preferred_shard is None:
            where = "no colocated shard, full locality order"
        elif mode == "require":
            where = f"{num_slots}-slot claims span shards, full locality order"
        else:
            where = f"local shard {preferred_shard} first, remote shards when it is full"
        print(f"[SlotManager] worker {worker_id} claim_locality={mode}: {where}", flush=True)

    def claim_slots(
        self,
        worker_id: int,
        num_slots: int,
        block: bool = True,
        timeout: float | None = None,
        preferred_shard: int | None = None,
    ) -> tuple[int, int]:
        """:meth:`claim_range` without the claim identity: ``(start, num_slots)``."""
        start, count, _, _ = self.claim_range(worker_id, num_slots, block, timeout, preferred_shard)
        return (start, count)

    def claim_range(
        self,
        worker_id: int,
        num_slots: int,
        block: bool = True,
        timeout: float | None = None,
        preferred_shard: int | None = None,
        on_wait=None,
    ) -> tuple[int, int, int, int]:
        """Claim a grid-aligned range of ``num_slots`` for ``worker_id``.

        ``on_wait()`` runs once per blocked iteration, outside the lock, and may
        return a new ``preferred_shard`` (the writer follows shard membership
        while it waits; a parked cohort cannot otherwise release a leaving shard).

        Returns ``(start, num_slots, sequence, generation)``; the last two are
        the claim identity the writer fences its payload writes, publication
        and abandon on. ``(0, 0, -1, -1)`` when ``block=False`` and nothing is
        claimable. Raises TimeoutError past ``timeout`` and RuntimeError on
        shutdown. A blocked trailing-mode writer refreshes its
        current-generation FILLING claims at half the stale-timeout cadence.
        """
        local_only = self.logical is None and self._local_only(num_slots, preferred_shard)
        if self.logical is None and worker_id not in self._locality_logged:
            self._locality_logged.add(worker_id)
            self._print_claim_locality(worker_id, num_slots, preferred_shard, local_only)
        start_time = time.time()
        last_log_time = start_time
        next_tail_touch = start_time
        while True:
            with self.metadata:
                claimed = self._try_claim(num_slots, preferred_shard, worker_id)
                if claimed is not None:
                    slots, sequence = claimed
                    now = time.time()
                    self.metadata.slot_worker_ids[slots] = worker_id
                    self.metadata.slot_last_updated[slots] = now
                    # Stamp the generation this fill belongs to. If clear()
                    # bumps the generation before the writer completes, mark_complete
                    # retires these slots instead of repopulating the reset pool.
                    generation = self.metadata.get_generation()
                    self.metadata.slot_claim_generation[slots] = generation
                    start_idx = int(slots[0])
                    if is_debug_enabled():
                        print(f"[SlotManager.claim_slots] worker={worker_id} "
                              f"{_debug_tag(start_idx, num_slots, self.slots_per_shard)} "
                              f"preferred={preferred_shard} wait_ms={(now - start_time) * 1000.0:.1f}",
                              flush=True)
                    return (start_idx, num_slots, int(sequence), int(generation))
                now = time.time()
                if self.replay_buffer.window_mode == "trailing" and now >= next_tail_touch:
                    # The rollout still owns older FILLING horizons while it
                    # waits for space to collect their successor rows. Refresh
                    # only this worker's live generation under the stale-sweep
                    # lock, without adding a scan to successful claims.
                    md = self.metadata
                    owned = ((md.slot_worker_ids == worker_id)
                             & (md.slot_status == STATUS_FILLING)
                             & (md.slot_claim_generation == md.get_generation()))
                    md.slot_last_updated[owned] = now
                    next_tail_touch = now + self.stale_timeout / 2.0
                if now - last_log_time >= 10.0:
                    where = (f" in local shard {preferred_shard}" if local_only
                             else f" (preferred shard {preferred_shard})" if preferred_shard is not None else "")
                    print(f"[SlotManager] Worker {worker_id} waiting for {num_slots} contiguous slots{where}: "
                          f"{self.metadata.get_empty_count()} EMPTY, "
                          f"{self.metadata.get_complete_count()} COMPLETE, "
                          f"{self.metadata.get_filling_count()} FILLING, "
                          f"elapsed {now - start_time:.1f}s")
                    last_log_time = now
                if not block:
                    return (0, 0, -1, -1)
            if self.metadata.is_shutdown_requested():
                raise StorageShutdown("Shutdown requested while waiting for slots")
            if on_wait is not None:
                preferred = on_wait()
                if preferred != preferred_shard:
                    preferred_shard = preferred
                    local_only = self.logical is None and self._local_only(num_slots, preferred_shard)
            if timeout is not None and (time.time() - start_time) > timeout:
                # A rollout side that times out here usually means the learner
                # stopped consuming (typically blocked at NCCL); dump this
                # process's stacks so the two sides can be diffed.
                from dex_scale.utils.hang_debug import dump_now
                dump_now(f"SlotManager timeout (worker {worker_id})")
                raise TimeoutError(
                    f"Timeout waiting for {num_slots} contiguous slots (worker {worker_id}, "
                    f"preferred shard {preferred_shard}) "
                    f"after {timeout:.1f}s\nStatus: {self.metadata.get_empty_count()} EMPTY, "
                    f"{self.metadata.get_filling_count()} FILLING, "
                    f"{self.metadata.get_complete_count()} COMPLETE")
            time.sleep(0.01)

    def touch_slots(self, start_idx: int, count: int):
        """Refresh the staleness clock on a FILLING range (writer heartbeat).

        Writers call this at ``stale_timeout / 2`` cadence, so "stale" means
        the writer stopped touching for a full ``stale_timeout``, not "the
        horizon was slow". Lock-free on purpose: a torn read against the
        detector at worst sees the older timestamp.
        """
        self.metadata.slot_last_updated[start_idx:start_idx + count] = time.time()

    def mark_complete(self, start_idx: int, count: int, policy_version: int = 0,
                      worker_id: int | None = None,
                      expected_claim: tuple[int, int] | None = None) -> bool:
        """FILLING → COMPLETE for a contiguous range, stamped with the policy
        version that produced it.

        Ownership guard: if ``worker_id`` is given and ANY slot in the range
        no longer belongs to it (stale-reclaim handed it to another writer),
        NOTHING flips and False is returned — a half-overwritten horizon must
        never become COMPLETE. The caller drops the horizon and re-claims.
        ``worker_id=None`` skips the check (single-writer test callers).
        ``expected_claim=(sequence, generation)`` also rejects a reused slot
        even if the worker ID matches, with validation and publication atomic.
        """
        slots = np.arange(start_idx, start_idx + count)
        with self.metadata:
            if expected_claim is not None:
                sequence, generation = expected_claim
                same_claim = ((self.metadata.slot_claim_seq[slots] == sequence)
                              & (self.metadata.slot_claim_generation[slots] == generation)
                              & (self.metadata.slot_status[slots] == STATUS_FILLING))
                if not same_claim.all():
                    return False
            if worker_id is not None:
                owned = ((self.metadata.slot_worker_ids[slots] == worker_id)
                         & (self.metadata.slot_status[slots] == STATUS_FILLING))
                if not owned.all():
                    print(f"[SlotManager] ⚠️  mark_complete REFUSED for worker {worker_id}: "
                          f"{int(count - owned.sum())}/{count} slots in "
                          f"{_debug_tag(start_idx, count, self.slots_per_shard)} "
                          f"were stale-reclaimed and re-claimed by another writer. Horizon dropped "
                          f"to protect the learner from a half-overwritten batch.", flush=True)
                    return False
            # Retire a pre-reset fill: clear() bumped the generation after these
            # slots were claimed, so completing them would repopulate the pool
            # with old data. One claim block shares one generation, so the
            # range is uniform — a mixed range is table corruption (fail loud).
            # A stale range is retired WHOLE (never a subset, which would strand
            # the rest FILLING forever); the writer drops the horizon and
            # re-claims at the current generation. If commit_scalar_aggregates
            # already ran for this horizon, its aggregates were committed before
            # this False — the caller must gate that commit on the result to
            # avoid a one-horizon metric skew after a reset.
            gen = self.metadata.get_generation()
            gens = self.metadata.slot_claim_generation[slots]
            if (gens != gens[0]).any():
                raise RuntimeError(
                    f"mark_complete on a range with mixed claim generations "
                    f"{np.unique(gens).tolist()} [{start_idx}:{start_idx + count}) — a claim "
                    f"block must share one generation; the slot table is corrupt.")
            if gens[0] < gen:
                worker = worker_id if worker_id is not None else int(self.metadata.slot_worker_ids[slots][0])
                self.table.abandon(slots)
                self.metadata.slot_worker_ids[slots] = -1
                print(f"[SlotManager] mark_complete retired {count}/{count} slots "
                      f"{_debug_tag(start_idx, count, self.slots_per_shard)} from worker {worker}: claimed at an older "
                      f"generation ({int(gens[0])} < {gen}), pre-reset horizon discarded.", flush=True)
                return False
            self.table.complete(slots, policy_version=policy_version)
        return True

    def abandon_slots(self, start_idx: int, count: int, *,
                      expected_claim: tuple[int, int] | None = None,
                      worker_id: int | None = None) -> int:
        """FILLING → EMPTY for the slots of a range still FILLING: a writer
        shutting down mid-horizon returns them at once instead of waiting for
        the stale detector. ``expected_claim`` and ``worker_id`` restrict cleanup
        to that exact claim, including an old generation surviving a clear.
        Returns how many were abandoned."""
        with self.metadata:
            slots = np.arange(start_idx, start_idx + count)
            owned = self.metadata.slot_status[slots] == STATUS_FILLING
            if expected_claim is not None:
                sequence, generation = expected_claim
                owned &= ((self.metadata.slot_claim_seq[slots] == sequence)
                          & (self.metadata.slot_claim_generation[slots] == generation))
            if worker_id is not None:
                owned &= self.metadata.slot_worker_ids[slots] == worker_id
            filling = slots[owned]
            if filling.size:
                self.table.abandon(filling)
                self.metadata.slot_worker_ids[filling] = -1
                if is_debug_enabled():
                    print(f"[SlotManager.abandon_slots] "
                          f"{_debug_tag(start_idx, count, self.slots_per_shard)} "
                          f"abandoned={filling.size}/{count}", flush=True)
            return int(filling.size)

    def detect_and_clear_stale(self):
        """Reclaim FILLING slots whose writer stopped heartbeating for
        ``stale_timeout``. A late writer's subsequent mark_complete is refused
        after ownership changes, and its next payload write is dropped by its
        own claim probe (``SharedGPUStorage._claim_still_held``)."""
        now = time.time()
        with self.metadata:
            filling = self.metadata.slot_status == STATUS_FILLING
            stale = np.flatnonzero(filling & (now - self.metadata.slot_last_updated > self.stale_timeout))
            if stale.size:
                workers = np.unique(self.metadata.slot_worker_ids[stale])
                per_shard = np.bincount(stale // self.slots_per_shard, minlength=self.num_shards).tolist()
                oldest_age = now - float(self.metadata.slot_last_updated[stale].min())
                print(f"[SlotManager] ⚠️  Detected {stale.size} stale slots from workers "
                      f"{workers[workers != -1].tolist()} per_shard={per_shard} "
                      f"oldest_age={oldest_age:.1f}s (stale_timeout={self.stale_timeout}s)")
                self.table.abandon(stale)
                self.metadata.slot_worker_ids[stale] = -1

    def clear(self) -> int:
        """Reset the resident pool and advance its claim generation.

        COMPLETE and EMPTY slots are reset to EMPTY with every column returned to
        its default and the slot-table counters zeroed; FILLING slots are LEFT
        ALONE (they belong to a writer mid-fill) and are retired at their next
        ``mark_complete`` via the generation bump. Does not touch GPU tensor
        storage or the SHM allocation (O(slots), no realloc). Returns the new
        generation. This resets an existing allocation; learner restart creates
        a new allocation with its own counters and publication cursor.

        Refuses if any non-FILLING slot is still leased: a leased COMPLETE slot
        is under an in-flight read, and resetting it out from under the reader
        is a torn read. Callers must finish those reads before reset; a remaining
        lease is a precondition violation. ``next_claim_seq`` is zeroed even
        though surviving FILLING slots keep larger claim_seqs; that is harmless
        (those slots are retired at mark_complete and never become COMPLETE), so
        do not "fix" it by preserving the max."""
        with self.metadata:
            retired = self.table.reset()
            self.metadata.slot_worker_ids[retired] = -1
            self.metadata.slot_last_updated[retired] = 0
            self.metadata.slot_claim_generation[retired] = -1
            return self.metadata.bump_generation()

    # ------------------------------------------------------------------
    # Read side
    # ------------------------------------------------------------------

    def complete_counts_by_shard(self) -> list[int]:
        """COMPLETE slots per learner shard. Multi-rank learners train in
        lockstep; a rank uses these to avoid entering DDP while a peer's
        shard is still waiting for rollout data."""
        return [self.table.count(Status.COMPLETE, within=slice(i * self.slots_per_shard,
                                                              (i + 1) * self.slots_per_shard))
                for i in range(self.num_shards)]

    def select_batch(self, shard_lo: int, shard_hi: int, run: int, block: int,
                     strategy: ReplaySampler | None, rng: np.random.Generator) -> np.ndarray | None:
        """Select and lease a whole-horizon batch atomically with writer claims."""
        with self.metadata:
            try:
                indices = self.table.select_blocks(
                    run, block, strategy, rng, within=slice(shard_lo, shard_hi))
            except NotEnoughUnits:
                return None
            # The selected set is the sampler's; physical ordering enables
            # a zero-copy slice whenever those slots form a contiguous range.
            indices.sort()
            self.table.acquire(indices)
            return indices

    def consume_batch(self, slot_indices):
        """Post-train bookkeeping for a leased whole-horizon batch: one full
        pass accounted, leases released, then retention decides what frees
        (free_after_use = everything; keep_until_stale also sweeps stale
        unleased slots; recycle_oldest frees nothing)."""
        indices = _as_numpy(slot_indices)
        with self.metadata:
            freed = self.table.consume(indices)
            if freed.size:
                self.metadata.slot_worker_ids[freed] = -1

    def release_slots(self, slot_indices):
        """COMPLETE → EMPTY outside any read (a leased slot is someone's read
        and raises). A learner that read a batch hands it back through
        :meth:`consume_batch` instead."""
        indices = _as_numpy(slot_indices)
        with self.metadata:
            self.table.free(indices)
            self.metadata.slot_worker_ids[indices] = -1

    def draw_windows(self, shard_lo: int, shard_hi: int, num_anchors: int, window: int,
                     strategy: ReplaySampler | None, rng: np.random.Generator) -> np.ndarray | None:
        """Select anchors and lease their unique source slots under the allocator lock."""
        with self.metadata:
            try:
                anchors = self.table.select_windows(
                    num_anchors, window, strategy, rng, within=slice(shard_lo, shard_hi))
            except NotEnoughUnits:
                return None
            self.table.acquire(np.unique(anchors))
            return anchors

    def account_window_draw(self, anchors: np.ndarray, window: int):
        """The draw's copy is done: ``window`` transitions per anchor hit go
        on the books and the leases end — one lock cycle."""
        with self.metadata:
            self.table.account_draw(anchors, window)
            self.table.release(np.unique(anchors))

    def draw_logical_windows(self, count, span, stride, strategy, rng):
        with self.metadata:
            return self.logical.draw(count, span, stride, strategy, rng)

    def account_logical_draw(self, plan):
        with self.metadata:
            self.logical.account(plan)

    def release_logical_draw(self, plan):
        with self.metadata:
            self.logical.release(plan)
