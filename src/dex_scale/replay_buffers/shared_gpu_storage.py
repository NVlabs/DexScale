"""Shared GPU payload allocation, writer IPC attachments and device copies."""

import json
import time
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from dex_scale.utils import live_owners

from .config import SharedStorageConfig
from .p2p_copy_process import P2PCopyProcess
from .shared_metadata import STATUS_COMPLETE, STATUS_FILLING, SharedMetadata
from .slot_manager import SlotManager
from .tensor_store import TensorStore


#: Bound on landing a live P2P child's accepted copies before a range is abandoned.
_ABANDON_FLUSH_TIMEOUT_S = 5.0

class SharedGPUStorage:
    """GPU payloads and independent IPC attachments for rollout writers.

    Owners allocate the declared shapes before readers or writers attach.
    SlotManager serializes writer claims; SharedSlotBuffer owns learner reads.
    """

    def __init__(
        self,
        config: SharedStorageConfig,
        role: Literal["owner", "writer", "reader"] = "owner",
        verbose: bool = True,
        *,
        p2p_context: BaseContext | None = None,
        local_owner: "SharedGPUStorage | None" = None,
    ):
        """Allocate owner storage or attach to its published CUDA IPC handles.

        role: "owner" creates tensors and runs the protocol; "writer"/"reader"
        attach via IPC and bump the writer/reader counter (writer also has P2P).
        p2p_context: Optional spawn/forkserver context for writer copy helpers;
            process policy is kept separate from the published storage config.
        """
        if role not in ("owner", "writer", "reader"):
            raise ValueError(
                f"SharedGPUStorage role must be one of (owner, writer, reader), "
                f"got {role!r}"
            )
        if role == "owner" and (config.input_shape is None or config.output_shape is None):
            raise ValueError("shared storage requires discovered observation and action dimensions")
        if local_owner is not None and (role != "writer" or local_owner.role != "owner"
                                        or local_owner.config != config or config.num_shards != 1):
            raise ValueError("A local writer must borrow its single-shard owner's exact configuration")

        self.config = config
        self.verbose = verbose
        self.role = role
        self.p2p_context = p2p_context
        self.device = torch.device(config.device)
        if config.replay_buffer.window_mode == "logical" and config.num_shards != 1:
            raise ValueError("window_mode=logical currently requires one learner shard")

        self.num_shards = config.num_shards
        self.shard_index = config.shard_index
        self.total_slots = config.max_num_slots  # global count across all shards
        self.slots_per_shard = config.max_num_slots // config.num_shards
        # Owners fill their own slot; writers fill the full list after IPC attach.
        self.shard_devices: list = [None] * config.num_shards

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        # Per-shard IPC-handles file name so multiple owners sharing buffer_name
        # don't race on one file; single-shard keeps the legacy name.
        self._shard_buffer_name = self._shard_name(config.shard_index)

        # Metadata uses config.buffer_name so all shards share one coordination
        # surface. One owner creates it (shard 0 of a fixed cohort, or the
        # explicit allocation creator of an elastic job); other owners attach
        # with retry to cover the window before it exists.
        _metadata_create = (role == "owner") and (
            config.creates_allocation if config.creates_allocation is not None else config.shard_index == 0)
        self._retired = False
        self._shard_epoch = -1
        self._shard_stores: list = [None] * config.num_shards
        self._borrowed_local = local_owner is not None
        self.before_detach = None  # rollout hook: move its policy attachment before a shard unmaps
        if role == "owner":
            # A second owner under a live name would unlink what the rollouts map.
            live_owners.refuse_if_live(self._live_owner_key(config))
        if role == "owner" and not _metadata_create:
            import time as _time
            for _attempt in range(600):  # up to 60 s: peers of a cohort start concurrently
                try:
                    self.metadata = SharedMetadata(
                        buffer_name=config.buffer_name,
                        max_num_slots=config.max_num_slots,
                        create=False,
                        window_mode=config.replay_buffer.window_mode,
                        logical_block_slots=config.logical_block_slots,
                        track_publications=config.replay_buffer.min_complete_slots is not None,
                        lock_timeout_s=config.metadata_lock_timeout_s,
                    )
                    break
                except Exception:
                    if _attempt == 599:
                        raise
                    _time.sleep(0.1)
        else:
            self.metadata = SharedMetadata(
                buffer_name=config.buffer_name,
                max_num_slots=config.max_num_slots,
                create=_metadata_create,
                window_mode=config.replay_buffer.window_mode,
                logical_block_slots=config.logical_block_slots,
                track_publications=config.replay_buffer.min_complete_slots is not None,
                lock_timeout_s=config.metadata_lock_timeout_s,
            )

        # Per-shard name (no inter-rank file race); each TensorStore holds
        # only slots_per_shard, not total max_num_slots.
        self.tensor_store = TensorStore(
            trailing_steps=config.trailing_steps,
            buffer_name=self._shard_buffer_name,
            timesteps=config.timesteps,
            num_slots=self.slots_per_shard,
            device=config.device,
            create=(role == "owner")
        )

        self.slot_manager = SlotManager(
            metadata=self.metadata,
            stale_timeout=config.stale_timeout,
            num_shards=config.num_shards,
            slots_per_shard=self.slots_per_shard,
            replay_buffer=config.replay_buffer,
            timesteps=config.timesteps,
        )
        # Observation metadata is configured after the storage schema is allocated.
        self.obs_shape_metadata = None
        self.is_dict_obs = False

        # Per-shard tensor dicts, one grid position each (None = no owner registered).
        self.shard_tensors: list = [None] * config.num_shards
        self._client_connected = False

        if self.role == "owner":
            self.tensor_store.create_core_tensors(
                obs_shape=config.input_shape,
                action_shape=config.output_shape,
                obs_dtype=config.input_dtype,
                action_dtype=config.output_dtype
            )
            self.tensor_store.create_extra_tensors(config.extra_tensors)
            self.tensor_store.enable_cuda_ipc()
            self.shard_devices[config.shard_index] = str(self.tensor_store.device)
            self._save_config()
            # Handles and config are readable: the shard now exists for writers.
            with self.metadata:
                self.metadata.register_shard(config.shard_index, torch.device(self.tensor_store.device).index)
        else:
            # writer/reader: attach to existing IPC handles. A writer maps every
            # PRESENT shard (one dict per grid position, None where no owner
            # has registered) and refreshes that set when the epoch changes.
            self.shard_tensors: list = [None] * self.num_shards
            if local_owner is not None:
                self.tensor_store.attach_local(local_owner.tensor_store)
                self.shard_tensors[self.shard_index] = self.tensor_store.get_all_tensors()
                self.shard_devices[self.shard_index] = str(self.tensor_store.device)
            elif self.role == "writer":
                with self.metadata:
                    self._refresh_shards_locked()
            else:
                self.tensor_store.attach_via_ipc()
                self.shard_tensors[self.shard_index] = self.tensor_store.get_all_tensors()
                self.shard_devices[self.shard_index] = str(self.tensor_store.device)

            with self.metadata:
                if self.role == "writer":
                    self.metadata.increment_writer_connections()
                else:  # reader
                    self.metadata.increment_reader_connections()
                self._client_connected = True

        # P2P copy processes keyed by shard, lazily spawned on first write to a
        # shard. P2P works around an Isaac Sim CUDA-context contention bug and
        # provides the cross-process stream sync (buffer_stream.synchronize() at
        # flush) the direct path can't. Lazy spawn avoids N² idle CUDA contexts:
        # each rollout typically writes to exactly one shard.
        self.p2p_processes: dict[int, P2PCopyProcess] = {}
        self._p2p_last_use: dict[int, float] = {}
        self._logged_local_direct = False
        self._logged_aggregate_shard: int | None = None

        # The latest claim determines this writer's scalar-aggregate shard.
        self.writer_slot_start: int | None = None
        self.writer_worker_id: int | None = None
        # (sequence, generation) of the current claim: every payload write,
        # publication and abandon of that range is fenced on it.
        self.writer_claim: tuple[int, int] | None = None
        self._claim_lost_logged = False
        self._last_slot_touch = 0.0
        self._closed = False
        if role == "owner":
            live_owners.register(self._live_owner_key(config), "SharedGPUStorage")


        # Note: no eager P2P spawn here. P2P processes are spawned lazily by
        # ``_get_or_create_p2p(shard_idx)`` on first write to each shard.

    @property
    def _p2p_enabled(self) -> bool:
        """True iff this writer should route writes through P2P.

        ``p2p_processes`` may be empty before the first write even when P2P
        is enabled (lazy spawn), so we can't gate on that dict directly.
        """
        return (
            self.role == "writer"
            and self.config.use_separate_process
        )

    def _writer_identity(self, shards: list[int]) -> str:
        """``writer=<id> src=<device> -> shard <k> (<device>)``: who copies, from where, to where."""
        targets = ", ".join(f"shard {shard} ({self.shard_devices[shard]})" for shard in shards)
        return f"writer={self.writer_worker_id} src={self.device} -> {targets}"

    def _route_via_p2p(self, slot_start: int, slot_count: int) -> bool:
        """True iff this write touches a shard on ANOTHER device.

        The P2P copy process (and its per-tensor clone + IPC-share + queue
        hop) exists to solve the cross-device async-lifetime hazard: a peer
        copy's source isn't kept alive by PyTorch's stream-tracked
        allocator, so the caller's slice could be reclaimed mid-copy.
        Same-device writes don't have that hazard — the direct copy path is
        stream-safe and avoids ~20 clones + shares + a queue submit per
        step, which measurably drags rollout fill rate in collocated
        topologies. Mixed local/foreign writes (rare cross-shard claims)
        conservatively keep the full P2P route.
        """
        if not self._p2p_enabled:
            return False
        segments = self._shard_segments(slot_start, slot_count)
        for shard_idx, _, _ in segments:
            shard_dev = self._get_shard_core_tensor(shard_idx, 'observations').device
            if shard_dev != self.device:
                return True
        if not self._logged_local_direct:
            self._logged_local_direct = True
            identity = self._writer_identity([shard_idx for shard_idx, _, _ in segments])
            print(f"[SharedGPUStorage] [{identity}] P2P enabled but write targets are on "
                  f"this device ({self.device}) — using the direct copy path")
        return False

    # ========================================================================
    # SHARD MEMBERSHIP
    # ========================================================================

    def _shard_name(self, shard_idx: int) -> str:
        return self.config.buffer_name if self.num_shards == 1 else f"{self.config.buffer_name}_shard{shard_idx}"

    def _refresh_shards_locked(self) -> tuple[list[int], list[int]]:
        """Writer: map newly registered shards, drop deregistered ones (hold the lock).

        Returns ``(joined, left)`` shard indices. A draining shard stays mapped:
        this writer may still be filling a claim inside it; it only stops being
        a claim target (``SlotManager._locality_order``) and a preferred shard.
        """
        md = self.metadata
        present = set(md.present_shards())
        mapped = {s for s, tensors in enumerate(self.shard_tensors) if tensors is not None}
        joined, left = sorted(present - mapped), sorted(mapped - present)
        for s in left:
            p2p = self.p2p_processes.pop(s, None)
            if p2p is not None:
                p2p.stop()
            self.shard_tensors[s].clear()
            self.shard_tensors[s] = None
            self.shard_devices[s] = None
            store = self._shard_stores[s]
            self._shard_stores[s] = None
            if store is not None:
                store.close()
            md.change_shard_attachments(s, -1)
        for s in joined:
            store = TensorStore(
                buffer_name=self._shard_name(s), timesteps=self.config.timesteps,
                num_slots=self.slots_per_shard, device=self.config.device, create=False)
            store.attach_via_ipc()  # sets store.device to the owner's device
            self._shard_stores[s] = store
            self.shard_tensors[s] = store.get_all_tensors()
            self.shard_devices[s] = str(store.device)
            md.change_shard_attachments(s, +1)
        self._draining = md.shard_draining_mask()
        self._shard_epoch = md.shard_epoch()
        return joined, left

    def refresh_membership(self, before_detach=None) -> tuple[list[int], list[int]]:
        """Writer: follow learner joins/leaves. One lock-free int read when nothing changed.

        ``before_detach(left)`` runs outside the lock before the departing shards'
        tensors are dropped, so a rollout can move its policy attachment first.
        """
        if getattr(self, "role", None) != "writer":
            return [], []
        epoch = self.metadata.shard_epoch()
        # Epoch 0: no owner has registered (a slot table used without owners); nothing to map.
        if epoch == 0 or epoch == getattr(self, "_shard_epoch", -1):
            return [], []
        if before_detach is None:
            before_detach = getattr(self, "before_detach", None)
        # Policy reattachment can block; do it outside the allocator lock. Recheck
        # the epoch before detaching so a second departure cannot bypass the callback.
        while True:
            with self.metadata:
                epoch = self.metadata.shard_epoch()
                present = set(self.metadata.present_shards())
                left = [s for s, t in enumerate(self.shard_tensors) if t is not None and s not in present]
            if left and before_detach is not None:
                before_detach(left)
            with self.metadata:
                if self.metadata.shard_epoch() == epoch:
                    return self._refresh_shards_locked()

    def _stop_idle_p2p(self) -> None:
        """Once per claim: retire copy processes this writer has not used for ``p2p_idle_s``.

        A writer spills into foreign shards only while its own shard is full or
        absent (before a learner joins its GPU); afterwards those processes sit
        idle holding CUDA contexts. Lazy respawn covers a later spill.
        """
        idle_s = getattr(self.config, "p2p_idle_s", 0.0)
        if not idle_s or not self.p2p_processes:
            return
        now = time.monotonic()
        for shard_idx in [s for s, last in self._p2p_last_use.items()
                          if s in self.p2p_processes and now - last > idle_s]:
            p2p = self.p2p_processes[shard_idx]
            # Keep ownership on failure: pending GPU reads still belong to this child.
            p2p.flush(timeout=_ABANDON_FLUSH_TIMEOUT_S)
            p2p.stop()
            del self.p2p_processes[shard_idx]
            self._p2p_last_use.pop(shard_idx, None)

    def _refresh_while_waiting(self):
        """Blocked-claim hook: follow joins/leaves and re-aim at the colocated shard."""
        self.refresh_membership()
        return self._compute_preferred_shard()

    def active_shard_devices(self) -> dict[int, str]:
        """Present, non-draining shards and their storage devices, from this writer's view."""
        draining = getattr(self, "_draining", 0)
        return {s: dev for s, dev in enumerate(self.shard_devices)
                if dev is not None and not draining >> s & 1}

    def retire_shard(self, timeout: float = 60.0) -> bool:
        """Owner: leave the allocation while other shards keep serving (elastic shrink).

        Draining stops new claims here; writers finish or abandon their current
        claims (stale ones are swept), the shard's resident data is freed, the
        shard is deregistered and writers detach at their next refresh. Returns
        True when the last writer mapping is gone; the allocation's metadata
        survives unless this was the last present shard. Not a shutdown: no
        global shutdown request, no session invalidation.
        """
        assert self.role == "owner", "retire_shard is owner-only"
        lo, hi = self.shard_index * self.slots_per_shard, (self.shard_index + 1) * self.slots_per_shard
        with self.metadata:
            self.metadata.set_shard_draining(self.shard_index)
        deadline = time.monotonic() + timeout
        while True:
            self.slot_manager.detect_and_clear_stale()
            with self.metadata:
                status = self.metadata.slot_status[lo:hi]
                if not (status == STATUS_FILLING).any():
                    complete = np.flatnonzero(status == STATUS_COMPLETE) + lo
                    if complete.size:
                        self.slot_manager.table.free(complete)
                        self.metadata.slot_worker_ids[complete] = -1
                    self._last_present = self.metadata.deregister_shard(self.shard_index) == 0
                    break
            if time.monotonic() >= deadline:
                print(f"[SharedGPUStorage] shard {self.shard_index}: writers still filling after {timeout:.0f}s")
                return False
            time.sleep(0.05)
        self._retired = True
        while self.metadata.shard_attachments(self.shard_index) > 0:
            if time.monotonic() >= deadline:
                print(f"[SharedGPUStorage] shard {self.shard_index}: "
                      f"{self.metadata.shard_attachments(self.shard_index)} writer(s) still mapped after {timeout:.0f}s")
                return False
            time.sleep(0.05)
        return True

    def _get_or_create_p2p(self, shard_idx: int) -> "P2PCopyProcess":
        """Return this writer's P2P for ``shard_idx``, spawning it on first call.

        Lazy spawn keeps the multi-shard case proportional to actually-touched
        shards — typical colocated configs only ever write to one shard per
        rollout (``_shard_segments`` returns a single tuple), so each rollout
        gets exactly one P2P. Avoids the N² idle-context blowup of eager spawn.

        Returns the spawned process. Re-entrant: subsequent calls return the
        cached entry.
        """
        p2p = self.p2p_processes.get(shard_idx)
        self._p2p_last_use[shard_idx] = time.monotonic()
        if p2p is not None:
            return p2p

        # Buffer name differs (per-shard files for multi-shard), but the
        # P2P device is always the storage's device — i.e.
        # ``shard_devices[shard_idx]``, populated by ``attach_via_ipc`` from
        # the owner's handles file. Pre-fix, the single-shard branch used
        # ``self.device`` (= writer's device after the writer-device fix),
        # which breaks disjoint layouts (e.g. learner cuda:1, rollout
        # cuda:0): the P2P process spawned on cuda:0 then tried to attach
        # to cuda:1 storage via IPC and torch refused the
        # cross-device storage rebind.
        buffer_name = self._shard_name(shard_idx)
        device = (self.shard_devices[shard_idx]
                  if self.shard_devices[shard_idx] is not None
                  else self.config.device)
        identity = self._writer_identity([shard_idx])

        if self.verbose:
            print(f"\n[{identity}] 🔄 Initializing P2P copy process for shard {shard_idx} "
                  f"(buffer={buffer_name}, device={device})...")
        p2p = P2PCopyProcess(
            buffer_device=device,
            buffer_name=buffer_name,
            identity=identity,
            mp_context=self.p2p_context,
            queue_size=self.config.p2p_queue_size,
            backpressure=self.config.p2p_backpressure,
            backpressure_timeout=self.config.p2p_backpressure_timeout,
        )
        p2p.start()
        self.p2p_processes[shard_idx] = p2p
        if self.verbose:
            print(f"  [{identity}] ✓ P2P copy process initialized for shard {shard_idx}")
        return p2p

    # ========================================================================
    # SHARD ROUTING
    # ========================================================================

    def _resolve(self, global_slots):
        """Translate global slot indices to (shard_idx, local_slot) pairs.

        Vectorized — accepts a scalar (int) or a :class:`torch.Tensor` of
        shape ``[N]``.  Returns a tuple of ``(shard_idx, local_slot)`` of
        the same shape as the input. Owners only ever see their own
        ``shard_index``; writers dispatch across all shards.

        Args:
            global_slots: A non-negative ``int`` or an integer
                :class:`torch.Tensor` of global (logical) slot indices in
                ``[0, total_slots)``.

        Returns:
            ``(shard_idx, local_slot)`` — same type/shape as *global_slots*.
        """
        if isinstance(global_slots, int):
            shard_idx = global_slots // self.slots_per_shard
            local_slot = global_slots - shard_idx * self.slots_per_shard
            return shard_idx, local_slot
        # Tensor path (vectorized)
        shard_idx = global_slots // self.slots_per_shard
        local_slot = global_slots - shard_idx * self.slots_per_shard
        return shard_idx, local_slot

    def _segment_with_src(self, slot_start: int, slot_count: int):
        """Like ``_shard_segments`` but also yields the source-tensor slice.

        Yields ``(shard_idx, local_start, local_count, src_slice)`` so writer
        call sites can slice the source tensor and dispatch the segment in
        one step.

        """
        src_offset = 0
        for shard_idx, local_start, local_count in self._shard_segments(slot_start, slot_count):
            src_slice = slice(src_offset, src_offset + local_count)
            yield shard_idx, local_start, local_count, src_slice
            src_offset += local_count

    def _shard_segments(self, slot_start: int, slot_count: int):
        """Split a [slot_start, slot_start+slot_count) range into per-shard segments.

        Returns a list of (shard_idx, local_slot_start, local_slot_count) tuples.
        For single-shard or ranges fully inside one shard, returns one tuple.
        For cross-shard ranges, returns one tuple per touched shard in order.
        """
        if self.num_shards == 1:
            return [(0, slot_start, slot_count)]

        end = slot_start + slot_count
        s_first = slot_start // self.slots_per_shard
        s_last = (end - 1) // self.slots_per_shard

        if s_first == s_last:
            local_start = slot_start - s_first * self.slots_per_shard
            return [(s_first, local_start, slot_count)]

        # Cross-shard split (rare path)
        segments = []
        for s in range(s_first, s_last + 1):
            shard_lo = s * self.slots_per_shard
            shard_hi = shard_lo + self.slots_per_shard
            seg_start = max(slot_start, shard_lo)
            seg_end = min(end, shard_hi)
            local_start = seg_start - shard_lo
            local_count = seg_end - seg_start
            segments.append((s, local_start, local_count))
        return segments

    def _get_shard_core_tensor(self, shard_idx: int, name: str) -> torch.Tensor:
        """Per-shard core-tensor lookup that works for both owner and multi-shard writer."""
        if self.role == "owner":
            assert shard_idx == self.shard_index, (
                f"Owner of shard {self.shard_index} cannot access shard {shard_idx}"
            )
            return self.tensor_store.get_core_tensor(name)
        # Writer / reader: shard_tensors populated by multi-shard attach
        return self.shard_tensors[shard_idx][name]

    def _get_shard_extra_tensor(self, shard_idx: int, name: str) -> torch.Tensor:
        """Per-shard extra-tensor lookup that works for both owner and multi-shard writer."""
        if self.role == "owner":
            assert shard_idx == self.shard_index, (
                f"Owner of shard {self.shard_index} cannot access shard {shard_idx}"
            )
            return self.tensor_store.get_extra_tensor(name)
        # Writer / reader: shard_tensors populated by multi-shard attach
        return self.shard_tensors[shard_idx][name]

    def extra_tensor_names(self) -> list[str]:
        """Return extra tensor names regardless of role / shard mode."""
        if self.role == "owner":
            return self.tensor_store.get_extra_tensor_names()
        # Writer/reader: names are identical across shards; read any mapped one.
        tensors = next(t for t in self.shard_tensors if t is not None)
        return [k for k in tensors
                if k not in ('observations', 'actions', 'rewards', 'dones',
                             'last_obs', 'last_dones')]

    def attach_info_tensors(self, specs: dict) -> None:
        """Attach acknowledged scalar fields once, between collector horizons."""
        if self.role != "writer":
            raise RuntimeError("Info attachment is a writer operation")
        names = {f"info_{name}" for name, spec in specs.items() if spec.get("is_scalar_aggregate")}
        self.refresh_membership()
        # This writer's existing attachment counts keep mapped owners alive.
        # Only its collection thread changes these local mappings; waiting for
        # IPC exports must not block other writers under the allocator lock.
        for shard, tensors in enumerate(self.shard_tensors):
            if tensors is not None:
                store = self._shard_stores[shard]
                if store is None:
                    raise RuntimeError("Dynamic Info attachment requires an IPC writer")
                tensors.update(store.attach_info_tensors(names))

    def dict_obs_keys(self) -> set:
        """Obs keys with allocated storage: primary + every obs_<key> extra.

        The env/rollout-policy obs dict may carry more keys than the buffer
        declared (e.g. DAgger teacher-only obs); writers must restrict to this
        set — anything else has no tensor behind it.
        """
        if not self.is_dict_obs:
            return set()
        keys = {name[len('obs_'):] for name in self.extra_tensor_names()
                if name.startswith('obs_')}
        keys.add(self.primary_obs_key)
        return keys

    def write_range(
        self,
        name: str,
        start: int,
        end: int,
        t: int,
        values: torch.Tensor,
    ):
        """Write ``values`` (shape ``[end-start, ...]``) to slots ``[start, end)`` at timestep ``t``.

        Splits across shard boundaries when needed.  The fast path (single shard)
        performs exactly one vectorized GPU write.  The cross-shard path performs
        at most ``num_shards`` vectorized GPU writes — one per shard touched.

        Pre-condition: ``role`` must be ``"writer"`` (asserted).

        Args:
            name:   Tensor name (must exist in ``shard_tensors[s]``).
            start:  Global start slot (inclusive).
            end:    Global end slot (exclusive).
            t:      Timestep index.
            values: Tensor of shape ``[end - start, ...]`` on any device.
        """
        assert self.role == "writer", \
            f"write_range is writer-only; got role={self.role!r}"

        if self.num_shards == 1:
            # Fast path: single shard — no shard-boundary math needed.
            local_start = start - self.shard_index * self.slots_per_shard
            n = end - start
            self.shard_tensors[0][name][t, local_start:local_start + n] = values
            return

        s_start = start // self.slots_per_shard
        s_end = (end - 1) // self.slots_per_shard

        if s_start == s_end:
            # Entire range is within one shard — single vectorized op.
            local_start = start - s_start * self.slots_per_shard
            n = end - start
            self.shard_tensors[s_start][name][t, local_start:local_start + n] = values
            return

        # Cross-shard split: iterate over the touched shards (at most num_shards).
        offset = 0
        for s in range(s_start, s_end + 1):
            shard_start = max(start, s * self.slots_per_shard)
            shard_end = min(end, (s + 1) * self.slots_per_shard)
            n = shard_end - shard_start
            local_start = shard_start - s * self.slots_per_shard
            self.shard_tensors[s][name][t, local_start:local_start + n] = values[offset:offset + n]
            offset += n

    def write_scatter(
        self,
        name: str,
        global_slots: torch.Tensor,
        t: int,
        values: torch.Tensor,
    ):
        """Scatter-write: slots may be non-contiguous, possibly across shards.

        Args:
            name:         Tensor name.
            global_slots: Integer tensor of global slot indices, shape ``[N]``.
            t:            Timestep index.
            values:       Tensor of shape ``[N, ...]``.
        """
        assert self.role == "writer", \
            f"write_scatter is writer-only; got role={self.role!r}"

        if self.num_shards == 1:
            # Fast path: single shard.
            local_slots = global_slots - self.shard_index * self.slots_per_shard
            self.shard_tensors[self.shard_index][name][t, local_slots] = values
            return

        shard_idx, local_slots = self._resolve(global_slots)
        for s in range(self.num_shards):
            mask = shard_idx == s
            if not mask.any():
                continue
            self.shard_tensors[s][name][t, local_slots[mask]] = values[mask]

    # ========================================================================
    # DATA WRITING API
    # ========================================================================

    def claim_slots(
        self,
        worker_id: int,
        num_slots: int,
        block: bool = True,
        timeout: float = None,
    ) -> tuple[int, int]:
        """
        Claim a grid-aligned contiguous range of empty slots for a worker.

        Computes ``preferred_shard`` from this writer's CUDA device against
        the published ``shard_devices`` map (the shard whose owner-device
        matches the writer's device — colocated case). Falls back to
        ``None`` for the disjoint case (multi-pod layouts where the
        writer is on a GPU no shard owner shares). The slot manager
        treats ``preferred_shard`` as a soft hint and picks a grid
        position whose footprint sits inside the preferred shard when
        possible.

        Stores the resulting ``slot_start`` on ``self.writer_slot_start``
        so the writer-only aggregate router can derive its home shard
        dynamically (``writer_slot_start // slots_per_shard``) without
        a separate cache.
        """
        start, count, sequence, generation = self.slot_manager.claim_range(
            worker_id, num_slots, block, timeout,
            preferred_shard=self._compute_preferred_shard(),
            on_wait=self._refresh_while_waiting,
        )
        if self.role == "writer":
            self._stop_idle_p2p()
        if count and self.role == "writer":
            # A shard registered between this writer's last refresh and the claim
            # is claimable before it is mapped here; its handles already exist.
            touched = range(start // self.slots_per_shard, (start + count - 1) // self.slots_per_shard + 1)
            if any(self.shard_tensors[s] is None for s in touched):
                self.refresh_membership()
                missing = [s for s in touched if self.shard_tensors[s] is None]
                if missing:
                    raise RuntimeError(f"claimed slots in unmapped shard(s) {missing}")
        # Remembered for mark_complete's ownership check and per-step heartbeats.
        self.writer_worker_id = worker_id
        # Claims can move between rollouts; route aggregates using this claim.
        self.writer_slot_start = start
        self.writer_claim = (sequence, generation) if count else None
        self._claim_lost_logged = False
        return start, count

    def end_writer_stream(self, worker_id: int) -> None:
        """Fence trajectory continuity when collection moves to another allocation."""
        with self.metadata:
            if self.slot_manager.logical is not None:
                self.slot_manager.logical.end_writer_stream(worker_id)

    def _compute_preferred_shard(self) -> int | None:
        """Map this writer's CUDA device to a shard index, if colocated.

        Returns the shard index whose owner-device matches the writer's
        device. Returns ``None`` for the disjoint case (no shard owner
        shares the writer's GPU — e.g. multi-pod). Caller (slot manager)
        treats ``None`` as "no preference, foreign tier only".
        """
        if self.role != "writer":
            return None
        my_dev = str(torch.device(self.config.device))
        draining = getattr(self, "_draining", 0)  # a draining shard takes no new claims
        for s, dev in enumerate(self.shard_devices):
            if dev is not None and not draining >> s & 1 and str(torch.device(dev)) == my_dev:
                return s
        return None

    def _claim_still_held(self, start: int, count: int) -> bool:
        """Lock-free probe: is ``[start, start + count)`` still this writer's claim?

        The stale sweep hands a live-but-stalled writer's range to the next
        claimant. ``mark_complete`` refuses the late publication, but payload
        copies issued after the hand-off would land in the new owner's rows and
        be published by it. Two vectorized compares over the claimed range per
        write (a few microseconds at 4096 slots; no lock, no CUDA work) drop
        those copies from the next step on; the residual is whatever the P2P
        child had already accepted. Only the current claim is probed here —
        trailing tails run ``claim_is_current`` per step.
        """
        claim = self.writer_claim
        if claim is None or start != self.writer_slot_start:
            return True
        sequence, generation = claim
        md = self.metadata
        held = (bool((md.slot_claim_seq[start:start + count] == sequence).all())
                and bool((md.slot_claim_generation[start:start + count] == generation).all()))
        if not held and not self._claim_lost_logged:
            self._claim_lost_logged = True
            owners = np.unique(md.slot_worker_ids[start:start + count]).tolist()
            identity = self._writer_identity([shard for shard, _, _ in self._shard_segments(start, count)])
            print(f"[SharedGPUStorage] [{identity}] ⚠️  Writer {self.writer_worker_id} lost claim {sequence} on "
                  f"slots[{start}:{start + count}] (owners now {owners}); payload writes suppressed "
                  f"until the horizon is dropped.", flush=True)
        return held

    def _touch_if_due(self, slot_start: int, slot_count: int):
        """Writer heartbeat, throttled to half the stale timeout.

        Cost: one monotonic-clock compare per step; the actual SHM write
        (~1us) fires once per stale_timeout/2. Keeps a live writer's FILLING
        range from ever aging past the stale threshold, however slow the
        horizon.
        """
        now = time.monotonic()
        if now - self._last_slot_touch >= self.config.stale_timeout / 2.0:
            self.slot_manager.touch_slots(slot_start, slot_count)
            self._last_slot_touch = now

    def mark_complete(self, slot_start: int, slot_count: int, policy_version: int = 0, *,
                      expected_claim: tuple[int, int] | None = None):
        """Mark slots as complete and ready for learning.

        Two sync points before the SHM flag flips to COMPLETE:

        1. ``flush_pending_copies()`` — flushes every shard's P2P process,
           which ends with ``buffer_stream.synchronize()`` on the P2P side.
           Covers per-step writes (add_timestep / add_pre_step / add_post_step
           / set_batch_tensor) that go through ``submit_copy``.

        2. ``torch.cuda.current_stream().synchronize()`` — covers direct
           writes the writer issues on its OWN default stream, NOT through
           P2P. The big one is ``commit_scalar_aggregates`` (Info/* metrics,
           ep_return_sum, ep_count, ADR-state aggregates) which does
           ``tensor.add_(values.to(device, non_blocking=True))`` inline. Also
           covers any future direct paths that bypass P2P. Without this sync,
           the learner can read partially-committed scalar aggregates and
           reports noisy Info/* values, non-monotonic ADR counters, and
           jittery ep_rew_mean/ep_len_mean (all derived from scalar
           aggregates).

        One sync per horizon — same cost shape as the existing P2P flush.

        Args:
            slot_start: Starting slot index
            slot_count: Number of slots to mark complete
        """
        self.flush_pending_copies()
        if self.role == "writer":
            torch.cuda.current_stream().synchronize()
            # Direct copies to foreign shards and the aggregate add_ run on those
            # devices' streams, which the current-device sync above does not cover.
            self.synchronize_writes(slot_start, slot_count)
        if expected_claim is None and slot_start == self.writer_slot_start:
            expected_claim = self.writer_claim
        return self.slot_manager.mark_complete(
            slot_start, slot_count, policy_version,
            worker_id=self.writer_worker_id,
            expected_claim=expected_claim,
        )

    def release_slots(self, slot_start: int, slot_count: int):
        """
        Release slots back to empty pool.

        Args:
            slot_start: Starting slot index
            slot_count: Number of slots to release
        """
        # Convert contiguous slot range to indices array
        slot_indices = torch.arange(slot_start, slot_start + slot_count, dtype=torch.int64)
        self.slot_manager.release_slots(slot_indices)

    def claim_is_current(self, start: int, count: int, sequence: int, generation: int, *,
                         refresh: bool = False) -> bool:
        with self.metadata:
            claims = torch.as_tensor(self.metadata.slot_claim_seq)[start:start + count]
            filling = torch.as_tensor(self.metadata.slot_status)[start:start + count] == STATUS_FILLING
            generations = torch.as_tensor(self.metadata.slot_claim_generation)[start:start + count]
            owners = torch.as_tensor(self.metadata.slot_worker_ids)[start:start + count]
            current = (bool(((claims == sequence) & filling & (generations == generation)
                             & (owners == self.writer_worker_id)).all())
                       and generation == self.metadata.get_generation())
            if current and refresh:
                self.slot_manager.touch_slots(start, count)
            return current

    def write_timestep(self, start: int, count: int, row: int, **fields: torch.Tensor) -> None:
        """Write selected StorageTensorSpec fields through the normal shard routing."""
        if not self._claim_still_held(start, count):
            return                        # never heartbeat a range that is now someone else's
        self._touch_if_due(start, count)
        source = 0
        route_p2p = self._route_via_p2p(start, count)
        for shard, local, size in self._shard_segments(start, count):
            pieces = {key: value[source:source + size] for key, value in fields.items()}
            if route_p2p:
                copies = {}
                for key, value in pieces.items():
                    dst = (self._get_shard_core_tensor(shard, key) if key in
                           {"observations", "actions", "rewards", "dones"} else self._get_shard_extra_tensor(shard, key))
                    copies[key] = value.detach().to(dtype=dst.dtype).clone()
                self._get_or_create_p2p(shard).submit_copy(
                    row, local, size, copies.pop("observations", None), copies.pop("actions", None),
                    copies.pop("rewards", None), copies.pop("dones", None), copies)
            else:
                for key, value in pieces.items():
                    tensor = (self._get_shard_core_tensor(shard, key) if key in
                              {"observations", "actions", "rewards", "dones"} else self._get_shard_extra_tensor(shard, key))
                    dst = tensor[row, local:local + size]
                    value = value.detach().reshape(dst.shape)
                    if value.device != dst.device:
                        value = value.to(dst.device, non_blocking=True)
                    dst.copy_(value, non_blocking=True)
            source += size

    def synchronize_writes(self, start: int, count: int) -> None:
        """Finish every direct destination stream before publishing or abandoning.

        P2P helpers synchronize their own streams in flush_pending_copies.
        """
        devices = {str(self.device)}
        devices.update(self.shard_devices[shard] for shard, _, _ in self._shard_segments(start, count))
        if self.role == "writer" and self.writer_slot_start is not None:
            aggregate_device = self.shard_devices[self._aggregate_shard_for_writer()]
            if aggregate_device is not None:
                devices.add(aggregate_device)
        for device in devices:
            torch.cuda.current_stream(device).synchronize()

    def abandon_slots(self, slot_start: int, slot_count: int, *,
                      expected_claim: tuple[int, int] | None = None) -> int:
        """
        Immediately release FILLING slots back to the empty pool.

        Use this in rollout on_shutdown() when fill_buffer() was interrupted
        mid-horizon and slots were never marked complete.  This is an explicit
        FILLING → EMPTY transition; it fires immediately rather than waiting
        for the stale-timeout inside detect_and_clear_stale(). A writer first
        lands the copies its live P2P children have accepted (bounded wait; a
        wedged child raises TimeoutError and the range stays FILLING for the
        stale sweep, because its dequeued copies could still hit a re-claimant);
        a dead child can land nothing more and is skipped.

        Args:
            slot_start: Starting slot index
            slot_count: Number of slots to abandon

        Returns:
            Number of slots actually transitioned to EMPTY
        """
        if expected_claim is None and slot_start == self.writer_slot_start:
            expected_claim = self.writer_claim
        if self.role == "writer" and torch.device(self.device).type == "cuda":
            # EMPTY slots are claimable at once: queued and in-flight copies
            # must land before another writer can start filling this range.
            for p2p in self.p2p_processes.values():
                if p2p.process is None or not p2p.process.is_alive():
                    continue
                p2p.flush(timeout=_ABANDON_FLUSH_TIMEOUT_S)
            self.synchronize_writes(slot_start, slot_count)
        return self.slot_manager.abandon_slots(slot_start, slot_count, expected_claim=expected_claim,
                                               worker_id=self.writer_worker_id)

    def flush_pending_copies(self, timeout: float | None = None):
        """
        Ensure all outstanding P2P copies are finished before proceeding.

        Flushes every shard's P2P. Each ``flush()`` ends with
        ``buffer_stream.synchronize()`` on the P2P side, which is what
        protects the cross-process slot-flag-flip from racing the
        learner's reads.

        Args:
            timeout: Optional timeout (seconds) per-shard flush.
        """
        for p2p in self.p2p_processes.values():
            p2p.flush(timeout)

    def add_timestep(
        self, slot_start: int, slot_count: int, timestep: int,
        actions: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor,
        observations: torch.Tensor | None = None,
        observations_dict: dict[str, torch.Tensor] | None = None,
        **extra_data: torch.Tensor,
    ) -> None:
        """Write a complete normal step; trailing rows use ``write_timestep``."""
        if self.role != "writer":
            raise RuntimeError("add_timestep requires a writer attachment")
        self._check_nominal_row(timestep)
        fields = self._observation_fields(observations, observations_dict)
        fields.update(actions=actions, rewards=rewards, dones=dones)
        fields.update(self._declared_extras(extra_data))
        self.write_timestep(slot_start, slot_count, timestep, **fields)

    def add_pre_step(
        self, slot_start: int, slot_count: int, timestep: int, dones: torch.Tensor,
        observations: torch.Tensor | None = None,
        observations_dict: dict[str, torch.Tensor] | None = None,
        **extra_data: torch.Tensor,
    ) -> None:
        """Write observations and previous-step done flags before env.step."""
        self._check_nominal_row(timestep)
        fields = self._observation_fields(observations, observations_dict)
        fields["dones"] = dones
        fields.update(self._declared_extras(extra_data))
        self.write_timestep(slot_start, slot_count, timestep, **fields)

    def add_post_step(
        self, slot_start: int, slot_count: int, timestep: int,
        actions: torch.Tensor, rewards: torch.Tensor, **extra_data: torch.Tensor,
    ) -> None:
        """Write action, reward and declared algorithm fields after env.step."""
        self._check_nominal_row(timestep)
        self.write_timestep(slot_start, slot_count, timestep, actions=actions, rewards=rewards,
                            **self._declared_extras(extra_data))

    def _check_nominal_row(self, timestep: int) -> None:
        if timestep < 0 or timestep >= self.config.timesteps:
            raise ValueError(f"timestep must be in [0, {self.config.timesteps})")

    def _observation_fields(
        self, observations: torch.Tensor | None,
        observations_dict: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        if (observations is None) == (observations_dict is None):
            raise ValueError("provide exactly one of observations or observations_dict")
        if observations is not None:
            return {"observations": observations}
        return {"observations" if key == self.primary_obs_key else f"obs_{key}": value
                for key, value in observations_dict.items()}

    def _declared_extras(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: values[name] for name in self.extra_tensor_names()
                if name in values and values[name] is not None}

    def _aggregate_shard_for_writer(self) -> int:
        """Pick the shard this writer routes its scalar aggregates to.

        Same ``preferred_shard`` policy ``claim_slots`` uses for per-step
        data — derived dynamically every call from current device/shard
        state, no cached decision:

          1. **Colocated** (writer's CUDA device matches some shard
             owner): route to that shard. Intra-device add, free.
          2. **Disjoint** (no colocated shard, e.g. multi-pod): route
             to whichever shard the slot allocator actually placed this
             writer's per-step data in (``writer_slot_start //
             slots_per_shard``). Keeps per-step writes and aggregates in
             the same shard regardless of fall-through, and benefits
             from the grid allocator's natural load distribution
             (different writers in disjoint layouts land on different
             grid positions, so aggregates don't pile up on shard 0).

        Replaces the original broadcast-to-all-shards path, which emitted
        ``9 info_tensors × (num_shards - 1)`` cross-device async copies
        per rollout per horizon. Under multi-rank that produced enough
        PCIe contention to occasionally stall a writer's stream past the
        60 s heartbeat timeout. The learner reassembles the global value
        via ``dist.all_reduce(SUM)`` on each rank's local-shard aggregate.
        """
        preferred = self._compute_preferred_shard()
        if preferred is not None:
            return preferred
        if self.writer_slot_start is not None:
            return self.writer_slot_start // self.slots_per_shard
        # Pre-claim — unreachable in steady state (rollout claims slots
        # before any aggregate add), but bounded fallback.
        return 0

    def commit_scalar_aggregates(self, named_values: "dict[str, torch.Tensor]"):
        """Enqueue this horizon's aggregate adds and increment its shard count.

        Stage inputs before locking so unrelated writer work does not block
        allocator progress. Complete the GPU adds before publishing the count;
        other processes cannot order their streams through the CPU lock alone.

        Args:
            named_values: ``{tensor_name: values[T]}`` — this horizon's aggregates.
        """
        assert self.role == "writer", \
            f"commit_scalar_aggregates is writer-only; called from role={self.role!r}"
        shard_idx = self._aggregate_shard_for_writer()
        if self.verbose and shard_idx != self._logged_aggregate_shard:
            self._logged_aggregate_shard = shard_idx
            print(f"[SharedGPUStorage] [{self._writer_identity([shard_idx])}] scalar aggregates "
                  f"route to shard {shard_idx}", flush=True)
        staged = []
        for tensor_name, values in named_values.items():
            tensor = self._get_shard_extra_tensor(shard_idx, tensor_name)
            staged.append((tensor, values.to(tensor.device, non_blocking=True)))
        stream = torch.cuda.current_stream(staged[0][0].device) if staged else None
        if stream is not None:
            stream.synchronize()
        md = self.slot_manager.metadata
        md.acquire_lock()
        try:
            for tensor, values in staged:
                tensor.add_(values)
            if stream is not None:
                stream.synchronize()
            md.increment_shard_contributions(shard_idx)
        finally:
            md.release_lock()

    def increment_scalar_contributions(self):
        """Bump this writer's destination-shard contribution counter (once per
        horizon). Prefer :meth:`commit_scalar_aggregates`, which does the adds +
        this increment in a single lock cycle.
        """
        assert self.role == "writer", \
            f"increment_scalar_contributions is writer-only; called from role={self.role!r}"
        shard_idx = self._aggregate_shard_for_writer()
        md = self.slot_manager.metadata
        md.acquire_lock()
        try:
            md.increment_shard_contributions(shard_idx)
        finally:
            md.release_lock()

    def scalar_contributions(self, shard_idx: "int | None" = None) -> int:
        """Read a shard's scalar-aggregate contribution count (default: own shard).

        The learner uses the shard count as its aggregate divisor. The count
        alone does not establish ordering between CUDA streams.
        """
        if shard_idx is None:
            shard_idx = self.shard_index
        return self.slot_manager.metadata.get_shard_contributions(shard_idx)

    def take_draw_snapshot(self, tensor_specs) -> dict:
        """Copy slot metadata and enqueue aggregate copies/resets under one lock.

        The payload stream completes copy/reset before unlocking. Pending work
        is drained before acquisition so it does not extend the lock hold.
        """
        assert self.role == "owner", \
            f"take_draw_snapshot is owner-only; called from role={self.role!r}"
        md = self.slot_manager.metadata
        table = self.slot_manager.table
        torch.cuda.current_stream(self.device).synchronize()
        md.acquire_lock()
        try:
            snapshot = {
                "status": table.status.copy(), "version": table.version.copy(),
                "inserted": int(table.counters.inserted), "trained": int(table.counters.trained),
                "info": self.read_scalar_aggregates(tensor_specs),
                "contributions": md.get_shard_contributions(self.shard_index),
            }
            self.reset_scalar_aggregates_locked(tensor_specs)
        finally:
            md.release_lock()
        return snapshot

    def read_scalar_aggregates(self, tensor_specs) -> dict:
        """This shard's scalar-aggregate tensors as ``info_<name>`` clones, for a
        learner that has no acquired batch to read them through."""
        out = {}
        for name, spec in tensor_specs.items():
            if spec.get('is_scalar_aggregate', False):
                tensor_name = f'info_{name}'
                if tensor_name in self.tensor_store.extra_tensors:
                    out[tensor_name] = self.tensor_store.extra_tensors[tensor_name].detach().clone()
        return out

    def reset_scalar_aggregates(self, tensor_specs):
        """
        Reset scalar aggregate tensors to zero after learner reads them.

        This prepares them for the next batch of rollout data.

        Args:
            tensor_specs: Dict of {name: spec} to identify which tensors are scalar aggregates
        """
        assert self.role == "owner", \
            f"reset_scalar_aggregates is owner-only; called from role={self.role!r}"
        torch.cuda.current_stream(self.device).synchronize()
        with self.slot_manager.metadata:
            self.reset_scalar_aggregates_locked(tensor_specs)

    def reset_scalar_aggregates_locked(self, tensor_specs):
        """The body of :meth:`reset_scalar_aggregates` for a caller already
        holding the metadata lock, so the contribution count it read and this
        reset sit in one lock cycle."""
        for name, spec in tensor_specs.items():
            if spec.get('is_scalar_aggregate', False):
                tensor_name = f'info_{name}'
                if tensor_name in self.tensor_store.extra_tensors:
                    self.tensor_store.extra_tensors[tensor_name].zero_()
        torch.cuda.current_stream(self.device).synchronize()
        self.slot_manager.metadata.reset_shard_contributions(self.shard_index)

    def clear(self, tensor_specs=None) -> int:
        """Reset the pool within this allocation and advance its claim generation.

        Retires COMPLETE/EMPTY slots (columns → defaults, slot-table counters
        zeroed) while leaving FILLING slots for their writers — those are retired
        at ``mark_complete`` via the generation bump, so a fill that started before
        the reset cannot repopulate the pool. GPU tensor storage and the SHM
        allocation retain their handles. Owner-only. When ``tensor_specs`` is
        given the scalar aggregates are reset too. Returns the new generation.
        Learner restart creates a new allocation instead of calling this method.
        """
        assert self.role == "owner", \
            f"clear() is owner-only; called from role={self.role!r}"
        generation = self.slot_manager.clear()
        if tensor_specs:
            self.reset_scalar_aggregates(tensor_specs)
        return generation

    def set_batch_tensor(
        self,
        tensor_name: str,
        slot_start: int,
        slot_count: int,
        data: torch.Tensor
    ):
        """
        Set batch-level tensor for slots (written once per batch, not per timestep).

        This is the generic interface for all [N, *shape] tensors, including:
        - Core tensors: 'last_obs', 'last_dones'
        - Extra tensors: any tensor with per_timestep=False

        Args:
            tensor_name: Name of the tensor ('last_obs', 'last_dones', or extra tensor name)
            slot_start: Starting slot index
            slot_count: Number of contiguous slots
            data: Data to write [slot_count, *shape]

        Example:
            # Set final observation for continuation
            buffer.set_batch_tensor('last_obs', slot_start, slot_count, final_obs)

            # Set final termination flags
            buffer.set_batch_tensor('last_dones', slot_start, slot_count, final_dones)

        Note:
            If use_separate_process=True, the caller should synchronize their
            worker stream before calling this method to ensure data is ready.

            P2P process for batch tensors: Uses timestep=-1 as sentinel and
            passes tensor via extra_data dict.
        """
        assert self.role == "writer", \
            f"set_batch_tensor is writer-only; called from role={self.role!r}"
        if not self._claim_still_held(slot_start, slot_count):
            return
        # Handle special dtypes (requires intermediate conversion) before slicing.
        if tensor_name == 'last_dones' and data.dtype != torch.bool:
            data = data.bool()

        # Use P2P processes for async copy if enabled, per-shard.
        # For batch tensors (no timestep), use timestep=-1 as sentinel.
        if self._route_via_p2p(slot_start, slot_count):
            for shard_idx, local_start, local_count, src_slice in self._segment_with_src(slot_start, slot_count):
                p2p = self._get_or_create_p2p(shard_idx)
                p2p.submit_copy(
                    timestep=-1,  # Sentinel for batch-level tensor
                    slot_start=local_start,
                    slot_count=local_count,
                    obs=None,
                    actions=None,
                    rewards=None,
                    dones=None,
                    extra_data={tensor_name: data[src_slice].clone()},
                )
            return

        # Direct copy path — shard-aware.

        src_offset = 0
        for shard_idx, local_start, local_count in self._shard_segments(slot_start, slot_count):
            seg_slice = slice(local_start, local_start + local_count)
            src_slice = slice(src_offset, src_offset + local_count)
            # Try core tensors first, then extra tensors
            try:
                tensor = self._get_shard_core_tensor(shard_idx, tensor_name)
            except KeyError:
                tensor = self._get_shard_extra_tensor(shard_idx, tensor_name)
            shard_dev = tensor.device
            seg = data[src_slice]
            if seg.device != shard_dev:
                seg = seg.to(shard_dev, non_blocking=True)
            tensor[seg_slice].copy_(seg, non_blocking=True)
            src_offset += local_count

    # Convenience aliases for common operations
    def set_last_obs(self, slot_start: int, slot_count: int, last_obs: torch.Tensor):
        """Convenience method: Set final observation for continuation."""
        if self.is_dict_obs:
            # Dict observations: primary key to core, others to last_obs_<key> tensors
            for key, tensor in last_obs.items():
                if key == self.primary_obs_key:
                    # Primary key goes to core last_obs tensor
                    self.set_batch_tensor('last_obs', slot_start, slot_count, tensor)
                else:
                    # Other keys go to last_obs_<key> extra tensors
                    self.set_batch_tensor(f'last_obs_{key}', slot_start, slot_count, tensor)
        else:
            # Box observations - write to core last_obs tensor
            self.set_batch_tensor('last_obs', slot_start, slot_count, last_obs)

    def set_last_dones(self, slot_start: int, slot_count: int, last_dones: torch.Tensor):
        """Convenience method: Set final termination flags."""
        self.set_batch_tensor('last_dones', slot_start, slot_count, last_dones)

    def gather_batch_tensors(self, slots, names: "list[str]") -> "dict[str, torch.Tensor]":
        """Reader-side per-slot batch (``per_timestep=False``) read at shard-local
        ``slots`` — the boundary counterpart to the reader's per-step gather. Each name
        is a stored batch tensor (core ``last_obs`` / ``last_dones`` or a declared
        extra such as ``last_obs_<key>``); a slot indexes this shard's tensor
        directly, so the caller passes the shard-local columns ``draw_anchors``
        returned. Read-only: no reset, no lease change."""
        idx = torch.as_tensor(slots, device=self.device, dtype=torch.long)
        out = {}
        for name in names:
            try:
                tensor = self.tensor_store.get_core_tensor(name)
            except KeyError:
                tensor = self.tensor_store.get_extra_tensor(name)
            out[name] = tensor[idx]
        return out


    # ========================================================================
    # DATA READING API (Learner side)
    # ========================================================================

    def per_timestep_keys(self) -> list[str]:
        """Core names plus every per-step extra (obs aliases excluded — they
        ride inside ``observations``)."""
        keys = ["observations", "actions", "rewards", "dones"]
        for name in self.extra_tensor_names():
            if name.startswith("last_obs_") or name.startswith("obs_"):
                continue
            spec = self._find_extra_spec(name)
            if spec is not None and spec.per_timestep and not spec.is_scalar_aggregate:
                keys.append(name)
        return keys


    def _find_extra_spec(self, name: str):
        spec = next((s for s in self.config.extra_tensors if s.name == name), None)
        return spec

    # ========================================================================
    # COORDINATION API
    # ========================================================================

    def is_shutdown_requested(self) -> bool:
        """Check if learner has requested shutdown."""
        return self.metadata.is_shutdown_requested()

    def request_shutdown(self):
        """Signal all worker processes to shutdown gracefully.

        Idempotent: if the buffer has already been closed (metadata
        unlinked or unmapped), this is a no-op. on_shutdown can fire
        twice during error paths or signal-handler-triggered cleanup;
        without this guard, the second call would SEGV writing into a
        freed mmap'd region.
        """
        assert self.role == "owner", \
            f"request_shutdown is owner-only; called from role={self.role!r}"
        if self._closed or self.metadata is None:
            return
        try:
            with self.metadata:
                self.metadata.request_shutdown()
        except (ValueError, OSError, BufferError):
            # ValueError / BufferError: numpy view onto closed mmap region.
            # OSError: posix_ipc semaphore acquire on unlinked segment.
            return

    def detect_and_clear_stale_slots(self):
        """Detect and clear slots from failed workers."""
        self.slot_manager.detect_and_clear_stale()

    # ========================================================================
    # LIFECYCLE
    # ========================================================================

    def wait_for_readers_closed(self, timeout: float = 10.0) -> bool:
        """
        Wait for all reader processes to close their connections.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            bool: True if all reader connections closed, False if timeout
        """
        return self._wait_for_counter(
            getter=self.metadata.get_active_reader_connections,
            label="reader",
            timeout=timeout,
        )

    def wait_for_writers_closed(self, timeout: float = 30.0) -> bool:
        """
        Wait for all writer processes to close their connections.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            bool: True if all writer connections closed, False if timeout
        """
        return self._wait_for_counter(
            getter=self.metadata.get_active_writer_connections,
            label="writer",
            timeout=timeout,
        )

    def wait_for_all_connections_closed(self, timeout: float = 30.0) -> bool:
        """
        Wait for all attacher processes (writers + readers) to close their connections.

        CRITICAL: Must be called by owner before close() to prevent CUDA IPC errors.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            bool: True if all connections closed, False if timeout
        """
        if self.role != "owner":
            return True
        return (
            self.wait_for_readers_closed(timeout=timeout / 2)
            and self.wait_for_writers_closed(timeout=timeout)
        )

    def _wait_for_counter(self, getter, label: str, timeout: float) -> bool:
        """
        Poll a metadata counter until it reaches zero or the timeout expires.

        Args:
            getter: Callable that returns the current counter value (int).
            label: Human-readable name for logging ("reader" or "writer").
            timeout: Maximum seconds to wait.

        Returns:
            bool: True if counter reached zero, False on timeout.
        """
        import time
        start = time.time()
        last_print = 0.0
        while time.time() - start < timeout:
            n = getter()
            if n == 0:
                # Clients fence GPU work and release their mappings before
                # decrementing; zero already acknowledges completed detachment.
                return True
            elapsed = time.time() - start
            if elapsed - last_print >= 5.0:
                print(f"[Buffer] Waiting for {n} {label}(s) to close... ({elapsed:.1f}s)")
                last_print = elapsed
            time.sleep(0.5)
        n = getter()
        if n > 0:
            print(f"[Buffer] Warning: Timeout waiting for {n} {label}(s) to close")
        return n == 0

    def get_p2p_stats(self) -> dict | None:
        """Get aggregated P2P stats across all shards' P2P processes.

        Returns ``None`` if no P2P processes are running.
        """
        if not self.p2p_processes:
            return None
        return {
            shard_idx: p2p.get_stats()
            for shard_idx, p2p in self.p2p_processes.items()
        }

    def _close_client(self) -> None:
        """Finish GPU work and drop every shard mapping before acknowledging detach.

        The caller must first abandon its unfinished claims and close its policy
        attachment. A failed fence leaves the connection counted: it is not safe
        for the owner to interpret that failure as a successful client drain.
        """
        if self.role == "writer":
            self.flush_pending_copies(timeout=_ABANDON_FLUSH_TIMEOUT_S)
        devices = {str(self.device)} | {device for device in self.shard_devices if device is not None}
        for device in devices:
            torch.cuda.synchronize(device)
        for p2p in self.p2p_processes.values():
            p2p.stop()
        self.p2p_processes.clear()
        mapped = [s for s, tensors in enumerate(self.shard_tensors) if tensors is not None]
        for s in mapped:
            self.shard_tensors[s].clear()
            self.shard_tensors[s] = None
        for store in getattr(self, "_shard_stores", ()):
            if store is not None:
                store.close()
        self._shard_stores = [None] * len(self.shard_tensors)
        self.tensor_store.close()
        if self._client_connected:
            with self.metadata:
                if self.role == "writer":
                    self.metadata.decrement_writer_connections()
                    if not getattr(self, "_borrowed_local", False):
                        for s in mapped:
                            self.metadata.change_shard_attachments(s, -1)
                elif self.role == "reader":
                    self.metadata.decrement_reader_connections()
                self._client_connected = False
        self.metadata.close()
        self._closed = True

    def close(self):
        """Release clients after their GPU fence; tear down owners idempotently.

        Owner teardown catches ``BaseException`` because the worker's ``/kill`` endpoint
        async-injects an empty-arg ``KeyboardInterrupt`` via
        ``PyThreadState_SetAsyncExc``. The KI can fire at any bytecode — including
        inside ``p2p.stop()``'s ``join()`` — and absorbing it keeps the rest of
        the close path running.
        """
        if self._closed:
            return
        if self.role != "owner":
            self._close_client()
            return
        self._closed = True

        # Drop the parallel tensor cache FIRST (before anything that might block).
        # SharedGPUStorage holds tensors in two places: tensor_store's dicts AND
        # self.shard_tensors (populated via get_all_tensors() at attach). Without
        # clearing shard_tensors, tensor_store.close() empties its own dicts
        # but IPC-mapped tensors stay reachable here — the consumer-side leak
        # signature is "cuda:N allocated=0 MB but T×N tensors still gc-visible".
        try:
            if getattr(self, "shard_tensors", None) is not None:
                for shard_dict in self.shard_tensors:
                    if shard_dict is not None:
                        shard_dict.clear()
                self.shard_tensors = [None] * self.num_shards
        except BaseException:
            pass

        # Stop the P2P copy subprocesses (their join() is a likely KI landing spot).
        try:
            for p2p in list(self.p2p_processes.values()):
                try:
                    p2p.stop()
                except BaseException:
                    pass
            self.p2p_processes.clear()
        except BaseException:
            pass

        # Release IPC mappings BEFORE announcing departure: the owner frees
        # storage once the connection counters hit zero.
        try:
            self.tensor_store.close()
        except BaseException:
            pass

        try:
            self.metadata.close()
        except BaseException:
            pass
        live_owners.release(self._live_owner_key(self.config))

    @staticmethod
    def _live_owner_key(config: SharedStorageConfig) -> str:
        return f"{config.buffer_name}/shard{config.shard_index}"

    def unlink(self):
        """Delete the buffer and clean up all associated files (owner only)."""
        if self.role != "owner":
            return
        live_owners.release(self._live_owner_key(self.config))

        name = self.config.buffer_name
        shard_i = self.config.shard_index
        self.tensor_store.close()  # Cleanup tensors first
        Path(f"/tmp/{self._shard_buffer_name}_cuda_handles.pkl").unlink(missing_ok=True)
        Path(f"/tmp/{name}_shard{shard_i}_config.json").unlink(missing_ok=True)
        if self._retired and not getattr(self, "_last_present", False):
            # Other shards still serve this allocation: its metadata, discovery
            # config and ready flag stay for them and for the writers.
            return
        self.metadata.unlink()
        Path(f"/tmp/{name}_config.json").unlink(missing_ok=True)
        Path(f"/tmp/{name}_cuda_handles.pkl").unlink(missing_ok=True)

    # ========================================================================
    # CONFIG MANAGEMENT
    # ========================================================================

    def _save_config(self):
        """Save configuration for other processes.

        Writes two categories of files:

        1. Per-shard config: ``/tmp/{buffer_name}_shard{shard_index}_config.json``
           — written by EVERY owner rank.  Canonical discovery path for per-shard
           metadata (not currently used by writers, kept for future tooling).

        2. Legacy config: ``/tmp/{buffer_name}_config.json``
           — written ONLY by rank 0 (shard_index == 0), or always in single-shard
           mode.  This is the file that ``load_config(buffer_name)`` reads.  Its
           ``num_shards`` field lets the writer know how many per-shard IPC-handle
           files to attach.  Other ranks must NOT overwrite this file (race hazard).
        """
        config_dict = self.config.to_dict()

        # Per-shard path — written by every owner rank.
        shard_config_path = Path(
            f"/tmp/{self.config.buffer_name}_shard{self.config.shard_index}_config.json"
        )
        with open(shard_config_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2)

        # Legacy path — written only by the first shard (or always in
        # single-shard mode) to prevent cross-rank overwrite races.
        if self.config.shard_index == 0:
            config_path = Path(f"/tmp/{self.config.buffer_name}_config.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2)

    def configure_obs_metadata(self, obs_shape_metadata: dict[str, Any]):
        """
        Configure observation metadata for dict observations (called by rollout workers).

        When rollouts connect to an existing buffer, they need to set the metadata
        on their local buffer instance so it knows how to handle dict observations.

        Args:
            obs_shape_metadata: Dict with 'is_dict', 'keys', 'first_key'
        """
        if not obs_shape_metadata:
            return

        self.obs_shape_metadata = obs_shape_metadata
        self.is_dict_obs = obs_shape_metadata.get('is_dict', False)

        if self.is_dict_obs:
            self.primary_obs_key = obs_shape_metadata.get('first_key')
            if not self.primary_obs_key:
                # Fallback: compute largest key
                largest_key = None
                largest_size = 0
                for key, info in obs_shape_metadata['keys'].items():
                    shape = tuple(info['shape'])
                    size = 1
                    for dim in shape:
                        size *= dim
                    if size > largest_size:
                        largest_size = size
                        largest_key = key
                self.primary_obs_key = largest_key

    @staticmethod
    def wait_for_buffer_ready(buffer_name: str, timeout_seconds: float = 300, worker_id: int = 0) -> None:
        """
        Wait for buffer to be created by learner process.

        Args:
            buffer_name: Name of the buffer
            timeout_seconds: Maximum time to wait (default 300s)
            worker_id: Worker ID for logging

        Raises:
            FileNotFoundError: If buffer not ready after timeout
        """
        import os
        import time

        # Ready flag is the authoritative signal: rank 0 only sets it AFTER
        # dist.barrier() in multi-rank mode, so all owners have finished
        # writing their per-shard IPC handles file by then. Checking the
        # legacy single-shard `_cuda_handles.pkl` here would deadlock under
        # multi-shard ownership (each owner writes `_shard{i}_cuda_handles.pkl`
        # — the legacy name is no longer written).
        config_path = f"/tmp/{buffer_name}_config.json"
        ready_flag_path = f"/dev/shm/{buffer_name}_ready"

        print(f"[Rollout {worker_id}] Waiting for learner to publish buffer...")
        print(f"[Rollout {worker_id}]   Config: {config_path}")
        print(f"[Rollout {worker_id}]   Ready flag: {ready_flag_path}")

        started = time.monotonic()
        deadline = started + timeout_seconds
        next_log = started + 10.0
        while True:
            if os.path.exists(config_path) and os.path.exists(ready_flag_path):
                # Publication follows owner setup and the shard barrier;
                # attaching needs no additional time-based grace period.
                print(f"[Rollout {worker_id}] ✓ Buffer ready, attaching...")
                return

            now = time.monotonic()
            if now >= deadline:
                break
            if now >= next_log:
                missing = []
                if not os.path.exists(config_path):
                    missing.append("config")
                if not os.path.exists(ready_flag_path):
                    missing.append("ready flag")
                print(f"[Rollout {worker_id}] Still waiting... ({now - started:.0f}s elapsed, missing: {', '.join(missing)})")
                next_log = now + 10.0
            time.sleep(min(0.1, deadline - now))

        raise FileNotFoundError(
            f"Buffer '{buffer_name}' not ready after {timeout_seconds}s.\n"
            f"Missing: {config_path if not os.path.exists(config_path) else ready_flag_path}\n"
            f"Make sure learner process is running and has received environment dimensions."
        )

    @staticmethod
    def load_config(buffer_name: str, wait: bool = False, timeout_seconds: int = 300, worker_id: int = 0) -> SharedStorageConfig:
        """
        Load configuration from file.

        Args:
            buffer_name: Name of the buffer
            wait: If True, wait for buffer to be ready before loading
            timeout_seconds: Maximum time to wait if wait=True
            worker_id: Worker ID for logging if wait=True
        """
        if wait:
            SharedGPUStorage.wait_for_buffer_ready(buffer_name, timeout_seconds, worker_id)

        config_path = Path(f"/tmp/{buffer_name}_config.json")

        try:
            with open(config_path) as f:
                config_dict = json.load(f)
        except FileNotFoundError:
            raise RuntimeError(
                f"Config file not found at {config_path}\n"
                f"Make sure the creator process has created the buffer first."
            ) from None

        return SharedStorageConfig.from_dict(config_dict)
